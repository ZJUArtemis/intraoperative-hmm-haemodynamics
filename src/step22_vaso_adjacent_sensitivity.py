import json, warnings
from pathlib import Path
import numpy as np
import pandas as pd
import joblib
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
warnings.filterwarnings('ignore')

WORK = Path('/home/lxk/vitaldb/analysis/topic8_frailty_state')
feat_df = pd.read_parquet(WORK / 'outputs/features/features_1min.parquet')
clin = pd.read_csv(WORK / 'outputs/metrics/eligible_cases_with_info.csv').drop_duplicates('caseid')
with open(WORK / 'outputs/metrics/train_test_split.json') as f:
    split = json.load(f)
model = joblib.load(WORK / 'models/hmm_K3.pkl')
scaler_hmm = joblib.load(WORK / 'models/scaler.pkl')
means = scaler_hmm.inverse_transform(model.means_)
volatile_id = int(np.argmax(means[:, 3]))
lower_id = int(np.argmin(means[:, 0]))
if lower_id == volatile_id:
    order = np.argsort(means[:, 0])
    lower_id = int(order[1] if order[0] == volatile_id else order[0])
clin['icu_label'] = (clin['icu_days'].fillna(0) > 0).astype(int)
clin['sex_male'] = (clin['sex'] == 'M').astype(int)
clin['asa_3plus'] = (pd.to_numeric(clin['asa'], errors='coerce').fillna(0) >= 3).astype(int)
clin['emop'] = pd.to_numeric(clin['emop'], errors='coerce').fillna(0).astype(int)
clin['bmi'] = pd.to_numeric(clin['bmi'], errors='coerce')
clin['age'] = pd.to_numeric(clin['age'], errors='coerce')
clin['vaso_any'] = ((clin['intraop_eph'].fillna(0) > 0) |
                    (clin['intraop_phe'].fillna(0) > 0) |
                    (clin['intraop_epi'].fillna(0) > 0)).astype(int)
PREOP = ['age', 'sex_male', 'bmi', 'asa_3plus', 'emop']
HMM = ['pct_volatile', 'transition_rate_hr', 'max_streak_pct', 'first_volatile_pct', 'early_volatile', 'v_early', 'v_mid', 'v_late', 'v_trend', 'h_mid']


def infer_event_minutes(map_arr, hr_arr):
    m = pd.Series(map_arr).interpolate(limit=2).rolling(3, min_periods=1, center=True).mean().values
    h = pd.Series(hr_arr).interpolate(limit=2).rolling(3, min_periods=1, center=True).mean().values
    events = []
    i = 0
    n = len(m)
    last = -10
    while i < n - 3:
        cm = m[i]
        if np.isnan(cm) or cm > 70 or i - last < 10:
            i += 1
            continue
        future = m[i:min(i + 3, n)]
        if np.sum(~np.isnan(future)) < 2:
            i += 1
            continue
        rise = np.nanmax(future) - cm
        if rise < 8:
            i += 1
            continue
        events.append(i)
        last = i
        i += 10
    return events


def feats_from_states(states):
    n = len(states)
    if n < 10:
        return None
    ep = max(1, int(n * 0.2))
    mp = max(ep + 1, int(n * 0.8))
    early = states[:ep]
    mid = states[ep:mp]
    late = states[mp:]
    def pct(arr, sid):
        return float((arr == sid).mean() * 100.0) if len(arr) else 0.0
    n_trans = int(np.sum(np.diff(states) != 0)) if n > 1 else 0
    cur = mx = 0
    first = None
    for i, s in enumerate(states):
        if s == volatile_id:
            if first is None:
                first = i
            cur += 1
            mx = max(mx, cur)
        else:
            cur = 0
    return {
        'pct_volatile': pct(states, volatile_id),
        'transition_rate_hr': n_trans / (n / 60.0),
        'max_streak_pct': float(mx / n * 100.0),
        'first_volatile_pct': float((first if first is not None else n) / n * 100.0),
        'early_volatile': int(first is not None and first < n * 0.2),
        'v_early': pct(early, volatile_id),
        'v_mid': pct(mid, volatile_id),
        'v_late': pct(late, volatile_id),
        'v_trend': pct(late, volatile_id) - pct(early, volatile_id),
        'h_mid': pct(mid, lower_id),
    }

rows = []
for cid, sub in feat_df.groupby('caseid', sort=False):
    sub = sub.sort_values('time_min')
    X = sub[['MAP', 'HR', 'PP', 'MAP_cv_5min']].copy().fillna(sub[['MAP', 'HR', 'PP', 'MAP_cv_5min']].mean()).fillna(0)
    states = model.predict(scaler_hmm.transform(X.values.astype('float32')))
    user = int(clin.loc[clin['caseid'] == cid, 'vaso_any'].iloc[0]) if (clin['caseid'] == cid).any() else 0
    mask = np.ones(len(sub), dtype=bool)
    events = []
    if user == 1:
        events = infer_event_minutes(sub['MAP'].to_numpy(float), sub['HR'].to_numpy(float))
        for t in events:
            mask[t:min(t + 10, len(mask))] = False
    ft = feats_from_states(states[mask])
    if ft is None:
        continue
    ft['caseid'] = int(cid)
    ft['vaso_any'] = int(user)
    ft['n_inferred_events'] = int(len(events))
    ft['mins_excluded'] = int((~mask).sum())
    rows.append(ft)

res = pd.DataFrame(rows)
merged = clin[['caseid', 'icu_label'] + PREOP + ['vaso_any']].merge(res, on=['caseid', 'vaso_any'], how='inner')
train_ids = set(split['train_ids'])
tr = merged[merged['caseid'].isin(train_ids)].copy()
feats = PREOP + HMM

# ridge on training set
Xtr = tr[feats].fillna(tr[feats].median())
ytr = tr['icu_label'].values
sc = StandardScaler().fit(Xtr)
Xtrs = sc.transform(Xtr)
lr = LogisticRegression(max_iter=3000, penalty='l2', C=1.0, solver='lbfgs')
lr.fit(Xtrs, ytr)
coef_idx = feats.index('pct_volatile')
train_or = float(np.exp(lr.coef_[0][coef_idx]))
boot_train = []
rng = np.random.RandomState(42)
for _ in range(400):
    idx = rng.choice(len(Xtr), len(Xtr), replace=True)
    xb = Xtr.iloc[idx]
    yb = ytr[idx]
    if len(np.unique(yb)) < 2:
        continue
    scb = StandardScaler().fit(xb)
    xbs = scb.transform(xb)
    lrb = LogisticRegression(max_iter=3000, penalty='l2', C=1.0, solver='lbfgs')
    lrb.fit(xbs, yb)
    boot_train.append(float(np.exp(lrb.coef_[0][coef_idx])))

# ridge on full cohort descriptive
X = merged[feats].fillna(merged[feats].median())
y = merged['icu_label'].values
sc2 = StandardScaler().fit(X)
Xs = sc2.transform(X)
lr2 = LogisticRegression(max_iter=3000, penalty='l2', C=1.0, solver='lbfgs')
lr2.fit(Xs, y)
full_or = float(np.exp(lr2.coef_[0][coef_idx]))
boot_full = []
for _ in range(400):
    idx = rng.choice(len(X), len(X), replace=True)
    xb = X.iloc[idx]
    yb = y[idx]
    if len(np.unique(yb)) < 2:
        continue
    scb = StandardScaler().fit(xb)
    xbs = scb.transform(xb)
    lrb = LogisticRegression(max_iter=3000, penalty='l2', C=1.0, solver='lbfgs')
    lrb.fit(xbs, yb)
    boot_full.append(float(np.exp(lrb.coef_[0][coef_idx])))

out = {
    'n_cases': int(len(merged)),
    'n_vaso_users': int((res['vaso_any'] == 1).sum()),
    'n_vaso_users_with_inferred_event': int(((res['vaso_any'] == 1) & (res['n_inferred_events'] > 0)).sum()),
    'median_minutes_excluded_users': float(res.loc[res['vaso_any'] == 1, 'mins_excluded'].median()),
    'mean_minutes_excluded_users': float(res.loc[res['vaso_any'] == 1, 'mins_excluded'].mean()),
    'training_ridge_or': train_or,
    'training_ridge_ci_lo': float(np.percentile(boot_train, 2.5)),
    'training_ridge_ci_hi': float(np.percentile(boot_train, 97.5)),
    'full_ridge_or': full_or,
    'full_ridge_ci_lo': float(np.percentile(boot_full, 2.5)),
    'full_ridge_ci_hi': float(np.percentile(boot_full, 97.5)),
}
print(json.dumps(out, indent=2))
