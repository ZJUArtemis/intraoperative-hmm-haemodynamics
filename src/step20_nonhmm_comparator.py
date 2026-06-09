#!/home/lxk/anaconda3/envs/ana/bin/python
# -*- coding: utf-8 -*-
"""
Script: step20_nonhmm_comparator.py | Topic: 8
Purpose: Build a rich non-HMM temporal feature model from raw time series
  (no latent-state modelling) to serve as the fair comparator for the
  Posterior-HMM model. Addresses Reviewer MC2.

Feature set mirrors the Posterior-HMM feature set in richness but derives
everything directly from observed MAP, HR, PP, and MAP-CV5 signals:
  1. Phase-stratified MAP/HR/PP statistics (mean, std, CV in early/mid/late)
  2. Phase-stratified MAP-CV5 burden (analogous to posterior probability summaries)
  3. Rolling variability statistics (MAP-CV5 percentiles, IQR)
  4. Episode features: count/duration of MAP-CV5 excursions >= threshold
     (analogue of HMM prolonged Volatile episodes, but threshold-based)
  5. Temporal dynamics: autocorrelation, linear trend, early-to-late worsening
  6. Entropy/complexity: Shannon entropy of discretised MAP signal
  7. Transition-like features: count of MAP-CV5 threshold crossings per hour

Output: outputs/metrics/step20_nonhmm_comparator.json
"""

import sys, json, logging, warnings
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import entropy as sp_entropy
from sklearn.linear_model import LogisticRegression, LogisticRegressionCV
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score
from scipy.stats import ttest_rel

warnings.filterwarnings('ignore')

RAW_DATA = Path("/home/lxk/vitaldb/physionet.org")
WORK     = Path("/home/lxk/vitaldb/analysis/topic8_frailty_state")

def safe_path(p):
    assert not str(Path(p).resolve()).startswith(str(RAW_DATA.resolve()))
    return Path(p)

OUT_DIR  = safe_path(WORK / "outputs" / "metrics")
OUT_DIR.mkdir(parents=True, exist_ok=True)
log_dir  = safe_path(WORK / "outputs" / "logs")
log_dir.mkdir(parents=True, exist_ok=True)

ts = datetime.now().strftime("%Y%m%d_%H%M%S")
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[
        logging.FileHandler(log_dir / f"step20_{ts}.log"),
        logging.StreamHandler(sys.stdout),
    ],
)
log = logging.getLogger(__name__)

# ── Load data ──────────────────────────────────────────────────────────────────
log.info("Loading data...")
feat_df = pd.read_parquet(WORK / "outputs" / "features" / "features_1min.parquet")
clin    = pd.read_csv(WORK / "outputs" / "metrics" / "eligible_cases_with_info.csv")

with open(WORK / "outputs" / "metrics" / "train_test_split.json") as f:
    split = json.load(f)
train_ids = set(split['train_ids'])
test_ids  = set(split['test_ids'])

# Also load original Posterior-HMM features for comparison
step16_feat = pd.read_csv(WORK / "outputs" / "metrics" / "step16_new_hmm_features.csv")
with open(WORK / "outputs" / "metrics" / "step16_model_comparison.json") as f:
    s16j = json.load(f)
lasso_sel = [str(x).replace("np.str_('","").replace("')","")
             for x in s16j.get('lasso_selected', [])]

PREOP = ['age', 'sex_male', 'bmi', 'asa_3plus', 'emop']

clin_copy = clin.copy()
clin_copy['icu']       = (clin_copy['icu_days'] > 0).astype(float)
clin_copy['sex_male']  = (clin_copy['sex'] == 'M').astype(float)
clin_copy['asa_3plus'] = (clin_copy['asa'] >= 3).astype(float)
clin_copy['emop']      = clin_copy['emop'].fillna(0).astype(float)

log.info(f"Feature data: {feat_df.shape}, Clinical: {clin_copy.shape}")

# ── Feature extraction: rich non-HMM temporal features ────────────────────────
# Threshold for "high-variability episode": 75th percentile of MAP-CV5 distribution
# (computed on training set only)
train_feat = feat_df[feat_df['caseid'].isin(train_ids)]
MAP_CV5_HIGH_THRESH = float(np.nanpercentile(train_feat['MAP_cv_5min'].dropna(), 75))
MAP_LOW_THRESH = 65.0  # mmHg (standard IOH threshold)
MAP_HIGH_THRESH = 100.0  # mmHg (hypertensive threshold)
log.info(f"MAP-CV5 high-variability threshold (75th pctile, training): {MAP_CV5_HIGH_THRESH:.4f}")

def extract_nonhmm_features(df_case: pd.DataFrame) -> dict:
    """Extract rich non-HMM temporal features for one case."""
    T = len(df_case)
    if T < 10:
        return None

    map_  = df_case['MAP'].values.astype(float)
    hr_   = df_case['HR'].values.astype(float)
    pp_   = df_case['PP'].values.astype(float)
    cv5_  = df_case['MAP_cv_5min'].values.astype(float)

    # Remove NaN
    map_  = np.where(np.isfinite(map_), map_, np.nanmedian(map_))
    hr_   = np.where(np.isfinite(hr_),  hr_,  np.nanmedian(hr_))
    pp_   = np.where(np.isfinite(pp_),  pp_,  np.nanmedian(pp_))
    cv5_  = np.where(np.isfinite(cv5_), cv5_, np.nanmedian(cv5_))

    # Phase boundaries (same as Posterior-HMM model)
    e_end   = max(1, int(T * 0.20))
    l_start = min(T - 1, int(T * 0.80))

    # ── 1. Phase-stratified MAP statistics ─────────────────────────────────────
    phases = {
        'early': (0, e_end),
        'mid':   (e_end, l_start),
        'late':  (l_start, T),
    }
    rec = {}
    for ph, (s, e) in phases.items():
        seg_map = map_[s:e] if e > s else map_[s:s+1]
        seg_hr  = hr_[s:e]  if e > s else hr_[s:s+1]
        seg_cv5 = cv5_[s:e] if e > s else cv5_[s:s+1]
        rec[f'map_mean_{ph}']  = float(np.nanmean(seg_map))
        rec[f'map_std_{ph}']   = float(np.nanstd(seg_map))
        rec[f'map_cv_{ph}']    = float(np.nanstd(seg_map) / (np.nanmean(seg_map) + 1e-6))
        rec[f'cv5_mean_{ph}']  = float(np.nanmean(seg_cv5))
        rec[f'cv5_max_{ph}']   = float(np.nanmax(seg_cv5))
        rec[f'hr_mean_{ph}']   = float(np.nanmean(seg_hr))
        rec[f'pct_map_low_{ph}']  = float(np.mean(seg_map < MAP_LOW_THRESH))
        rec[f'pct_cv5_high_{ph}'] = float(np.mean(seg_cv5 >= MAP_CV5_HIGH_THRESH))

    # ── 2. Global MAP-CV5 summary statistics ───────────────────────────────────
    rec['cv5_mean']   = float(np.nanmean(cv5_))
    rec['cv5_max']    = float(np.nanmax(cv5_))
    rec['cv5_sd']     = float(np.nanstd(cv5_))
    rec['cv5_q75']    = float(np.nanpercentile(cv5_, 75))
    rec['cv5_q90']    = float(np.nanpercentile(cv5_, 90))
    rec['pct_cv5_high'] = float(np.mean(cv5_ >= MAP_CV5_HIGH_THRESH))

    # ── 3. Episode features from CV5 threshold (no HMM) ────────────────────────
    # Count/duration of runs where MAP-CV5 >= threshold (analogue of Volatile episodes)
    in_run = False
    run_len = 0
    episode_lens = []
    for v in cv5_:
        if v >= MAP_CV5_HIGH_THRESH:
            in_run = True
            run_len += 1
        else:
            if in_run:
                episode_lens.append(run_len)
            in_run = False
            run_len = 0
    if in_run:
        episode_lens.append(run_len)

    n_episodes  = len(episode_lens)
    n_prol_5m   = sum(1 for l in episode_lens if l >= 5)
    n_prol_10m  = sum(1 for l in episode_lens if l >= 10)
    max_run     = max(episode_lens) if episode_lens else 0
    total_dur   = sum(episode_lens)

    rec['n_cv5_episodes']    = float(n_episodes)
    rec['n_cv5_prol_5m']     = float(n_prol_5m)
    rec['n_cv5_prol_10m']    = float(n_prol_10m)
    rec['max_cv5_run_min']   = float(max_run)
    rec['total_cv5_dur_pct'] = float(total_dur / T)

    # ── 4. Temporal dynamics (CV5 signal) ──────────────────────────────────────
    autocorr = float(np.corrcoef(cv5_[:-1], cv5_[1:])[0, 1]) if T > 2 else 0.0
    x_t = np.arange(T, dtype=float) / T
    trend = float(np.polyfit(x_t, cv5_, 1)[0]) if T > 1 else 0.0

    early_cv5 = float(np.nanmean(cv5_[:e_end]))
    late_cv5  = float(np.nanmean(cv5_[l_start:]))
    worsen    = late_cv5 / (early_cv5 + 1e-6)

    rec['cv5_autocorr']  = autocorr
    rec['cv5_trend']     = trend
    rec['cv5_worsen']    = worsen

    # ── 5. MAP signal entropy / complexity ─────────────────────────────────────
    # Discretise MAP into 10 bins; compute Shannon entropy
    hist, _ = np.histogram(map_, bins=10, range=(50, 150), density=False)
    hist = hist + 1  # Laplace smoothing
    rec['map_entropy'] = float(sp_entropy(hist / hist.sum()))

    # ── 6. MAP threshold crossings per hour ────────────────────────────────────
    dur_hr = T / 60.0
    # Low MAP crossings (MAP crossing 65 mmHg)
    cross_low  = sum(1 for i in range(T-1)
                     if (map_[i] < MAP_LOW_THRESH) != (map_[i+1] < MAP_LOW_THRESH))
    # High CV5 threshold crossings
    cross_cv5  = sum(1 for i in range(T-1)
                     if (cv5_[i] >= MAP_CV5_HIGH_THRESH) != (cv5_[i+1] >= MAP_CV5_HIGH_THRESH))
    rec['map_low_crossings_hr'] = float(cross_low / dur_hr) if dur_hr > 0 else 0.0
    rec['cv5_crossings_hr']     = float(cross_cv5 / dur_hr) if dur_hr > 0 else 0.0

    # ── 7. Simple HRV-like features ────────────────────────────────────────────
    hr_delta = np.diff(hr_)
    rec['hr_rmssd'] = float(np.sqrt(np.nanmean(hr_delta**2))) if len(hr_delta) > 0 else 0.0

    return rec

log.info("Extracting non-HMM temporal features...")
records = []
for cid, grp in feat_df.groupby('caseid'):
    if cid not in train_ids and cid not in test_ids:
        continue
    grp_sorted = grp.sort_values('time_min')
    r = extract_nonhmm_features(grp_sorted)
    if r is not None:
        r['caseid'] = cid
        records.append(r)

nonhmm_feat = pd.DataFrame(records)
log.info(f"Non-HMM features: {nonhmm_feat.shape} ({len(nonhmm_feat.columns)-1} features)")
nonhmm_feat.to_csv(OUT_DIR / "step20_nonhmm_features.csv", index=False)

# ── Build models ───────────────────────────────────────────────────────────────
# Merge with clinical
merged = (
    clin_copy[PREOP + ['caseid', 'icu']]
    .merge(nonhmm_feat, on='caseid')
)

# Candidate non-HMM feature columns (exclude caseid, icu, preop)
ALL_NONHMM_COLS = [c for c in nonhmm_feat.columns if c != 'caseid']
CANDIDATE_COLS  = PREOP + ALL_NONHMM_COLS

train_df = merged[merged['caseid'].isin(train_ids)].copy()
test_df  = merged[merged['caseid'].isin(test_ids)].copy()

log.info(f"Train: {len(train_df)}, Test: {len(test_df)}")

def get_X(df, cols):
    return df[cols].fillna(df[cols].median()).values.astype(float)

def fit_predict(X_tr, y_tr, X_te, C=1.0):
    sc = StandardScaler()
    lr = LogisticRegression(max_iter=3000, C=C, solver='lbfgs', random_state=42)
    lr.fit(sc.fit_transform(X_tr), y_tr)
    return lr.predict_proba(sc.transform(X_te))[:, 1]

y_train = train_df['icu'].values
y_test  = test_df['icu'].values

# ── LASSO feature selection on training set ────────────────────────────────────
log.info("Running LASSO CV on non-HMM features (training set only)...")
X_train_cand = get_X(train_df, CANDIDATE_COLS)
X_test_cand  = get_X(test_df,  CANDIDATE_COLS)

lasso_cv = LogisticRegressionCV(
    Cs=[0.001, 0.003, 0.01, 0.03, 0.1, 0.3, 1.0, 3.0, 10.0],
    penalty='l1', solver='liblinear',
    cv=5, scoring='roc_auc',
    max_iter=3000, random_state=42, n_jobs=-1,
)
lasso_cv.fit(StandardScaler().fit_transform(X_train_cand), y_train)

best_C = float(lasso_cv.C_[0])
best_coef = lasso_cv.coef_[0]
selected_mask = best_coef != 0
selected_cols = [CANDIDATE_COLS[i] for i in range(len(CANDIDATE_COLS)) if selected_mask[i]]
log.info(f"LASSO selected {sum(selected_mask)}/{len(CANDIDATE_COLS)} features (C={best_C:.4f})")
log.info(f"Selected: {selected_cols}")

# ── Evaluate non-HMM model ────────────────────────────────────────────────────
log.info("Evaluating rich non-HMM temporal feature model...")
X_tr_sel = get_X(train_df, selected_cols)
X_te_sel = get_X(test_df,  selected_cols)
pr_nonhmm = fit_predict(X_tr_sel, y_train, X_te_sel)
auc_nonhmm = float(roc_auc_score(y_test, pr_nonhmm))
log.info(f"Rich non-HMM model AUROC: {auc_nonhmm:.4f}")

# Bootstrap 95% CI for non-HMM AUROC
rng = np.random.default_rng(42)
boot_aucs_nonhmm = []
n_test = len(y_test)
for _ in range(1000):
    idx = rng.choice(n_test, n_test, replace=True)
    if len(np.unique(y_test[idx])) < 2:
        continue
    boot_aucs_nonhmm.append(roc_auc_score(y_test[idx], pr_nonhmm[idx]))
ci_lo_nonhmm = float(np.percentile(boot_aucs_nonhmm, 2.5))
ci_hi_nonhmm = float(np.percentile(boot_aucs_nonhmm, 97.5))
log.info(f"Rich non-HMM 95% CI: {ci_lo_nonhmm:.3f}--{ci_hi_nonhmm:.3f}")

# ── Posterior-HMM model (from step16) for comparison ──────────────────────────
log.info("Loading Posterior-HMM results for comparison...")
merged_hmm = (
    clin_copy[PREOP + ['caseid', 'icu']]
    .merge(step16_feat, on='caseid')
)
C_LASSO = [c for c in PREOP + lasso_sel if c in merged_hmm.columns]

train_hmm = merged_hmm[merged_hmm['caseid'].isin(train_ids)].copy()
test_hmm  = merged_hmm[merged_hmm['caseid'].isin(test_ids)].copy()

X_tr_hmm = get_X(train_hmm, C_LASSO)
X_te_hmm = get_X(test_hmm,  C_LASSO)
pr_hmm   = fit_predict(X_tr_hmm, train_hmm['icu'].values, X_te_hmm)
auc_hmm  = float(roc_auc_score(test_hmm['icu'].values, pr_hmm))
log.info(f"Posterior-HMM AUROC: {auc_hmm:.4f}")

# ── DeLong comparison: Posterior-HMM vs rich non-HMM ─────────────────────────
# Bootstrap-based DeLong test
# Make sure both are evaluated on the same test cases
test_both = set(test_df['caseid']) & set(test_hmm['caseid'])
log.info(f"Common test cases for comparison: {len(test_both)}")

# Get predictions on common test set
test_df_aligned  = test_df[test_df['caseid'].isin(test_both)].sort_values('caseid')
test_hmm_aligned = test_hmm[test_hmm['caseid'].isin(test_both)].sort_values('caseid')

# Refit and predict on aligned test set
X_te_nonhmm_a = get_X(test_df_aligned,  selected_cols)
X_te_hmm_a    = get_X(test_hmm_aligned, C_LASSO)
y_test_a      = test_df_aligned['icu'].values

pr_nonhmm_a = fit_predict(X_tr_sel, y_train, X_te_nonhmm_a)
pr_hmm_a    = fit_predict(X_tr_hmm, train_hmm['icu'].values, X_te_hmm_a)

auc_nonhmm_a = float(roc_auc_score(y_test_a, pr_nonhmm_a))
auc_hmm_a    = float(roc_auc_score(y_test_a, pr_hmm_a))
delta_auroc  = auc_hmm_a - auc_nonhmm_a

# Bootstrap test for the delta
rng2 = np.random.default_rng(123)
n_a  = len(y_test_a)
boot_deltas = []
for _ in range(2000):
    idx = rng2.choice(n_a, n_a, replace=True)
    if len(np.unique(y_test_a[idx])) < 2:
        continue
    d = roc_auc_score(y_test_a[idx], pr_hmm_a[idx]) - roc_auc_score(y_test_a[idx], pr_nonhmm_a[idx])
    boot_deltas.append(d)

boot_deltas = np.array(boot_deltas)
p_value = float(np.mean(np.abs(boot_deltas) >= np.abs(delta_auroc)))  # two-sided
ci_lo_delta = float(np.percentile(boot_deltas, 2.5))
ci_hi_delta = float(np.percentile(boot_deltas, 97.5))

log.info(f"\n══ Non-HMM vs Posterior-HMM comparison ══")
log.info(f"  Rich non-HMM AUROC:          {auc_nonhmm_a:.4f}")
log.info(f"  Posterior-HMM AUROC:         {auc_hmm_a:.4f}")
log.info(f"  ΔAUROC (HMM - non-HMM):      {delta_auroc:+.4f}")
log.info(f"  95% CI of Δ:                 {ci_lo_delta:+.3f} to {ci_hi_delta:+.3f}")
log.info(f"  Bootstrap P (H0: Δ=0):       {p_value:.4f}")

if p_value < 0.05:
    log.info(f"  → HMM model SIGNIFICANTLY {'BETTER' if delta_auroc > 0 else 'WORSE'} than rich non-HMM")
else:
    log.info(f"  → No significant difference between HMM and rich non-HMM models")

# ── Save results ───────────────────────────────────────────────────────────────
out = {
    "description": "Rich non-HMM temporal feature model (no latent-state modelling)",
    "n_candidate_features": len(CANDIDATE_COLS),
    "n_lasso_selected": int(sum(selected_mask)),
    "lasso_best_C": best_C,
    "selected_features": selected_cols,
    "rich_nonhmm_auroc": round(auc_nonhmm, 4),
    "rich_nonhmm_auroc_ci": [round(ci_lo_nonhmm, 3), round(ci_hi_nonhmm, 3)],
    "posterior_hmm_auroc_aligned": round(auc_hmm_a, 4),
    "rich_nonhmm_auroc_aligned": round(auc_nonhmm_a, 4),
    "delta_hmm_minus_nonhmm": round(delta_auroc, 4),
    "delta_ci_95": [round(ci_lo_delta, 3), round(ci_hi_delta, 3)],
    "bootstrap_p_value": round(p_value, 4),
    "n_common_test": len(test_both),
    "map_cv5_high_thresh": round(MAP_CV5_HIGH_THRESH, 4),
    "run_timestamp": ts,
}

out_path = safe_path(OUT_DIR / "step20_nonhmm_comparator.json")
with open(out_path, 'w') as f:
    json.dump(out, f, indent=2)
log.info(f"\nSaved → {out_path}")
