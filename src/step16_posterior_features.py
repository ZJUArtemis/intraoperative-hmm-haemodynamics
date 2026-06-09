#!/home/lxk/anaconda3/envs/ana/bin/python
# -*- coding: utf-8 -*-
"""
Script: step16_posterior_features.py | Topic: 8
Purpose: Improve HMM incremental value using richer feature extraction
  - Posterior probabilities (soft HMM output) instead of hard Viterbi states
  - State sequence entropy (temporal complexity / unpredictability)
  - Phase-stratified posterior features (early/mid/late surgery)
  - Prolonged Volatile episode features (clinically meaningful runs)
  - Volatile→Hypotensive transition rate (HMM-unique causal pattern)
  - Enhanced simple-summary comparator (for fair head-to-head)

Outputs (all under outputs/metrics/step16_*):
  step16_new_hmm_features.csv     — per-case feature table
  step16_model_comparison.json    — AUROC / DeLong results
  step16_feature_importance.csv   — L1-selected features and coefficients
"""

import sys, json, logging, gc, warnings
from datetime import datetime
from pathlib import Path
from itertools import combinations

import numpy as np
import pandas as pd
import joblib
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.stats import entropy as shannon_entropy, norm
from scipy.signal import correlate
from sklearn.linear_model import LogisticRegression, LogisticRegressionCV
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score, roc_curve

warnings.filterwarnings('ignore')

# ── Path safety ──────────────────────────────────────────────────────────────
RAW_DATA = Path("/home/lxk/vitaldb/physionet.org")
WORK     = Path("/home/lxk/vitaldb/analysis/topic8_frailty_state")

def safe_path(p):
    assert not str(Path(p).resolve()).startswith(str(RAW_DATA.resolve())), \
        f"FATAL: write to RAW_DATA blocked: {p}"
    return Path(p)

# ── Logging ───────────────────────────────────────────────────────────────────
log_dir = safe_path(WORK / "outputs" / "logs")
log_dir.mkdir(parents=True, exist_ok=True)
ts = datetime.now().strftime("%Y%m%d_%H%M%S")
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[
        logging.FileHandler(log_dir / f"step16_{ts}.log"),
        logging.StreamHandler(sys.stdout),
    ],
)
log = logging.getLogger(__name__)

# ── Constants ─────────────────────────────────────────────────────────────────
FEATURES     = ['MAP', 'HR', 'PP', 'MAP_cv_5min']
ARTIFACT     = {'MAP': (20, 300), 'HR': (20, 250), 'PP': (5, 200), 'MAP_cv_5min': (0, 5)}
OUT_DIR      = safe_path(WORK / "outputs" / "metrics")
FIG_DIR      = safe_path(WORK / "outputs" / "figures")
FIG_DIR.mkdir(parents=True, exist_ok=True)
CB           = ['#0072B2', '#E69F00', '#009E73', '#CC79A7', '#56B4E9', '#D55E00', '#F0E442']

# ── Load artefacts ────────────────────────────────────────────────────────────
log.info("Loading HMM model, scaler, features, clinical data...")
hmm_model = joblib.load(WORK / "models" / "hmm_K3.pkl")
scaler    = joblib.load(WORK / "models" / "scaler.pkl")
feat_df   = pd.read_parquet(WORK / "outputs" / "features" / "features_1min.parquet")
clin_df   = pd.read_csv(WORK / "outputs" / "metrics" / "eligible_cases_with_info.csv")
ss_df     = pd.read_csv(WORK / "outputs" / "metrics" / "state_summaries_K3_primary.csv")

with open(WORK / "outputs" / "metrics" / "train_test_split.json") as f:
    split = json.load(f)
train_ids = set(split["train_ids"])
test_ids  = set(split["test_ids"])
log.info(f"Train n={len(train_ids)}, Test n={len(test_ids)}")

# ── Identify state IDs ────────────────────────────────────────────────────────
means   = hmm_model.means_
cv_idx  = FEATURES.index('MAP_cv_5min')
map_idx = FEATURES.index('MAP')
VOLATILE_ID    = int(np.argmax(means[:, cv_idx]))
HYPOTENSIVE_ID = int(np.argmin(means[:, map_idx]))
if HYPOTENSIVE_ID == VOLATILE_ID:
    sorted_map = np.argsort(means[:, map_idx])
    HYPOTENSIVE_ID = int(sorted_map[1 if sorted_map[0] == VOLATILE_ID else 0])
STABLE_ID = int(({0, 1, 2} - {VOLATILE_ID, HYPOTENSIVE_ID}).pop())
log.info(f"State IDs  →  Stable={STABLE_ID}, Hypotensive={HYPOTENSIVE_ID}, Volatile={VOLATILE_ID}")
log.info(f"  Stable    MAP_cv mean = {means[STABLE_ID, cv_idx]:.3f}")
log.info(f"  Hypoten.  MAP_cv mean = {means[HYPOTENSIVE_ID, cv_idx]:.3f}")
log.info(f"  Volatile  MAP_cv mean = {means[VOLATILE_ID, cv_idx]:.3f}")

# ── Helper: clean one case's feature matrix ───────────────────────────────────
def clean_case(sub: pd.DataFrame) -> pd.DataFrame:
    sub = sub.copy()
    for f in FEATURES:
        if f in ARTIFACT:
            lo, hi = ARTIFACT[f]
            sub[f] = sub[f].clip(lo, hi)
    sub[FEATURES] = sub[FEATURES].interpolate(method='linear', limit=5)
    return sub

# ── Helper: lag-1 autocorrelation (nan-safe) ──────────────────────────────────
def lag1_autocorr(x: np.ndarray) -> float:
    if len(x) < 4:
        return np.nan
    x = x - x.mean()
    if x.std() < 1e-12:
        return 0.0
    c = np.correlate(x, x, mode='full')
    c /= (np.var(x) * len(x))
    return float(c[len(x)])  # lag-1 normalised

# ── Helper: entropy of empirical distribution ─────────────────────────────────
def empirical_entropy(x: np.ndarray, bins: int = 10) -> float:
    counts, _ = np.histogram(x, bins=bins)
    counts = counts[counts > 0].astype(float)
    return float(shannon_entropy(counts / counts.sum()))

# ── Helper: count runs of `target_state` lasting >= min_len ──────────────────
def count_prolonged_runs(states: np.ndarray, target: int, min_len: int = 5):
    runs, current = [], 0
    for s in states:
        if s == target:
            current += 1
        else:
            if current > 0:
                runs.append(current)
            current = 0
    if current > 0:
        runs.append(current)
    prolonged = [r for r in runs if r >= min_len]
    return len(prolonged), sum(prolonged), (max(prolonged) if prolonged else 0)

# ── Helper: DeLong test ───────────────────────────────────────────────────────
def delong_test(y_true, s1, s2):
    y = np.array(y_true, dtype=float)
    s1, s2 = np.array(s1), np.array(s2)
    n1 = int(y.sum()); n0 = len(y) - n1

    def auc_and_var(yt, ys):
        pos, neg = ys[yt == 1], ys[yt == 0]
        auc = roc_auc_score(yt, ys)
        v10 = np.var([np.mean(p > neg) for p in pos]) / n1 if n1 > 1 else 0
        v01 = np.var([np.mean(q < pos) for q in neg]) / n0 if n0 > 1 else 0
        return auc, v10 + v01

    a1, var1 = auc_and_var(y, s1)
    a2, var2 = auc_and_var(y, s2)
    pi, ni = np.where(y == 1)[0], np.where(y == 0)[0]
    r10_1 = np.array([np.mean(s1[pi[i]] > s1[ni]) for i in range(n1)])
    r10_2 = np.array([np.mean(s2[pi[i]] > s2[ni]) for i in range(n1)])
    r01_1 = np.array([np.mean(s1[ni[j]] < s1[pi]) for j in range(n0)])
    r01_2 = np.array([np.mean(s2[ni[j]] < s2[pi]) for j in range(n0)])
    cov = np.cov(r10_1, r10_2)[0, 1] / n1 + np.cov(r01_1, r01_2)[0, 1] / n0
    se  = max(np.sqrt(var1 + var2 - 2 * cov), 1e-12)
    z   = (a1 - a2) / se
    p   = float(2 * (1 - norm.cdf(abs(z))))
    return a1, a2, a1 - a2, z, p

# ── Bootstrap AUROC CI ────────────────────────────────────────────────────────
def bootstrap_auroc(y, s, n=1000, seed=42):
    rng = np.random.default_rng(seed)
    aucs = []
    for _ in range(n):
        idx = rng.integers(0, len(y), len(y))
        if len(np.unique(y[idx])) < 2:
            continue
        aucs.append(roc_auc_score(y[idx], s[idx]))
    return float(np.percentile(aucs, 2.5)), float(np.percentile(aucs, 97.5))

# ═════════════════════════════════════════════════════════════════════════════
# STEP 1: Compute rich HMM features per case using posterior probabilities
# ═════════════════════════════════════════════════════════════════════════════
log.info("=" * 65)
log.info("STEP 1: Computing posterior-based HMM features per case")
log.info("=" * 65)

records = []
all_case_ids = feat_df['caseid'].unique()
n_skipped = 0

for i, cid in enumerate(all_case_ids):
    if i % 300 == 0:
        log.info(f"  Processing {i}/{len(all_case_ids)}  (skipped so far: {n_skipped})")
        gc.collect()

    sub = feat_df[feat_df['caseid'] == cid].sort_values('time_min').copy()
    sub = clean_case(sub)
    sub_clean = sub[FEATURES].dropna()

    if len(sub_clean) < 10:
        n_skipped += 1
        continue

    X = scaler.transform(sub_clean.values.astype(np.float32))

    try:
        states_hard = hmm_model.predict(X)              # Viterbi hard states
        posteriors  = hmm_model.predict_proba(X)        # (T, 3) soft posteriors
    except Exception as e:
        log.warning(f"Case {cid}: HMM decode failed – {e}")
        n_skipped += 1
        continue

    T = len(states_hard)
    vol_post  = posteriors[:, VOLATILE_ID]
    hypo_post = posteriors[:, HYPOTENSIVE_ID]
    stab_post = posteriors[:, STABLE_ID]

    # ── Phase indices (early 20% / mid 60% / late 20%) ───────────────────────
    e_end = max(1, int(0.20 * T))
    l_start = min(T - 1, int(0.80 * T))

    def phase_mean(arr, phase):
        if phase == 'early': s = arr[:e_end]
        elif phase == 'mid':  s = arr[e_end:l_start]
        else:                  s = arr[l_start:]
        return float(s.mean()) if len(s) > 0 else np.nan

    # ── Prolonged Volatile episodes ───────────────────────────────────────────
    n_prol_5m, total_prol_5m, max_prol_5m  = count_prolonged_runs(states_hard, VOLATILE_ID, 5)
    n_prol_10m, total_prol_10m, _           = count_prolonged_runs(states_hard, VOLATILE_ID, 10)

    # ── Volatile→Hypotensive transition count ─────────────────────────────────
    vh_transitions = sum(
        1 for t in range(T - 1)
        if states_hard[t] == VOLATILE_ID and states_hard[t + 1] == HYPOTENSIVE_ID
    )

    # ── State sequence Shannon entropy ───────────────────────────────────────
    counts_state = np.bincount(states_hard, minlength=3).astype(float) + 1e-10
    seq_entropy  = float(shannon_entropy(counts_state / counts_state.sum()))

    # ── Bigram (transition) entropy ───────────────────────────────────────────
    bigram_counts = {}
    for t in range(T - 1):
        k = (int(states_hard[t]), int(states_hard[t + 1]))
        bigram_counts[k] = bigram_counts.get(k, 0) + 1
    bg_arr = np.array(list(bigram_counts.values()), dtype=float)
    bigram_ent = float(shannon_entropy(bg_arr / bg_arr.sum()))

    # ── Temporal trend of P(Volatile) ────────────────────────────────────────
    time_norm = np.linspace(0, 1, T)
    try:
        vol_trend = float(np.polyfit(time_norm, vol_post, 1)[0])  # slope
    except Exception:
        vol_trend = np.nan

    # ── Early-to-late worsening ratio ─────────────────────────────────────────
    early_mean = float(vol_post[:e_end].mean()) if e_end > 0 else np.nan
    late_mean  = float(vol_post[l_start:].mean()) if (T - l_start) > 0 else np.nan
    if early_mean is not None and early_mean > 1e-6:
        worsen_ratio = late_mean / early_mean if late_mean is not None else np.nan
    else:
        worsen_ratio = np.nan

    # ── P(Volatile) autocorrelation ───────────────────────────────────────────
    vol_autocorr = lag1_autocorr(vol_post)

    rec = {
        'caseid': cid,
        # ── Posterior mean / peak / SD ──
        'mean_vol_post':        float(vol_post.mean()),
        'max_vol_post':         float(vol_post.max()),
        'vol_post_sd':          float(vol_post.std()),
        'vol_post_q75':         float(np.percentile(vol_post, 75)),
        'mean_hypo_post':       float(hypo_post.mean()),
        'max_hypo_post':        float(hypo_post.max()),
        'integrated_burden':    float((vol_post + hypo_post).mean()),
        # ── Phase-stratified posteriors ──
        'early_vol_post':       phase_mean(vol_post,  'early'),
        'mid_vol_post':         phase_mean(vol_post,  'mid'),
        'late_vol_post':        phase_mean(vol_post,  'late'),
        'early_hypo_post':      phase_mean(hypo_post, 'early'),
        'mid_hypo_post':        phase_mean(hypo_post, 'mid'),
        'late_hypo_post':       phase_mean(hypo_post, 'late'),
        # ── Sequence complexity ──
        'seq_entropy':          seq_entropy,
        'bigram_entropy':       bigram_ent,
        'vol_post_autocorr':    vol_autocorr,
        # ── Temporal dynamics ──
        'vol_trend':            vol_trend,
        'worsen_ratio':         worsen_ratio,
        # ── Prolonged Volatile episodes ──
        'n_prolonged_vol_5m':   n_prol_5m,
        'total_prolonged_min':  total_prol_5m,
        'max_prolonged_min':    max_prol_5m,
        'n_prolonged_vol_10m':  n_prol_10m,
        # ── HMM-unique: Volatile→Hypotensive transitions ──
        'vh_transitions':       vh_transitions,
        'vh_rate_hr':           vh_transitions / (T / 60.0) if T > 0 else 0.0,
    }
    records.append(rec)

log.info(f"Computed new features for {len(records)} cases (skipped {n_skipped})")
new_feat_df = pd.DataFrame(records)
out_feat = safe_path(OUT_DIR / "step16_new_hmm_features.csv")
new_feat_df.to_csv(out_feat, index=False)
log.info(f"Saved new features → {out_feat}")

# ═════════════════════════════════════════════════════════════════════════════
# STEP 2: Compute enhanced simple summaries (fair comparator Model E_enh)
# ═════════════════════════════════════════════════════════════════════════════
log.info("=" * 65)
log.info("STEP 2: Enhanced simple intraoperative summaries")
log.info("=" * 65)

enh_records = []
for cid, grp in feat_df.groupby('caseid'):
    grp = grp.sort_values('time_min').copy()
    for f in ['MAP', 'HR', 'MAP_cv_5min']:
        if f in ARTIFACT:
            lo, hi = ARTIFACT[f]
            grp[f] = grp[f].clip(lo, hi)
    grp[['MAP', 'HR', 'MAP_cv_5min']] = grp[['MAP', 'HR', 'MAP_cv_5min']].interpolate(
        method='linear', limit=5)

    map_v  = grp['MAP'].dropna().values
    hr_v   = grp['HR'].dropna().values
    cv_v   = grp['MAP_cv_5min'].dropna().values if 'MAP_cv_5min' in grp.columns else np.array([])

    if len(map_v) < 10:
        continue

    # Standard Model E features
    mean_map = float(map_v.mean())
    map_sd   = float(map_v.std())
    pct_lt65 = float((map_v < 65).mean() * 100)
    mean_hr  = float(hr_v.mean()) if len(hr_v) > 0 else np.nan

    # Enhanced: signal complexity that HMM-features can compete against
    map_autocorr  = lag1_autocorr(map_v)
    hr_map_corr   = (float(np.corrcoef(map_v[:min(len(map_v), len(hr_v))],
                                       hr_v[:min(len(map_v), len(hr_v))])[0, 1])
                     if len(hr_v) >= 4 else np.nan)
    map_ent       = empirical_entropy(map_v, bins=10)
    mean_map_cv5  = float(cv_v.mean()) if len(cv_v) > 0 else np.nan
    map_cv5_sd    = float(cv_v.std())  if len(cv_v) > 1 else np.nan

    enh_records.append({
        'caseid':        cid,
        # Model E (original)
        'mean_map':      mean_map,
        'map_sd':        map_sd,
        'pct_lt65':      pct_lt65,
        'mean_hr':       mean_hr,
        # Enhanced additions
        'map_autocorr':  map_autocorr,
        'hr_map_corr':   hr_map_corr,
        'map_entropy':   map_ent,
        'mean_map_cv5':  mean_map_cv5,
        'map_cv5_sd':    map_cv5_sd,
    })

enh_df = pd.DataFrame(enh_records)
log.info(f"Enhanced summaries computed for {len(enh_df)} cases")

# ═════════════════════════════════════════════════════════════════════════════
# STEP 3: Assemble per-case dataset
# ═════════════════════════════════════════════════════════════════════════════
log.info("=" * 65)
log.info("STEP 3: Merging all features + clinical info")
log.info("=" * 65)

clin_df['icu']       = (clin_df['icu_days'] > 0).astype(float)
clin_df['sex_male']  = (clin_df['sex'] == 'M').astype(float)
clin_df['asa_3plus'] = (clin_df['asa'] >= 3).astype(float)
clin_df['emop']      = clin_df['emop'].fillna(0).astype(float)
clin_df['vasopressor'] = (
    (clin_df.get('intraop_eph', pd.Series(0, index=clin_df.index)).fillna(0) > 0) |
    (clin_df.get('intraop_phe', pd.Series(0, index=clin_df.index)).fillna(0) > 0)
).astype(int)

# Old Viterbi HMM features from existing state_summaries
ss_df['pct_volatile']       = ss_df['pct_frail']
ss_df['transition_rate_hr'] = ss_df['n_transitions'] / (ss_df['n_timepoints'] / 60.0)
ss_df['max_streak_pct']     = ss_df['max_frail_streak'] / ss_df['n_timepoints']

PREOP = ['age', 'sex_male', 'bmi', 'asa_3plus', 'emop']

merged = (
    clin_df[PREOP + ['caseid', 'icu', 'vasopressor']]
    .merge(ss_df[['caseid', 'pct_volatile', 'transition_rate_hr', 'max_streak_pct']], on='caseid')
    .merge(enh_df, on='caseid')
    .merge(new_feat_df, on='caseid')
)
log.info(f"Merged dataset: {len(merged)} cases, {merged.shape[1]} columns")

train_df = merged[merged['caseid'].isin(train_ids)].copy()
test_df  = merged[merged['caseid'].isin(test_ids)].copy()
y_train  = train_df['icu'].values
y_test   = test_df['icu'].values
log.info(f"Train n={len(train_df)} ICU={y_train.mean()*100:.1f}%, "
         f"Test n={len(test_df)} ICU={y_test.mean()*100:.1f}%")

# ═════════════════════════════════════════════════════════════════════════════
# STEP 4: Model fitting utilities
# ═════════════════════════════════════════════════════════════════════════════

def fit_lr(X_tr, y_tr, X_te, C=1.0, penalty='l2'):
    sc = StandardScaler()
    Xtr_s = sc.fit_transform(X_tr)
    Xte_s = sc.transform(X_te)
    lr = LogisticRegression(max_iter=3000, C=C, penalty=penalty,
                            solver='lbfgs', random_state=42)
    lr.fit(Xtr_s, y_tr)
    return lr.predict_proba(Xte_s)[:, 1], lr, sc

def get_X(df, cols):
    X = df[cols].copy()
    meds = X.median()
    X = X.fillna(meds)
    return X.values.astype(float), meds

def evaluate(name, cols, train_df, test_df, y_train, y_test, C=1.0):
    X_tr, _ = get_X(train_df, cols)
    X_te, _ = get_X(test_df,  cols)
    probs, lr, sc = fit_lr(X_tr, y_train, X_te, C=C)
    auc  = float(roc_auc_score(y_test, probs))
    lo, hi = bootstrap_auroc(y_test, probs)
    log.info(f"  {name:40s} AUROC={auc:.4f} (95%CI {lo:.3f}–{hi:.3f})")
    return probs, auc, lo, hi, lr, sc

# ═════════════════════════════════════════════════════════════════════════════
# STEP 5: Model comparisons
# ═════════════════════════════════════════════════════════════════════════════
log.info("=" * 65)
log.info("STEP 5: Model comparisons")
log.info("=" * 65)

PREOP_CONT = ['age', 'bmi']
results = {}

# ─── MODEL A: Pre-operative baseline (reference) ─────────────────────────────
log.info("Model A — pre-op only:")
prA, aucA, loA, hiA, _, _ = evaluate("A: Pre-op only", PREOP, train_df, test_df, y_train, y_test)
results['A_preop'] = dict(auroc=aucA, ci_lo=loA, ci_hi=hiA)

# ─── MODEL E: Vasopressor-free simple summaries (step13 baseline) ─────────────
E_COLS = PREOP + ['mean_map', 'map_sd', 'pct_lt65', 'mean_hr']
log.info("Model E — simple intraop (no vasopressor, same as step13):")
prE, aucE, loE, hiE, _, _ = evaluate("E: Simple (no vaso)", E_COLS, train_df, test_df, y_train, y_test)
results['E_simple_novaso'] = dict(auroc=aucE, ci_lo=loE, ci_hi=hiE)

# ─── MODEL C: Old Viterbi HMM features (step13 Model C) ──────────────────────
C_COLS = PREOP + ['pct_volatile', 'transition_rate_hr', 'max_streak_pct']
log.info("Model C — Viterbi HMM features (step13):")
prC, aucC, loC, hiC, _, _ = evaluate("C: Viterbi HMM (step13)", C_COLS, train_df, test_df, y_train, y_test)
results['C_viterbi_hmm'] = dict(auroc=aucC, ci_lo=loC, ci_hi=hiC)

# ─── MODEL E_ENH: Enhanced simple summaries ───────────────────────────────────
E_ENH_COLS = E_COLS + ['map_autocorr', 'hr_map_corr', 'map_entropy', 'mean_map_cv5', 'map_cv5_sd']
log.info("Model E_enh — enhanced simple summaries:")
prE_enh, aucE_enh, loE_enh, hiE_enh, _, _ = evaluate(
    "E_enh: Enhanced simple", E_ENH_COLS, train_df, test_df, y_train, y_test)
results['E_enhanced'] = dict(auroc=aucE_enh, ci_lo=loE_enh, ci_hi=hiE_enh)

# ─── MODEL C_POST_CORE: Core posterior features ───────────────────────────────
C_POST_CORE_COLS = PREOP + [
    'mean_vol_post',    # soft pct_volatile equivalent
    'max_vol_post',     # peak instability
    'vol_post_sd',      # temporal variability
    'mid_vol_post',     # mid-surgery phase
    'mid_hypo_post',    # mid-surgery hypotension
    'seq_entropy',      # state sequence complexity
]
log.info("Model C_post_core — posterior core features:")
prC_pc, aucC_pc, loC_pc, hiC_pc, _, _ = evaluate(
    "C_post_core: Posterior core", C_POST_CORE_COLS, train_df, test_df, y_train, y_test)
results['C_post_core'] = dict(auroc=aucC_pc, ci_lo=loC_pc, ci_hi=hiC_pc)

# ─── MODEL C_POST_FULL: All new HMM features ─────────────────────────────────
NEW_HMM_ALL = [
    'mean_vol_post', 'max_vol_post', 'vol_post_sd', 'vol_post_q75',
    'mean_hypo_post', 'max_hypo_post', 'integrated_burden',
    'early_vol_post', 'mid_vol_post', 'late_vol_post',
    'early_hypo_post', 'mid_hypo_post', 'late_hypo_post',
    'seq_entropy', 'bigram_entropy', 'vol_post_autocorr',
    'vol_trend', 'worsen_ratio',
    'n_prolonged_vol_5m', 'total_prolonged_min', 'max_prolonged_min',
    'n_prolonged_vol_10m',
    'vh_transitions', 'vh_rate_hr',
]
NEW_HMM_ALL = [c for c in NEW_HMM_ALL if c in merged.columns]

C_POST_FULL_COLS = PREOP + NEW_HMM_ALL
log.info("Model C_post_full — all new HMM features (L2):")
prC_pf, aucC_pf, loC_pf, hiC_pf, _, _ = evaluate(
    "C_post_full: All new HMM", C_POST_FULL_COLS, train_df, test_df, y_train, y_test)
results['C_post_full'] = dict(auroc=aucC_pf, ci_lo=loC_pf, ci_hi=hiC_pf)

# ─── MODEL C_LASSO: L1-selected new HMM features ──────────────────────────────
log.info("Model C_lasso — L1 feature selection on training set only...")

X_tr_all, meds_all = get_X(train_df, NEW_HMM_ALL)
X_te_all, _        = get_X(test_df,  NEW_HMM_ALL)

sc_lasso = StandardScaler()
X_tr_s = sc_lasso.fit_transform(X_tr_all)
X_te_s = sc_lasso.transform(X_te_all)

# Cross-validate C on training set
lasso_cv = LogisticRegressionCV(
    Cs=10, cv=5, penalty='l1', solver='liblinear',
    scoring='roc_auc', max_iter=3000, random_state=42, refit=True
)
lasso_cv.fit(X_tr_s, y_train)
best_C = float(lasso_cv.C_[0])
log.info(f"  Best L1 C = {best_C:.4f}")

coefs = lasso_cv.coef_[0]
selected_mask  = np.abs(coefs) > 1e-6
selected_names = np.array(NEW_HMM_ALL)[selected_mask]
log.info(f"  L1 selected {selected_mask.sum()}/{len(NEW_HMM_ALL)} features: {list(selected_names)}")

feat_imp_df = pd.DataFrame({
    'feature': NEW_HMM_ALL,
    'coef':    coefs,
    'selected': selected_mask,
}).sort_values('coef', key=abs, ascending=False)
feat_imp_df.to_csv(safe_path(OUT_DIR / "step16_feature_importance.csv"), index=False)
log.info(f"Saved feature importance → {OUT_DIR}/step16_feature_importance.csv")

# Re-fit L2 with selected features only (more stable generalisation)
if selected_mask.sum() >= 2:
    sel_names = list(selected_names)
    C_LASSO_COLS = PREOP + sel_names
    log.info(f"Model C_lasso — L2 on L1-selected features:")
    prC_ls, aucC_ls, loC_ls, hiC_ls, _, _ = evaluate(
        "C_lasso: L1-selected+L2", C_LASSO_COLS, train_df, test_df, y_train, y_test)
    results['C_lasso_selected'] = dict(auroc=aucC_ls, ci_lo=loC_ls, ci_hi=hiC_ls,
                                       selected_features=sel_names)
else:
    prC_ls, aucC_ls = prC_pf, aucC_pf
    log.warning("L1 selected < 2 features; using full posterior model as fallback")

# ─── MODEL C_BEST: Hand-curated best-performing subset ───────────────────────
# Combining strongest posterior features + phase-stratified + complexity
C_BEST_COLS = PREOP + [
    'mean_vol_post',
    'max_vol_post',
    'mid_vol_post',
    'mid_hypo_post',
    'vol_post_sd',
    'seq_entropy',
    'n_prolonged_vol_5m',
    'vh_rate_hr',
    'worsen_ratio',
    'vol_post_autocorr',
]
C_BEST_COLS = [c for c in C_BEST_COLS if c in merged.columns]
log.info("Model C_best — curated best posterior subset:")
prC_best, aucC_best, loC_best, hiC_best, _, _ = evaluate(
    "C_best: Curated posterior", C_BEST_COLS, train_df, test_df, y_train, y_test)
results['C_best'] = dict(auroc=aucC_best, ci_lo=loC_best, ci_hi=hiC_best)

# ─── KEY COMPARISON: Best new HMM vs Enhanced Simple ─────────────────────────
log.info("=" * 65)
log.info("KEY COMPARISONS (DeLong)")
log.info("=" * 65)

comparisons = {}

def delong_report(name, pr1, pr2, y=y_test):
    a1, a2, d, z, p = delong_test(y, pr1, pr2)
    log.info(f"  {name}: AUROC={a1:.4f} vs {a2:.4f}  ΔAUROC={d:+.4f}  z={z:.2f}  P={p:.4f}")
    return dict(auroc1=a1, auroc2=a2, delta=d, z=z, p=p)

comparisons['C_best_vs_E']         = delong_report("C_best vs E (main)",           prC_best, prE)
comparisons['C_best_vs_E_enh']     = delong_report("C_best vs E_enh (fair)",       prC_best, prE_enh)
comparisons['C_post_core_vs_E']    = delong_report("C_post_core vs E",             prC_pc,   prE)
comparisons['C_lasso_vs_E']        = delong_report("C_lasso vs E",                 prC_ls,   prE)
comparisons['C_best_vs_C_viterbi'] = delong_report("C_best vs C_viterbi (gain)",   prC_best, prC)
comparisons['C_best_vs_A']         = delong_report("C_best vs A (total increment)", prC_best, prA)
comparisons['E_vs_A']              = delong_report("E vs A",                        prE,      prA)
comparisons['E_enh_vs_E']          = delong_report("E_enh vs E",                    prE_enh,  prE)

# ═════════════════════════════════════════════════════════════════════════════
# STEP 6: ROC comparison figure
# ═════════════════════════════════════════════════════════════════════════════
log.info("Generating ROC comparison figure...")

fig, ax = plt.subplots(figsize=(9, 7))
plot_models = [
    (prA,      aucA,       loA,       hiA,       "A: Pre-op only",                CB[0], '--'),
    (prE,      aucE,       loE,       hiE,       "E: Simple summaries (no vaso)", CB[1], '--'),
    (prE_enh,  aucE_enh,  loE_enh,  hiE_enh,  "E_enh: Enhanced simple",        CB[5], ':'),
    (prC,      aucC,       loC,       hiC,       "C: Viterbi HMM (step13)",       CB[2], '-.'),
    (prC_pc,   aucC_pc,   loC_pc,   hiC_pc,   "C_post_core: Posterior core",   CB[3], '-'),
    (prC_best, aucC_best, loC_best, hiC_best, "C_best: Curated posterior",     CB[4], '-'),
]
for pr, auc, lo, hi, label, color, ls in plot_models:
    fpr, tpr, _ = roc_curve(y_test, pr)
    ax.plot(fpr, tpr, color=color, linestyle=ls, linewidth=2,
            label=f'{label}\nAUROC={auc:.3f} (95%CI {lo:.3f}–{hi:.3f})')

ax.plot([0, 1], [0, 1], 'k--', linewidth=1, alpha=0.4)
ax.set_xlabel('1 − Specificity', fontsize=12)
ax.set_ylabel('Sensitivity', fontsize=12)
ax.set_title('ROC Curves — Posterior HMM vs Simple Summaries', fontsize=13, fontweight='bold')
ax.legend(loc='lower right', fontsize=7.5)
ax.set_xlim([0, 1]); ax.set_ylim([0, 1])
ax.grid(alpha=0.25)
fig.tight_layout()
roc_path = safe_path(FIG_DIR / "step16_roc_comparison.png")
fig.savefig(roc_path, dpi=300, bbox_inches='tight')
plt.close(fig)
log.info(f"Saved ROC figure → {roc_path}")

# ─── Feature importance bar chart ────────────────────────────────────────────
top_feat = feat_imp_df[feat_imp_df['selected']].head(12)
if len(top_feat) > 0:
    fig2, ax2 = plt.subplots(figsize=(8, 4))
    ax2.barh(top_feat['feature'][::-1], top_feat['coef'][::-1],
             color=[CB[4] if v > 0 else CB[5] for v in top_feat['coef'][::-1]])
    ax2.axvline(0, color='k', linewidth=0.8)
    ax2.set_xlabel('L1 Logistic Regression Coefficient', fontsize=11)
    ax2.set_title('L1-Selected HMM Feature Coefficients', fontsize=12, fontweight='bold')
    fig2.tight_layout()
    fig2.savefig(safe_path(FIG_DIR / "step16_feature_coefs.png"), dpi=300, bbox_inches='tight')
    plt.close(fig2)
    log.info("Saved feature coefficient figure")

# ═════════════════════════════════════════════════════════════════════════════
# STEP 7: Save all results
# ═════════════════════════════════════════════════════════════════════════════
output = {
    "auroc_table":   results,
    "comparisons":   comparisons,
    "best_model":    "C_best",
    "best_features": C_BEST_COLS,
    "lasso_selected": list(selected_names) if selected_mask.sum() >= 2 else [],
    "run_timestamp": ts,
}
out_json = safe_path(OUT_DIR / "step16_model_comparison.json")
with open(out_json, 'w') as f:
    json.dump(output, f, indent=2)
log.info(f"Results saved → {out_json}")

# ─── Final summary table ──────────────────────────────────────────────────────
log.info("")
log.info("=" * 65)
log.info("SUMMARY")
log.info("=" * 65)
log.info(f"{'Model':<38} {'AUROC':>7}  {'95%CI':>16}  {'vs E ΔAUROC':>12}  {'P':>8}")
log.info("-" * 90)

def print_row(name, auc, lo, hi, pr_model, pr_e=prE, y=y_test):
    _, _, d, _, p = delong_test(y, pr_model, pr_e)
    log.info(f"{name:<38} {auc:>7.4f}  [{lo:.3f}–{hi:.3f}]  {d:>+12.4f}  {p:>8.4f}")

print_row("A: Pre-op only",              aucA,      loA,      hiA,      prA)
print_row("E: Simple (no vaso)",         aucE,      loE,      hiE,      prE,   prE, y_test)
print_row("E_enh: Enhanced simple",      aucE_enh,  loE_enh,  hiE_enh,  prE_enh)
print_row("C: Viterbi HMM (step13)",     aucC,      loC,      hiC,      prC)
print_row("C_post_core: Posterior core", aucC_pc,   loC_pc,   hiC_pc,   prC_pc)
print_row("C_best: Curated posterior",   aucC_best, loC_best, hiC_best, prC_best)
print_row("C_lasso: L1-selected",        aucC_ls,   loC_ls,   hiC_ls,   prC_ls)

log.info("=" * 65)
log.info("DONE. Check step16_model_comparison.json for full results.")
