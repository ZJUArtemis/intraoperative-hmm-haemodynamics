#!/home/lxk/anaconda3/envs/ana/bin/python
# -*- coding: utf-8 -*-
"""
Script: step16b_bootstrap_optimism.py | Topic: 8
Purpose: Bootstrap optimism correction for the new posterior HMM models.
  Estimates overfitting bias and provides corrected AUROC.
  Uses the same 500-resample protocol as the original paper's step13.

Key question: does C_lasso (AUROC 0.802) survive optimism correction?
"""

import sys, json, logging, gc, warnings
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import joblib
from scipy.stats import norm
from sklearn.linear_model import LogisticRegression, LogisticRegressionCV
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score

warnings.filterwarnings('ignore')

RAW_DATA = Path("/home/lxk/vitaldb/physionet.org")
WORK     = Path("/home/lxk/vitaldb/analysis/topic8_frailty_state")

def safe_path(p):
    assert not str(Path(p).resolve()).startswith(str(RAW_DATA.resolve()))
    return Path(p)

log_dir = safe_path(WORK / "outputs" / "logs")
log_dir.mkdir(parents=True, exist_ok=True)
ts = datetime.now().strftime("%Y%m%d_%H%M%S")
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[
        logging.FileHandler(log_dir / f"step16b_{ts}.log"),
        logging.StreamHandler(sys.stdout),
    ],
)
log = logging.getLogger(__name__)

OUT_DIR = safe_path(WORK / "outputs" / "metrics")

# ── Load merged dataset built by step16 ──────────────────────────────────────
log.info("Loading data from step16 outputs...")

new_hmm = pd.read_csv(WORK / "outputs" / "metrics" / "step16_new_hmm_features.csv")
clin    = pd.read_csv(WORK / "outputs" / "metrics" / "eligible_cases_with_info.csv")
ss      = pd.read_csv(WORK / "outputs" / "metrics" / "state_summaries_K3_primary.csv")

with open(WORK / "outputs" / "metrics" / "train_test_split.json") as f:
    split = json.load(f)
train_ids = set(split["train_ids"])
test_ids  = set(split["test_ids"])

# Clinical
clin['icu']       = (clin['icu_days'] > 0).astype(float)
clin['sex_male']  = (clin['sex'] == 'M').astype(float)
clin['asa_3plus'] = (clin['asa'] >= 3).astype(float)
clin['emop']      = clin['emop'].fillna(0).astype(float)

# Old Viterbi
ss['pct_volatile']       = ss['pct_frail']
ss['transition_rate_hr'] = ss['n_transitions'] / (ss['n_timepoints'] / 60.0)
ss['max_streak_pct']     = ss['max_frail_streak'] / ss['n_timepoints']

# Simple summaries from step16 (recomputed inline to match step13)
# We'll use step16's new_hmm_features which has per-case data
# For simple summaries, reconstruct from features_1min
from pathlib import Path as P
feat_df = pd.read_parquet(WORK / "outputs" / "features" / "features_1min.parquet")

ARTIFACT = {'MAP': (20, 300), 'HR': (20, 250), 'PP': (5, 200), 'MAP_cv_5min': (0, 5)}

enh_records = []
for cid, grp in feat_df.groupby('caseid'):
    grp = grp.sort_values('time_min').copy()
    for f in ['MAP', 'HR']:
        grp[f] = grp[f].clip(*ARTIFACT[f])
    grp[['MAP', 'HR']] = grp[['MAP', 'HR']].interpolate(method='linear', limit=5)
    map_v = grp['MAP'].dropna().values
    hr_v  = grp['HR'].dropna().values
    if len(map_v) < 10:
        continue
    enh_records.append({
        'caseid':   cid,
        'mean_map': float(map_v.mean()),
        'map_sd':   float(map_v.std()),
        'pct_lt65': float((map_v < 65).mean() * 100),
        'mean_hr':  float(hr_v.mean()) if len(hr_v) > 0 else np.nan,
    })
simple_df = pd.DataFrame(enh_records)

PREOP = ['age', 'sex_male', 'bmi', 'asa_3plus', 'emop']

merged = (
    clin[PREOP + ['caseid', 'icu']]
    .merge(ss[['caseid', 'pct_volatile', 'transition_rate_hr', 'max_streak_pct']], on='caseid')
    .merge(simple_df, on='caseid')
    .merge(new_hmm, on='caseid')
)
log.info(f"Merged: {len(merged)} cases, {merged.shape[1]} cols")

# ── Feature sets ──────────────────────────────────────────────────────────────
E_COLS = PREOP + ['mean_map', 'map_sd', 'pct_lt65', 'mean_hr']

# L1-selected features from step16
with open(WORK / "outputs" / "metrics" / "step16_model_comparison.json") as f:
    s16 = json.load(f)
lasso_selected = s16.get('lasso_selected', [])
# Clean np.str_ formatting if present
lasso_selected = [str(x).replace("np.str_('", "").replace("')", "") for x in lasso_selected]
log.info(f"L1-selected features from step16: {lasso_selected}")

C_LASSO_COLS = PREOP + lasso_selected
C_BEST_COLS  = PREOP + [
    'mean_vol_post', 'max_vol_post', 'mid_vol_post', 'mid_hypo_post',
    'vol_post_sd', 'seq_entropy', 'n_prolonged_vol_5m', 'vh_rate_hr',
    'worsen_ratio', 'vol_post_autocorr',
]
C_BEST_COLS = [c for c in C_BEST_COLS if c in merged.columns]
C_LASSO_COLS = [c for c in C_LASSO_COLS if c in merged.columns]

# ── Train / test ───────────────────────────────────────────────────────────────
train_df = merged[merged['caseid'].isin(train_ids)].copy()
test_df  = merged[merged['caseid'].isin(test_ids)].copy()
y_train  = train_df['icu'].values
y_test   = test_df['icu'].values

def fit_proba(X_tr, y_tr, X_te, C=1.0):
    sc = StandardScaler()
    lr = LogisticRegression(max_iter=3000, C=C, solver='lbfgs', random_state=42)
    lr.fit(sc.fit_transform(X_tr), y_tr)
    return lr.predict_proba(sc.transform(X_te))[:, 1]

def get_X(df, cols):
    X = df[cols].fillna(df[cols].median()).values.astype(float)
    return X

# ── Apparent AUROC on test set ────────────────────────────────────────────────
log.info("\n── Apparent (test-set) AUROC ──")
prE_test      = fit_proba(get_X(train_df, E_COLS),       y_train, get_X(test_df, E_COLS))
prC_lasso_test = fit_proba(get_X(train_df, C_LASSO_COLS), y_train, get_X(test_df, C_LASSO_COLS))
prC_best_test  = fit_proba(get_X(train_df, C_BEST_COLS),  y_train, get_X(test_df, C_BEST_COLS))

auc_E_app        = float(roc_auc_score(y_test, prE_test))
auc_lasso_app    = float(roc_auc_score(y_test, prC_lasso_test))
auc_best_app     = float(roc_auc_score(y_test, prC_best_test))
log.info(f"  Model E apparent AUROC:        {auc_E_app:.4f}")
log.info(f"  C_lasso apparent AUROC:        {auc_lasso_app:.4f}")
log.info(f"  C_best apparent AUROC:         {auc_best_app:.4f}")

# ── Bootstrap optimism on TRAINING set (Harrell protocol) ────────────────────
# For each bootstrap resample:
#   1. Fit model on bootstrap sample
#   2. Evaluate on bootstrap sample   → AUC_boot
#   3. Evaluate same model on full training set → AUC_orig
#   4. optimism_b = AUC_boot - AUC_orig
# Optimism estimate = mean(optimism_b)
# Corrected AUROC = apparent - mean(optimism)

N_BOOT = 500
log.info(f"\n── Bootstrap optimism correction (n={N_BOOT} resamples) ──")
log.info("This estimates within-training-set overfitting bias.")

rng = np.random.default_rng(42)
train_arr = train_df.reset_index(drop=True)
y_tr_arr  = y_train.copy()

optimism_E     = []
optimism_lasso = []
optimism_best  = []

for b in range(N_BOOT):
    if b % 50 == 0:
        log.info(f"  Bootstrap {b}/{N_BOOT}...")
        gc.collect()

    idx_boot = rng.integers(0, len(train_arr), len(train_arr))
    boot_df  = train_arr.iloc[idx_boot]
    y_boot   = y_tr_arr[idx_boot]

    if len(np.unique(y_boot)) < 2:
        continue

    try:
        # Model E
        Xe_boot = get_X(boot_df, E_COLS)
        Xe_full = get_X(train_arr, E_COLS)
        pr_eb   = fit_proba(Xe_boot, y_boot, Xe_boot)
        pr_ef   = fit_proba(Xe_boot, y_boot, Xe_full)
        # Avoid degenerate AUCs
        if len(np.unique(y_boot)) >= 2 and len(np.unique(y_tr_arr)) >= 2:
            optimism_E.append(roc_auc_score(y_boot, pr_eb) - roc_auc_score(y_tr_arr, pr_ef))

        # C_lasso
        Xl_boot = get_X(boot_df, C_LASSO_COLS)
        Xl_full = get_X(train_arr, C_LASSO_COLS)
        pr_lb   = fit_proba(Xl_boot, y_boot, Xl_boot)
        pr_lf   = fit_proba(Xl_boot, y_boot, Xl_full)
        optimism_lasso.append(roc_auc_score(y_boot, pr_lb) - roc_auc_score(y_tr_arr, pr_lf))

        # C_best
        Xb_boot = get_X(boot_df, C_BEST_COLS)
        Xb_full = get_X(train_arr, C_BEST_COLS)
        pr_bb   = fit_proba(Xb_boot, y_boot, Xb_boot)
        pr_bf   = fit_proba(Xb_boot, y_boot, Xb_full)
        optimism_best.append(roc_auc_score(y_boot, pr_bb) - roc_auc_score(y_tr_arr, pr_bf))

    except Exception as e:
        continue

opt_E     = float(np.mean(optimism_E))
opt_lasso = float(np.mean(optimism_lasso))
opt_best  = float(np.mean(optimism_best))

log.info(f"\n── Optimism estimates ──")
log.info(f"  Model E optimism:         {opt_E:.4f}")
log.info(f"  C_lasso optimism:         {opt_lasso:.4f}")
log.info(f"  C_best optimism:          {opt_best:.4f}")

corr_E     = auc_E_app     - opt_E
corr_lasso = auc_lasso_app - opt_lasso
corr_best  = auc_best_app  - opt_best

log.info(f"\n── Optimism-corrected AUROC ──")
log.info(f"  Model E:      {auc_E_app:.4f} - {opt_E:.4f} = {corr_E:.4f}")
log.info(f"  C_lasso:      {auc_lasso_app:.4f} - {opt_lasso:.4f} = {corr_lasso:.4f}")
log.info(f"  C_best:       {auc_best_app:.4f} - {opt_best:.4f} = {corr_best:.4f}")

delta_lasso_corrected = corr_lasso - corr_E
delta_best_corrected  = corr_best  - corr_E
log.info(f"\n── Optimism-corrected ΔAUROC (vs E) ──")
log.info(f"  C_lasso - E:  {delta_lasso_corrected:+.4f}")
log.info(f"  C_best  - E:  {delta_best_corrected:+.4f}")

# Save results
out = {
    "apparent": {
        "E":       round(auc_E_app, 4),
        "C_lasso": round(auc_lasso_app, 4),
        "C_best":  round(auc_best_app, 4),
    },
    "optimism": {
        "E":       round(opt_E, 4),
        "C_lasso": round(opt_lasso, 4),
        "C_best":  round(opt_best, 4),
        "n_boot":  N_BOOT,
        "valid_resamples_E":     len(optimism_E),
        "valid_resamples_lasso": len(optimism_lasso),
        "valid_resamples_best":  len(optimism_best),
    },
    "corrected": {
        "E":       round(corr_E, 4),
        "C_lasso": round(corr_lasso, 4),
        "C_best":  round(corr_best, 4),
    },
    "corrected_delta_vs_E": {
        "C_lasso": round(delta_lasso_corrected, 4),
        "C_best":  round(delta_best_corrected, 4),
    },
    "run_timestamp": ts,
}

out_path = safe_path(OUT_DIR / "step16b_optimism_correction.json")
with open(out_path, 'w') as f:
    json.dump(out, f, indent=2)
log.info(f"\nSaved → {out_path}")
log.info("DONE.")
