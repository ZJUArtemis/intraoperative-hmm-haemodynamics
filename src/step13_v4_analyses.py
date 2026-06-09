#!/home/lxk/anaconda3/envs/ana/bin/python
# -*- coding: utf-8 -*-
"""
Script: step13_v4_analyses.py | Topic: 8 | Purpose: 4 new analyses for manuscript revision
Analysis 1: Simple intraoperative benchmark model (Model A-D comparison)
Analysis 2: VIF and feature correlation matrix
Analysis 3: Maintenance-only sensitivity analysis
Analysis 4: Sensitivity analysis summary (window sizes + complete-case proxy)
"""

import os
import sys
import json
import logging
import gc
import warnings
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
from scipy import stats
from scipy.stats import mannwhitneyu, norm
from sklearn.linear_model import LogisticRegression, LinearRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score, roc_curve
import joblib

warnings.filterwarnings('ignore')

# === PATH SAFETY ===
RAW_DATA = Path("/home/lxk/vitaldb/physionet.org")
WORK = Path("/home/lxk/vitaldb/analysis/topic8_frailty_state")

def safe_path(p):
    assert not str(Path(p).resolve()).startswith(str(RAW_DATA.resolve())), \
        f"FATAL: Attempted write to RAW_DATA_PATH! {p}"
    return Path(p)

# === LOGGING SETUP ===
log_dir = safe_path(WORK / "outputs" / "logs")
log_dir.mkdir(parents=True, exist_ok=True)
ts = datetime.now().strftime("%Y%m%d_%H%M%S")
log_file = log_dir / f"step13_v4_{ts}.log"
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[
        logging.FileHandler(log_file),
        logging.StreamHandler(sys.stdout)
    ]
)
log = logging.getLogger(__name__)

# === PATHS ===
FEAT_PATH   = WORK / "outputs" / "features" / "features_1min.parquet"
STATE_PATH  = WORK / "outputs" / "metrics" / "state_summaries_K3_primary.csv"
CLIN_PATH   = WORK / "outputs" / "metrics" / "eligible_cases_with_info.csv"
SPLIT_PATH  = WORK / "outputs" / "metrics" / "train_test_split.json"
HMM_PATH    = WORK / "models" / "hmm_K3.pkl"
SCALER_PATH = WORK / "models" / "scaler.pkl"
OUT_JSON    = safe_path(WORK / "outputs" / "metrics" / "step13_v4_results.json")
FIG_DIR     = safe_path(WORK / "outputs" / "figures")
FIG_DIR.mkdir(parents=True, exist_ok=True)

# === COLORBLIND PALETTE ===
CB_COLORS = ['#0072B2', '#E69F00', '#009E73', '#CC79A7', '#56B4E9', '#D55E00']

# ===========================================================================
# HELPER FUNCTIONS
# ===========================================================================

def bootstrap_auroc(y_true, y_score, n=1000, seed=42):
    """Bootstrap AUROC confidence interval."""
    rng = np.random.default_rng(seed)
    y_true = np.array(y_true)
    y_score = np.array(y_score)
    aucs = []
    for _ in range(n):
        idx = rng.integers(0, len(y_true), len(y_true))
        yt = y_true[idx]
        ys = y_score[idx]
        if len(np.unique(yt)) < 2:
            continue
        aucs.append(roc_auc_score(yt, ys))
    aucs = np.array(aucs)
    return float(np.percentile(aucs, 2.5)), float(np.percentile(aucs, 97.5))


def delong_test(y_true, y_score1, y_score2):
    """DeLong test using Mann-Whitney formulation."""
    y_true = np.array(y_true)
    y_score1 = np.array(y_score1)
    y_score2 = np.array(y_score2)
    n1 = int(np.sum(y_true))
    n0 = int(len(y_true) - n1)

    def auc_var(yt, ys):
        pos = ys[yt == 1]
        neg = ys[yt == 0]
        auc = roc_auc_score(yt, ys)
        v10 = np.var([np.mean(p > neg) for p in pos]) / n1 if n1 > 1 else 0
        v01 = np.var([np.mean(q < pos) for q in neg]) / n0 if n0 > 1 else 0
        return auc, v10 + v01

    a1, var1 = auc_var(y_true, y_score1)
    a2, var2 = auc_var(y_true, y_score2)

    pos_idx = np.where(y_true == 1)[0]
    neg_idx = np.where(y_true == 0)[0]

    r10_1 = np.array([np.mean(y_score1[pos_idx[i]] > y_score1[neg_idx]) for i in range(n1)])
    r10_2 = np.array([np.mean(y_score2[pos_idx[i]] > y_score2[neg_idx]) for i in range(n1)])
    r01_1 = np.array([np.mean(y_score1[neg_idx[j]] < y_score1[pos_idx]) for j in range(n0)])
    r01_2 = np.array([np.mean(y_score2[neg_idx[j]] < y_score2[pos_idx]) for j in range(n0)])

    cov = np.cov(r10_1, r10_2)[0, 1] / n1 + np.cov(r01_1, r01_2)[0, 1] / n0
    se = np.sqrt(var1 + var2 - 2 * cov) if (var1 + var2 - 2 * cov) > 0 else 1e-10
    z = (a1 - a2) / se if se > 0 else 0.0
    p = float(2 * (1 - norm.cdf(abs(z))))
    return float(a1), float(a2), float(a1 - a2), float(z), p


def impute_median(df, cols, medians=None):
    """Impute NaN with column median. Returns imputed df and medians dict."""
    df = df.copy()
    if medians is None:
        medians = {}
        for c in cols:
            if c in df.columns:
                medians[c] = float(df[c].median())
    for c in cols:
        if c in df.columns and c in medians:
            df[c] = df[c].fillna(medians[c])
    return df, medians


def fit_evaluate_lr(X_train, y_train, X_test, y_test, C=1.0):
    """Fit LogisticRegression and return test probabilities."""
    model = LogisticRegression(max_iter=2000, C=C, random_state=42)
    model.fit(X_train, y_train)
    probs = model.predict_proba(X_test)[:, 1]
    return probs, model


def vif(X):
    """Compute VIF for each column of X (numpy array)."""
    vifs = []
    for i in range(X.shape[1]):
        y_col = X[:, i]
        x_rest = np.delete(X, i, axis=1)
        if x_rest.shape[1] == 0:
            vifs.append(1.0)
            continue
        r2 = LinearRegression().fit(x_rest, y_col).score(x_rest, y_col)
        vifs.append(1.0 / (1.0 - r2) if r2 < 1.0 else np.inf)
    return vifs


# ===========================================================================
# LOAD BASE DATA
# ===========================================================================

log.info("Loading base data...")

# Load features
feat_df = pd.read_parquet(FEAT_PATH)
log.info(f"Features shape: {feat_df.shape}, columns: {feat_df.columns.tolist()}")

# Load state summaries
ss_df = pd.read_csv(STATE_PATH)
log.info(f"State summaries shape: {ss_df.shape}, columns: {ss_df.columns.tolist()}")

# Load clinical info
clin_df = pd.read_csv(CLIN_PATH)
log.info(f"Clinical info shape: {clin_df.shape}")

# Load train/test split
with open(SPLIT_PATH) as f:
    split = json.load(f)
train_ids = set(split.get('train_ids', split.get('train', [])))
test_ids  = set(split.get('test_ids', split.get('test', [])))
log.info(f"Train n={len(train_ids)}, Test n={len(test_ids)}")

# Load HMM model and scaler
hmm_model = joblib.load(HMM_PATH)
scaler    = joblib.load(SCALER_PATH)
log.info("Loaded HMM K3 and scaler.")

# ===========================================================================
# DETERMINE FRAIL STATE ID FROM HMM
# ===========================================================================
# Feature order used during training: [MAP, HR, PP, MAP_cv_5min]
# frail_id = state with highest MAP_cv_5min mean (index 3)
means = hmm_model.means_
log.info(f"HMM means shape: {means.shape}")
log.info(f"HMM means:\n{means}")

# Try to identify frail state
if means.shape[1] >= 4:
    frail_id = int(np.argmax(means[:, 3]))  # highest MAP_cv_5min
else:
    frail_id = int(np.argmax(means[:, 0] if means.shape[1] == 1 else means[:, -1]))
log.info(f"Frail state ID: {frail_id}")

# ===========================================================================
# PREPARE PER-CASE SUMMARIES FROM FEATURES
# ===========================================================================

log.info("Computing per-case intraoperative summaries from features_1min...")

# Validate required columns
required_feat_cols = ['caseid', 'time_min', 'MAP', 'HR']
for c in required_feat_cols:
    if c not in feat_df.columns:
        log.warning(f"Missing column in features: {c}")

# Check PP and MAP_cv_5min
has_pp    = 'PP' in feat_df.columns
has_mapcv = 'MAP_cv_5min' in feat_df.columns
log.info(f"Has PP: {has_pp}, Has MAP_cv_5min: {has_mapcv}")

if not has_pp and 'SBP' in feat_df.columns and 'DBP' in feat_df.columns:
    feat_df['PP'] = feat_df['SBP'] - feat_df['DBP']
    has_pp = True

if not has_mapcv:
    log.warning("MAP_cv_5min not found — will compute rolling CV as proxy")
    feat_df = feat_df.sort_values(['caseid', 'time_min'])
    feat_df['MAP_cv_5min'] = (
        feat_df.groupby('caseid')['MAP']
        .transform(lambda x: x.rolling(5, min_periods=3).std() / x.rolling(5, min_periods=3).mean())
    )
    feat_df['MAP_cv_5min'] = feat_df['MAP_cv_5min'].clip(0, 5)
    has_mapcv = True

# Per-case summary
def compute_case_summary(grp):
    map_vals = grp['MAP'].dropna()
    hr_vals  = grp['HR'].dropna() if 'HR' in grp.columns else pd.Series(dtype=float)
    n = len(map_vals)
    if n == 0:
        return None
    mean_map = float(map_vals.mean())
    map_sd   = float(map_vals.std()) if n > 1 else 0.0
    map_cv   = map_sd / mean_map if mean_map > 0 else np.nan
    mins_lt65  = int((map_vals < 65).sum())
    pct_lt65   = mins_lt65 / n * 100
    mins_lt70  = int((map_vals < 70).sum())
    mean_hr    = float(hr_vals.mean()) if len(hr_vals) > 0 else np.nan
    hr_cv      = float(hr_vals.std() / hr_vals.mean()) if len(hr_vals) > 1 and hr_vals.mean() > 0 else np.nan
    min_map    = float(map_vals.min())
    return {
        'n_timepoints': n,
        'mean_map': mean_map,
        'map_sd': map_sd,
        'map_cv_overall': map_cv,
        'mins_map_lt65': mins_lt65,
        'pct_map_lt65': pct_lt65,
        'mins_map_lt70': mins_lt70,
        'mean_hr': mean_hr,
        'hr_cv': hr_cv,
        'min_map': min_map,
    }

case_summaries = []
for cid, grp in feat_df.groupby('caseid'):
    row = compute_case_summary(grp)
    if row is not None:
        row['caseid'] = cid
        case_summaries.append(row)

intraop_df = pd.DataFrame(case_summaries)
log.info(f"Computed intraop summaries for {len(intraop_df)} cases")

# ===========================================================================
# PREPARE HMM FEATURES FROM STATE SUMMARIES
# ===========================================================================

log.info("Preparing HMM features from state summaries...")

# pct_volatile = pct_frail
ss_df['pct_volatile'] = ss_df['pct_frail']

# transition_rate_hr = n_transitions / (n_timepoints / 60)
if 'n_transitions' in ss_df.columns and 'n_timepoints' in ss_df.columns:
    ss_df['transition_rate_hr'] = ss_df['n_transitions'] / (ss_df['n_timepoints'] / 60.0)
elif 'transition_rate' in ss_df.columns:
    ss_df['transition_rate_hr'] = ss_df['transition_rate'] * 60
else:
    ss_df['transition_rate_hr'] = np.nan

# max_streak_pct = max_frail_streak / n_timepoints
if 'max_frail_streak' in ss_df.columns and 'n_timepoints' in ss_df.columns:
    ss_df['max_streak_pct'] = ss_df['max_frail_streak'] / ss_df['n_timepoints']
else:
    ss_df['max_streak_pct'] = 0.0

log.info(f"HMM feature cols: pct_volatile, transition_rate_hr, max_streak_pct")
log.info(f"State summaries sample:\n{ss_df[['caseid','pct_volatile','transition_rate_hr','max_streak_pct']].head()}")

# ===========================================================================
# PREPARE CLINICAL FEATURES
# ===========================================================================

log.info("Preparing clinical features...")

# Vasopressor
clin_df['vasopressor'] = 0
if 'intraop_eph' in clin_df.columns:
    clin_df['vasopressor'] = clin_df['vasopressor'] | (clin_df['intraop_eph'].fillna(0) > 0).astype(int)
if 'intraop_phe' in clin_df.columns:
    clin_df['vasopressor'] = clin_df['vasopressor'] | (clin_df['intraop_phe'].fillna(0) > 0).astype(int)
log.info(f"Vasopressor prevalence: {clin_df['vasopressor'].mean()*100:.1f}%")

# Clinical variables
clin_df['sex_male']  = (clin_df['sex'] == 'M').astype(float)
clin_df['asa_3plus'] = (clin_df['asa'] >= 3).astype(float)
clin_df['icu']       = (clin_df['icu_days'] > 0).astype(float)
clin_df['emop']      = clin_df['emop'].fillna(0).astype(float)

log.info(f"ICU prevalence: {clin_df['icu'].mean()*100:.1f}%")

# ===========================================================================
# MERGE ALL DATA
# ===========================================================================

log.info("Merging all data sources...")

# Start from state summaries as backbone (has pct_volatile etc.)
merged = ss_df[['caseid', 'pct_volatile', 'transition_rate_hr', 'max_streak_pct', 'n_timepoints']].copy()

# Merge intraop summaries
merged = merged.merge(
    intraop_df[['caseid','mean_map','map_sd','map_cv_overall','mins_map_lt65',
                'pct_map_lt65','mins_map_lt70','mean_hr','hr_cv','min_map','n_timepoints']],
    on='caseid', how='left', suffixes=('','_intraop')
)

# Merge clinical
clin_cols = ['caseid','age','sex_male','bmi','asa_3plus','emop','icu','vasopressor',
             'intraop_eph','intraop_phe']
clin_cols = [c for c in clin_cols if c in clin_df.columns]
merged = merged.merge(clin_df[clin_cols], on='caseid', how='left')

log.info(f"Merged dataset: {len(merged)} cases, {merged.columns.tolist()}")
log.info(f"Missing pct_volatile: {merged['pct_volatile'].isna().sum()}")
log.info(f"Missing icu: {merged['icu'].isna().sum()}")

# Split train/test
train_mask = merged['caseid'].isin(train_ids)
test_mask  = merged['caseid'].isin(test_ids)
train_df   = merged[train_mask].copy()
test_df    = merged[test_mask].copy()
log.info(f"Train n={len(train_df)}, Test n={len(test_df)}")

# Outcome
y_train = train_df['icu'].values
y_test  = test_df['icu'].values
log.info(f"Train ICU rate: {y_train.mean()*100:.1f}%, Test ICU rate: {y_test.mean()*100:.1f}%")

# ===========================================================================
# ANALYSIS 1: SIMPLE INTRAOPERATIVE BENCHMARK MODEL
# ===========================================================================

log.info("=" * 60)
log.info("ANALYSIS 1: Simple intraoperative benchmark model")
log.info("=" * 60)

PREOP_FEATS   = ['age', 'sex_male', 'bmi', 'asa_3plus', 'emop']
INTRAOP_FEATS = ['mean_map', 'map_sd', 'mins_map_lt65', 'mean_hr', 'vasopressor']
HMM_FEATS     = ['pct_volatile', 'transition_rate_hr', 'max_streak_pct']

def build_model(train_df, test_df, feature_cols, y_train, y_test, cont_cols=None, C=1.0):
    """Build, train and evaluate logistic regression model."""
    # Filter to available cols
    feature_cols = [c for c in feature_cols if c in train_df.columns]
    if len(feature_cols) == 0:
        return None, None, None

    X_tr = train_df[feature_cols].copy()
    X_te = test_df[feature_cols].copy()

    # Identify continuous cols (to standardize)
    if cont_cols is None:
        cont_cols = feature_cols
    cont_cols = [c for c in cont_cols if c in feature_cols]

    # Impute medians
    X_tr, meds = impute_median(X_tr, feature_cols)
    X_te, _    = impute_median(X_te, feature_cols, meds)

    # Standardize continuous
    if len(cont_cols) > 0:
        sc = StandardScaler()
        X_tr[cont_cols] = sc.fit_transform(X_tr[cont_cols])
        X_te[cont_cols] = sc.transform(X_te[cont_cols])

    X_tr_arr = X_tr.values
    X_te_arr = X_te.values

    probs, model = fit_evaluate_lr(X_tr_arr, y_train, X_te_arr, y_test, C=C)
    return probs, model, feature_cols

# Model A: Pre-op only
log.info("Fitting Model A: pre-op only...")
PREOP_CONT = ['age', 'bmi']
feats_A = PREOP_FEATS
probs_A, model_A, cols_A = build_model(train_df, test_df, feats_A, y_train, y_test,
                                        cont_cols=PREOP_CONT)
auroc_A = float(roc_auc_score(y_test, probs_A))
ci_A = bootstrap_auroc(y_test, probs_A)
log.info(f"Model A AUROC: {auroc_A:.3f} (95% CI: {ci_A[0]:.3f}-{ci_A[1]:.3f})")

# Model B: Pre-op + simple intraop
log.info("Fitting Model B: pre-op + simple intraop...")
INTRAOP_CONT = ['mean_map', 'map_sd', 'mins_map_lt65', 'mean_hr']
feats_B = PREOP_FEATS + INTRAOP_FEATS
cont_B  = PREOP_CONT + INTRAOP_CONT
probs_B, model_B, cols_B = build_model(train_df, test_df, feats_B, y_train, y_test,
                                        cont_cols=cont_B)
auroc_B = float(roc_auc_score(y_test, probs_B))
ci_B = bootstrap_auroc(y_test, probs_B)
log.info(f"Model B AUROC: {auroc_B:.3f} (95% CI: {ci_B[0]:.3f}-{ci_B[1]:.3f})")

# Model C: Pre-op + HMM features
log.info("Fitting Model C: pre-op + HMM features...")
HMM_CONT = ['pct_volatile', 'transition_rate_hr', 'max_streak_pct']
feats_C = PREOP_FEATS + HMM_FEATS
cont_C  = PREOP_CONT + HMM_CONT
probs_C, model_C, cols_C = build_model(train_df, test_df, feats_C, y_train, y_test,
                                        cont_cols=cont_C)
auroc_C = float(roc_auc_score(y_test, probs_C))
ci_C = bootstrap_auroc(y_test, probs_C)
log.info(f"Model C AUROC: {auroc_C:.3f} (95% CI: {ci_C[0]:.3f}-{ci_C[1]:.3f})")

# Model D: Full combined
log.info("Fitting Model D: full combined...")
feats_D = PREOP_FEATS + INTRAOP_FEATS + HMM_FEATS
cont_D  = PREOP_CONT + INTRAOP_CONT + HMM_CONT
probs_D, model_D, cols_D = build_model(train_df, test_df, feats_D, y_train, y_test,
                                        cont_cols=cont_D)
auroc_D = float(roc_auc_score(y_test, probs_D))
ci_D = bootstrap_auroc(y_test, probs_D)
log.info(f"Model D AUROC: {auroc_D:.3f} (95% CI: {ci_D[0]:.3f}-{ci_D[1]:.3f})")

# DeLong comparisons
log.info("Running DeLong tests...")
_, _, delta_BA, z_BA, p_BA = delong_test(y_test, probs_B, probs_A)
log.info(f"DeLong B vs A: delta={delta_BA:.3f}, z={z_BA:.2f}, p={p_BA:.4f}")

_, _, delta_CA, z_CA, p_CA = delong_test(y_test, probs_C, probs_A)
log.info(f"DeLong C vs A: delta={delta_CA:.3f}, z={z_CA:.2f}, p={p_CA:.4f}")

_, _, delta_DB, z_DB, p_DB = delong_test(y_test, probs_D, probs_B)
log.info(f"DeLong D vs B: delta={delta_DB:.3f}, z={z_DB:.2f}, p={p_DB:.4f}")

_, _, delta_DC, z_DC, p_DC = delong_test(y_test, probs_D, probs_C)
log.info(f"DeLong D vs C: delta={delta_DC:.3f}, z={z_DC:.2f}, p={p_DC:.4f}")

analysis1_results = {
    "model_A_preop":        {"auroc": round(auroc_A, 4), "ci_lo": round(ci_A[0], 4), "ci_hi": round(ci_A[1], 4)},
    "model_B_simple_intraop": {"auroc": round(auroc_B, 4), "ci_lo": round(ci_B[0], 4), "ci_hi": round(ci_B[1], 4)},
    "model_C_hmm":          {"auroc": round(auroc_C, 4), "ci_lo": round(ci_C[0], 4), "ci_hi": round(ci_C[1], 4)},
    "model_D_full":         {"auroc": round(auroc_D, 4), "ci_lo": round(ci_D[0], 4), "ci_hi": round(ci_D[1], 4)},
    "delong_B_vs_A": {"delta": round(delta_BA, 4), "z": round(z_BA, 3), "p": round(p_BA, 4)},
    "delong_C_vs_A": {"delta": round(delta_CA, 4), "z": round(z_CA, 3), "p": round(p_CA, 4)},
    "delong_D_vs_B": {"delta": round(delta_DB, 4), "z": round(z_DB, 3), "p": round(p_DB, 4)},
    "delong_D_vs_C": {"delta": round(delta_DC, 4), "z": round(z_DC, 3), "p": round(p_DC, 4)},
}

# === FIGURE: ROC curves ===
log.info("Generating ROC figure...")
fig, ax = plt.subplots(figsize=(8, 6))

for probs, auroc, ci, label, color in [
    (probs_A, auroc_A, ci_A, 'A: Pre-op only',           CB_COLORS[0]),
    (probs_B, auroc_B, ci_B, 'B: Pre-op + Simple Intraop', CB_COLORS[1]),
    (probs_C, auroc_C, ci_C, 'C: Pre-op + HMM',           CB_COLORS[2]),
    (probs_D, auroc_D, ci_D, 'D: Full Combined',           CB_COLORS[3]),
]:
    fpr, tpr, _ = roc_curve(y_test, probs)
    ax.plot(fpr, tpr, color=color, linewidth=2,
            label=f'Model {label} (AUROC={auroc:.3f}, 95%CI {ci[0]:.3f}-{ci[1]:.3f})')

ax.plot([0, 1], [0, 1], 'k--', linewidth=1, alpha=0.5)
ax.set_xlabel('1 - Specificity (FPR)', fontsize=13)
ax.set_ylabel('Sensitivity (TPR)', fontsize=13)
ax.set_title('ROC Curves: Benchmark Model Comparison', fontsize=14, fontweight='bold')
ax.legend(loc='lower right', fontsize=9)
ax.set_xlim([0, 1]); ax.set_ylim([0, 1])
ax.grid(alpha=0.3)
fig.tight_layout()
roc_path = safe_path(FIG_DIR / "fig_benchmark_roc.png")
fig.savefig(roc_path, dpi=300, bbox_inches='tight')
plt.close(fig)
log.info(f"Saved ROC figure: {roc_path}")

gc.collect()

# ===========================================================================
# ANALYSIS 2: VIF AND FEATURE CORRELATION MATRIX
# ===========================================================================

log.info("=" * 60)
log.info("ANALYSIS 2: VIF and feature correlation matrix")
log.info("=" * 60)

hmm_feat_names = ['pct_volatile', 'transition_rate_hr', 'max_streak_pct']
hmm_feat_names = [c for c in hmm_feat_names if c in merged.columns]

# Build full dataset (train+test) for VIF
all_df_for_vif = merged.copy()
all_df_for_vif, _ = impute_median(all_df_for_vif, hmm_feat_names)

X_vif = all_df_for_vif[hmm_feat_names].values.astype(float)

# Remove rows with NaN
valid_mask = ~np.any(np.isnan(X_vif), axis=1)
X_vif_clean = X_vif[valid_mask]
log.info(f"VIF computation: {X_vif_clean.shape[0]} cases (after removing NaN rows)")

if X_vif_clean.shape[0] > 10 and len(hmm_feat_names) >= 2:
    vif_values = vif(X_vif_clean)
else:
    vif_values = [np.nan] * len(hmm_feat_names)

vif_dict = {name: round(float(v), 3) for name, v in zip(hmm_feat_names, vif_values)}
log.info(f"VIF: {vif_dict}")
for name, v in vif_dict.items():
    if v != np.nan and v > 10:
        log.warning(f"SEVERE collinearity: {name} VIF={v:.1f}")
    elif v != np.nan and v > 5:
        log.info(f"Moderate collinearity: {name} VIF={v:.1f}")
    else:
        log.info(f"Low collinearity: {name} VIF={v:.1f}")

# Pearson correlations
corr_dict = {}
for i, n1 in enumerate(hmm_feat_names):
    for j, n2 in enumerate(hmm_feat_names):
        if i < j:
            key = f"{n1}_{n2}"
            v1 = all_df_for_vif[n1].dropna()
            v2 = all_df_for_vif[n2].dropna()
            common = all_df_for_vif[[n1, n2]].dropna()
            if len(common) > 5:
                r, p_r = stats.pearsonr(common[n1], common[n2])
                corr_dict[key] = round(float(r), 4)
                log.info(f"Pearson r({n1}, {n2}) = {r:.3f}, p={p_r:.4f}")
            else:
                corr_dict[key] = np.nan

# Ridge penalized LR for direction check
feats_ridge = [c for c in HMM_FEATS if c in train_df.columns]
X_tr_ridge = train_df[feats_ridge].copy()
X_te_ridge = test_df[feats_ridge].copy()
X_tr_ridge, meds_r = impute_median(X_tr_ridge, feats_ridge)
X_te_ridge, _      = impute_median(X_te_ridge, feats_ridge, meds_r)
sc_ridge = StandardScaler()
X_tr_ridge_sc = sc_ridge.fit_transform(X_tr_ridge)
X_te_ridge_sc = sc_ridge.transform(X_te_ridge)
ridge_lr = LogisticRegression(max_iter=2000, C=0.1, random_state=42)
ridge_lr.fit(X_tr_ridge_sc, y_train)
ridge_coefs = {f: round(float(c), 4) for f, c in zip(feats_ridge, ridge_lr.coef_[0])}
log.info(f"Ridge (C=0.1) coefficients: {ridge_coefs}")

analysis2_results = {
    "vif": vif_dict,
    "pearson_corr": corr_dict,
    "ridge_coefs": ridge_coefs,
}

# === FIGURE: Correlation heatmap ===
log.info("Generating correlation heatmap...")
corr_matrix = all_df_for_vif[hmm_feat_names].corr(method='pearson')
fig, ax = plt.subplots(figsize=(6, 5))
im = ax.imshow(corr_matrix.values, cmap='RdBu_r', vmin=-1, vmax=1)
ax.set_xticks(range(len(hmm_feat_names)))
ax.set_yticks(range(len(hmm_feat_names)))
labels_short = ['pct_volatile', 'trans_rate_hr', 'max_streak_pct']
ax.set_xticklabels(labels_short[:len(hmm_feat_names)], rotation=30, ha='right', fontsize=10)
ax.set_yticklabels(labels_short[:len(hmm_feat_names)], fontsize=10)
for i in range(len(hmm_feat_names)):
    for j in range(len(hmm_feat_names)):
        val = corr_matrix.values[i, j]
        ax.text(j, i, f"{val:.2f}", ha='center', va='center', fontsize=11,
                color='white' if abs(val) > 0.5 else 'black')
plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
ax.set_title('HMM Feature Correlation Matrix (Pearson)', fontsize=12, fontweight='bold')
fig.tight_layout()
corr_path = safe_path(FIG_DIR / "fig_feature_correlation.png")
fig.savefig(corr_path, dpi=300, bbox_inches='tight')
plt.close(fig)
log.info(f"Saved correlation figure: {corr_path}")

gc.collect()

# ===========================================================================
# ANALYSIS 3: MAINTENANCE-ONLY SENSITIVITY
# ===========================================================================

log.info("=" * 60)
log.info("ANALYSIS 3: Maintenance-only sensitivity")
log.info("=" * 60)

FEAT_COLS_HMM = ['MAP', 'HR', 'PP', 'MAP_cv_5min']
CLIP_RANGES   = {'MAP': (20, 300), 'HR': (20, 250), 'PP': (5, 200), 'MAP_cv_5min': (0, 5)}

# Check which HMM feature columns are available
avail_hmm_cols = [c for c in FEAT_COLS_HMM if c in feat_df.columns]
log.info(f"Available HMM feature columns: {avail_hmm_cols}")

# scaler expects specific number of features — check
log.info(f"Scaler n_features_in_: {getattr(scaler, 'n_features_in_', 'unknown')}")

def process_maintenance_case(cid, case_feat, scaler, hmm_model, frail_id, avail_cols):
    """Process single case for maintenance-only analysis."""
    case_feat = case_feat.sort_values('time_min')
    max_time = case_feat['time_min'].max()
    min_time = case_feat['time_min'].min()

    # Maintenance window: exclude first and last 15 min
    maint = case_feat[
        (case_feat['time_min'] >= (min_time + 15)) &
        (case_feat['time_min'] <= (max_time - 15))
    ].copy()

    n_maint = len(maint)
    if n_maint < 30:
        return None

    # Build feature matrix
    X_maint = pd.DataFrame(index=maint.index)
    for col in avail_cols:
        if col in maint.columns:
            vals = maint[col].copy()
            lo, hi = CLIP_RANGES.get(col, (None, None))
            if lo is not None:
                vals = vals.clip(lo, hi)
            X_maint[col] = vals
        else:
            X_maint[col] = np.nan

    # Impute missing columns with 0
    X_maint = X_maint.fillna(X_maint.mean())
    if X_maint.isna().any().any():
        X_maint = X_maint.fillna(0)

    X_arr = X_maint[avail_cols].values.astype(float)
    if np.any(np.isnan(X_arr)):
        X_arr = np.nan_to_num(X_arr, nan=0.0)

    # Scale
    try:
        n_scaler_feats = getattr(scaler, 'n_features_in_', len(avail_cols))
        if n_scaler_feats != len(avail_cols):
            # If scaler expects different number of features, use only matching subset
            return None
        X_scaled = scaler.transform(X_arr)
    except Exception as e:
        return None

    # HMM decode
    try:
        states = hmm_model.predict(X_scaled)
    except Exception as e:
        return None

    pct_volatile_maint = float(np.mean(states == frail_id))
    # Count transitions in maintenance
    n_trans = int(np.sum(np.diff(states) != 0))
    n_hours = n_maint / 60.0
    trans_rate_hr_maint = n_trans / n_hours if n_hours > 0 else 0.0

    return {
        'caseid': cid,
        'n_maint': n_maint,
        'pct_volatile_maint': pct_volatile_maint,
        'transition_rate_hr_maint': trans_rate_hr_maint,
    }

log.info("Processing maintenance-only analysis (case by case)...")
maint_results = []
n_skip = 0

for cid, grp in feat_df.groupby('caseid'):
    result = process_maintenance_case(cid, grp, scaler, hmm_model, frail_id, avail_hmm_cols)
    if result is None:
        n_skip += 1
        continue
    maint_results.append(result)

maint_df = pd.DataFrame(maint_results)
log.info(f"Maintenance analysis: {len(maint_df)} cases processed, {n_skip} skipped")

if len(maint_df) > 0:
    log.info(f"Median maintenance minutes: {maint_df['n_maint'].median():.0f}")

    # Merge with clinical info and outcome
    maint_merged = maint_df.merge(
        clin_df[['caseid', 'age', 'sex_male', 'bmi', 'asa_3plus', 'emop', 'icu']],
        on='caseid', how='left'
    )

    maint_train = maint_merged[maint_merged['caseid'].isin(train_ids)].copy()
    maint_test  = maint_merged[maint_merged['caseid'].isin(test_ids)].copy()

    y_mtr = maint_train['icu'].values
    y_mte = maint_test['icu'].values

    log.info(f"Maintenance train n={len(maint_train)}, test n={len(maint_test)}")

    # Baseline pre-op model on maintenance subset
    feats_preop = PREOP_FEATS
    probs_maint_preop, _, _ = build_model(
        maint_train, maint_test, feats_preop, y_mtr, y_mte,
        cont_cols=PREOP_CONT
    )
    auroc_maint_preop = float(roc_auc_score(y_mte, probs_maint_preop))
    log.info(f"Maintenance subset pre-op AUROC: {auroc_maint_preop:.3f}")

    # Combined model: pre-op + pct_volatile_maint + transition_rate_hr_maint
    maint_combined_feats = PREOP_FEATS + ['pct_volatile_maint', 'transition_rate_hr_maint']
    maint_cont_cols = PREOP_CONT + ['pct_volatile_maint', 'transition_rate_hr_maint']
    probs_maint_comb, _, _ = build_model(
        maint_train, maint_test, maint_combined_feats, y_mtr, y_mte,
        cont_cols=maint_cont_cols
    )
    auroc_maint_comb = float(roc_auc_score(y_mte, probs_maint_comb))
    log.info(f"Maintenance combined AUROC: {auroc_maint_comb:.3f}")

    _, _, delta_maint, z_maint, p_maint = delong_test(y_mte, probs_maint_comb, probs_maint_preop)
    log.info(f"DeLong maint combined vs preop: delta={delta_maint:.3f}, p={p_maint:.4f}")

    # ICU vs non-ICU pct_volatile_maint
    icu_vals    = maint_merged[maint_merged['icu'] == 1]['pct_volatile_maint'].dropna()
    nonicu_vals = maint_merged[maint_merged['icu'] == 0]['pct_volatile_maint'].dropna()
    mwu_stat, mwu_p = mannwhitneyu(icu_vals, nonicu_vals, alternative='two-sided')
    log.info(f"ICU pct_volatile_maint median: {icu_vals.median():.3f}, n={len(icu_vals)}")
    log.info(f"Non-ICU pct_volatile_maint median: {nonicu_vals.median():.3f}, n={len(nonicu_vals)}")
    log.info(f"MWU p={mwu_p:.4f}")

    analysis3_results = {
        "n_cases_analyzed": int(len(maint_df)),
        "n_skipped": int(n_skip),
        "median_maintenance_mins": float(round(maint_df['n_maint'].median(), 1)),
        "auroc_preop": round(auroc_maint_preop, 4),
        "auroc_combined_maint": round(auroc_maint_comb, 4),
        "delong_delta": round(delta_maint, 4),
        "delong_z": round(z_maint, 3),
        "delong_p": round(p_maint, 4),
        "pct_volatile_maint_icu_vs_nonicu": {
            "icu_median": round(float(icu_vals.median()), 4),
            "nonicu_median": round(float(nonicu_vals.median()), 4),
            "mwu_p": round(float(mwu_p), 4),
        }
    }
else:
    log.warning("No cases passed maintenance analysis filter")
    analysis3_results = {
        "n_cases_analyzed": 0,
        "n_skipped": n_skip,
        "median_maintenance_mins": None,
        "auroc_preop": None,
        "auroc_combined_maint": None,
        "delong_p": None,
        "pct_volatile_maint_icu_vs_nonicu": {"icu_median": None, "nonicu_median": None, "mwu_p": None}
    }

gc.collect()

# ===========================================================================
# ANALYSIS 4: SENSITIVITY ANALYSIS SUMMARY TABLE
# ===========================================================================

log.info("=" * 60)
log.info("ANALYSIS 4: Sensitivity analysis (window proxy + complete-case)")
log.info("=" * 60)

# ---- 4A: Window sensitivity proxy ----
log.info("Computing window-size sensitivity proxies...")

def compute_window_cv(feat_df, window_min, caseid_col='caseid', time_col='time_min', val_col='MAP'):
    """Compute MAP_cv using non-overlapping windows of given size."""
    results = []
    feat_df_sorted = feat_df.sort_values([caseid_col, time_col])
    for cid, grp in feat_df_sorted.groupby(caseid_col):
        maps = grp[val_col].values
        n = len(maps)
        cvs = []
        for start in range(0, n, window_min):
            seg = maps[start:start + window_min]
            seg = seg[~np.isnan(seg)]
            if len(seg) >= max(2, window_min // 2):
                m = np.mean(seg)
                s = np.std(seg)
                if m > 0:
                    cvs.append(s / m)
        mean_cv = float(np.mean(cvs)) if cvs else np.nan
        results.append({'caseid': cid, f'map_cv_{window_min}min': mean_cv})
    return pd.DataFrame(results)

log.info("Computing 3-min CV proxy...")
cv3_df = compute_window_cv(feat_df, 3)
log.info("Computing 10-min CV proxy...")
cv10_df = compute_window_cv(feat_df, 10)

# Merge into merged dataset
merged_cv = merged.merge(cv3_df,  on='caseid', how='left')
merged_cv = merged_cv.merge(cv10_df, on='caseid', how='left')

train_cv = merged_cv[merged_cv['caseid'].isin(train_ids)].copy()
test_cv  = merged_cv[merged_cv['caseid'].isin(test_ids)].copy()

y_cv_train = train_cv['icu'].values
y_cv_test  = test_cv['icu'].values

# Threshold for each proxy: mean + 1 SD in training set
def compute_pct_volatile_cv(df, col_cv, threshold):
    """Fraction of cases with cv > threshold."""
    return (df[col_cv] > threshold).astype(float)

# 3-min window
thr3 = float(train_cv['map_cv_3min'].mean() + train_cv['map_cv_3min'].std()) \
       if 'map_cv_3min' in train_cv.columns and not train_cv['map_cv_3min'].isna().all() \
       else np.nan
if not np.isnan(thr3):
    train_cv['pct_volatile_3min'] = (train_cv['map_cv_3min'] > thr3).astype(float)
    test_cv['pct_volatile_3min']  = (test_cv['map_cv_3min'] > thr3).astype(float)
    feats_3min = PREOP_FEATS + ['pct_volatile_3min']
    cont_3min  = PREOP_CONT + ['pct_volatile_3min']
    probs_3min, _, _ = build_model(train_cv, test_cv, feats_3min, y_cv_train, y_cv_test,
                                    cont_cols=PREOP_CONT)
    auroc_3min = float(roc_auc_score(y_cv_test, probs_3min))
    log.info(f"3-min window AUROC: {auroc_3min:.3f} (threshold={thr3:.4f})")
else:
    auroc_3min = None
    log.warning("map_cv_3min not available, skipping 3-min window analysis")

# 10-min window
thr10 = float(train_cv['map_cv_10min'].mean() + train_cv['map_cv_10min'].std()) \
        if 'map_cv_10min' in train_cv.columns and not train_cv['map_cv_10min'].isna().all() \
        else np.nan
if not np.isnan(thr10):
    train_cv['pct_volatile_10min'] = (train_cv['map_cv_10min'] > thr10).astype(float)
    test_cv['pct_volatile_10min']  = (test_cv['map_cv_10min'] > thr10).astype(float)
    feats_10min = PREOP_FEATS + ['pct_volatile_10min']
    cont_10min  = PREOP_CONT + ['pct_volatile_10min']
    probs_10min, _, _ = build_model(train_cv, test_cv, feats_10min, y_cv_train, y_cv_test,
                                     cont_cols=PREOP_CONT)
    auroc_10min = float(roc_auc_score(y_cv_test, probs_10min))
    log.info(f"10-min window AUROC: {auroc_10min:.3f} (threshold={thr10:.4f})")
else:
    auroc_10min = None
    log.warning("map_cv_10min not available, skipping 10-min window analysis")

# ---- 4B: Complete-case proxy ----
log.info("Computing complete-case proxy...")

def has_no_gaps(grp, time_col='time_min'):
    """Check if time_min is consecutive integers (no gaps)."""
    times = grp[time_col].sort_values().values
    if len(times) < 2:
        return True
    diffs = np.diff(times)
    # Allow small floating point variation
    return bool(np.all(np.abs(diffs - 1.0) < 0.5))

case_has_no_gap = {}
for cid, grp in feat_df.groupby('caseid'):
    case_has_no_gap[cid] = has_no_gaps(grp)

n_no_gap = sum(case_has_no_gap.values())
n_gap    = sum(not v for v in case_has_no_gap.values())
log.info(f"Cases with no time gaps: {n_no_gap}, with gaps: {n_gap}")

# Filter to no-gap cases
no_gap_ids = {cid for cid, ok in case_has_no_gap.items() if ok}
complete_train = merged[(merged['caseid'].isin(train_ids)) & (merged['caseid'].isin(no_gap_ids))].copy()
complete_test  = merged[(merged['caseid'].isin(test_ids))  & (merged['caseid'].isin(no_gap_ids))].copy()

y_cc_train = complete_train['icu'].values
y_cc_test  = complete_test['icu'].values
log.info(f"Complete-case train n={len(complete_train)}, test n={len(complete_test)}")

if len(complete_test) > 10 and len(np.unique(y_cc_test)) > 1:
    feats_cc = PREOP_FEATS + ['pct_volatile']
    cont_cc  = PREOP_CONT + ['pct_volatile']
    probs_cc, _, _ = build_model(complete_train, complete_test, feats_cc, y_cc_train, y_cc_test,
                                  cont_cols=cont_cc)
    auroc_cc = float(roc_auc_score(y_cc_test, probs_cc))
    log.info(f"Complete-case AUROC (pre-op + pct_volatile): {auroc_cc:.3f}")
    # Direction check: same direction as in full dataset
    direction_consistent = (auroc_cc > auroc_A)
else:
    auroc_cc = None
    direction_consistent = None
    log.warning("Not enough complete-case test data for AUROC")

analysis4_results = {
    "window_3min_auroc":   round(auroc_3min, 4) if auroc_3min is not None else None,
    "window_10min_auroc":  round(auroc_10min, 4) if auroc_10min is not None else None,
    "complete_case_n":     int(len(complete_test)),
    "complete_case_auroc": round(auroc_cc, 4) if auroc_cc is not None else None,
    "complete_case_direction_consistent": direction_consistent,
    "n_cases_no_gap": int(n_no_gap),
    "n_cases_with_gap": int(n_gap),
}

gc.collect()

# ===========================================================================
# SAVE COMBINED JSON
# ===========================================================================

log.info("=" * 60)
log.info("Saving combined results JSON...")

final_results = {
    "simple_benchmark":   analysis1_results,
    "vif":                analysis2_results,
    "maintenance_only":   analysis3_results,
    "sensitivity_summary": analysis4_results,
    "meta": {
        "generated": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "script": "step13_v4_analyses.py",
        "frail_id": frail_id,
        "hmm_means": means.tolist(),
    }
}

with open(OUT_JSON, 'w') as f:
    json.dump(final_results, f, indent=2, default=lambda x: float(x) if isinstance(x, (np.floating, np.integer)) else x)

log.info(f"Saved results to: {OUT_JSON}")

# ===========================================================================
# PRINT KEY NUMBERS
# ===========================================================================

log.info("\n" + "=" * 60)
log.info("KEY RESULTS SUMMARY")
log.info("=" * 60)

log.info("\n--- Analysis 1: Benchmark Models (Test Set) ---")
log.info(f"  Model A (Pre-op only):        AUROC={auroc_A:.3f} (95%CI {ci_A[0]:.3f}-{ci_A[1]:.3f})")
log.info(f"  Model B (Pre-op+Intraop):     AUROC={auroc_B:.3f} (95%CI {ci_B[0]:.3f}-{ci_B[1]:.3f})")
log.info(f"  Model C (Pre-op+HMM):         AUROC={auroc_C:.3f} (95%CI {ci_C[0]:.3f}-{ci_C[1]:.3f})")
log.info(f"  Model D (Full Combined):      AUROC={auroc_D:.3f} (95%CI {ci_D[0]:.3f}-{ci_D[1]:.3f})")
log.info(f"  DeLong B vs A:  delta={delta_BA:+.3f}, z={z_BA:.2f}, p={p_BA:.4f}")
log.info(f"  DeLong C vs A:  delta={delta_CA:+.3f}, z={z_CA:.2f}, p={p_CA:.4f}")
log.info(f"  DeLong D vs B:  delta={delta_DB:+.3f}, z={z_DB:.2f}, p={p_DB:.4f}")
log.info(f"  DeLong D vs C:  delta={delta_DC:+.3f}, z={z_DC:.2f}, p={p_DC:.4f}")

log.info("\n--- Analysis 2: VIF & Correlations ---")
for feat, v in vif_dict.items():
    log.info(f"  VIF({feat}) = {v}")
for pair, r in corr_dict.items():
    log.info(f"  Pearson r({pair}) = {r}")

log.info("\n--- Analysis 3: Maintenance-Only ---")
log.info(f"  Cases analyzed: {analysis3_results['n_cases_analyzed']}")
log.info(f"  Median maintenance: {analysis3_results['median_maintenance_mins']} min")
log.info(f"  Pre-op AUROC (maint subset): {analysis3_results['auroc_preop']}")
log.info(f"  Combined AUROC (maint): {analysis3_results['auroc_combined_maint']}")
log.info(f"  DeLong p: {analysis3_results['delong_p']}")
log.info(f"  ICU pct_volatile_maint: {analysis3_results['pct_volatile_maint_icu_vs_nonicu']['icu_median']}")
log.info(f"  Non-ICU pct_volatile_maint: {analysis3_results['pct_volatile_maint_icu_vs_nonicu']['nonicu_median']}")
log.info(f"  MWU p: {analysis3_results['pct_volatile_maint_icu_vs_nonicu']['mwu_p']}")

log.info("\n--- Analysis 4: Sensitivity ---")
log.info(f"  Window 3min AUROC:    {analysis4_results['window_3min_auroc']}")
log.info(f"  Window 10min AUROC:   {analysis4_results['window_10min_auroc']}")
log.info(f"  Complete-case n (test): {analysis4_results['complete_case_n']}")
log.info(f"  Complete-case AUROC:  {analysis4_results['complete_case_auroc']}")
log.info(f"  Direction consistent: {analysis4_results['complete_case_direction_consistent']}")

log.info("\nAll analyses complete.")
log.info(f"Log file: {log_file}")
