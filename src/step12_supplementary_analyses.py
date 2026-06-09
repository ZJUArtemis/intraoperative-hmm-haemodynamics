#!/home/lxk/anaconda3/envs/ana/bin/python
# -*- coding: utf-8 -*-
"""
Script: step12_supplementary_analyses.py | Topic: 8 | Purpose: Supplementary analyses
including DCA, calibration slope, bootstrap optimism, Bhattacharyya, vasopressor stratification
"""
import os, sys, json, logging, gc, warnings
from datetime import datetime
from pathlib import Path
import numpy as np
import pandas as pd
import pickle

warnings.filterwarnings('ignore')

# === MATPLOTLIB BACKEND ===
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

# === PATH SAFETY ===
RAW_DATA = Path("/home/lxk/vitaldb/physionet.org")
WORK = Path("/home/lxk/vitaldb/analysis/topic8_frailty_state")

def safe_path(p):
    assert not str(Path(p).resolve()).startswith(str(RAW_DATA.resolve())), \
        f"FATAL: Attempted write to RAW_DATA_PATH! {p}"
    return Path(p)

# === PATHS ===
METRICS_DIR = safe_path(WORK / "outputs" / "metrics")
FIGURES_DIR = safe_path(WORK / "outputs" / "figures")
MODELS_DIR = safe_path(WORK / "models")

FIGURES_DIR.mkdir(parents=True, exist_ok=True)
METRICS_DIR.mkdir(parents=True, exist_ok=True)

# === LOGGING ===
LOG_DIR = safe_path(WORK / "outputs" / "logs")
LOG_DIR.mkdir(parents=True, exist_ok=True)
ts = datetime.now().strftime("%Y%m%d_%H%M%S")
log_file = LOG_DIR / f"{ts}_step12_supplementary.log"
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[logging.FileHandler(log_file), logging.StreamHandler()]
)
log = logging.getLogger(__name__)

log.info("=== Step 12: Supplementary Analyses ===")

# === LOAD DATA ===
log.info("Loading data files...")

state_sum = pd.read_csv(METRICS_DIR / "state_summaries_K3_primary.csv")
log.info(f"State summaries: {state_sum.shape}, columns: {list(state_sum.columns)}")

case_info = pd.read_csv(METRICS_DIR / "eligible_cases_with_info.csv")
log.info(f"Case info: {case_info.shape}, columns: {list(case_info.columns)[:20]}...")

with open(METRICS_DIR / "train_test_split.json") as f:
    split_data = json.load(f)

with open(METRICS_DIR / "option_ab_results.json") as f:
    ab_results = json.load(f)

# Load train/test IDs
train_ids = split_data.get("train_ids", split_data.get("train", []))
test_ids = split_data.get("test_ids", split_data.get("test", []))
log.info(f"Train IDs: {len(train_ids)}, Test IDs: {len(test_ids)}")

# Load HMM model
import joblib
hmm_model = joblib.load(MODELS_DIR / "hmm_K3.pkl")
log.info(f"HMM model loaded: {hmm_model.n_components} states")

# === MERGE DATA ===
df = case_info.merge(state_sum, on="caseid", how="inner")
df["icu"] = (df["icu_days"] > 0).astype(int)
df["asa_3plus"] = (df["asa"] >= 3).astype(int)
df["sex_male"] = (df["sex"] == "M").astype(int)

# Derive HMM features
df["pct_volatile"] = df["pct_frail"]  # frail = volatile state
df["transition_rate_hr"] = df["n_transitions"] / (df["n_timepoints"] / 60.0)
if "max_frail_streak" in df.columns:
    df["max_streak_pct"] = df["max_frail_streak"] / df["n_timepoints"]
else:
    df["max_streak_pct"] = 0.0
    log.warning("max_frail_streak not found; setting max_streak_pct=0")

log.info(f"Merged dataset: {df.shape}, ICU rate: {df['icu'].mean():.3f}")

# Split
df_train = df[df["caseid"].isin(train_ids)].copy()
df_test = df[df["caseid"].isin(test_ids)].copy()
log.info(f"Train: {len(df_train)}, Test: {len(df_test)}")

results = {}

# ===========================================================================
# ANALYSIS 1: Quartile analysis
# ===========================================================================
log.info("--- Analysis 1: Quartile Analysis ---")

def quartile_icu(series, labels=["Q1","Q2","Q3","Q4"]):
    quartile_bins = pd.qcut(series, q=4, labels=labels, duplicates="drop")
    out = []
    for q in labels:
        mask = quartile_bins == q
        if mask.sum() == 0:
            continue
        group = df.loc[mask]
        out.append({
            "quartile": q,
            "icu_rate": round(float(group["icu"].mean()), 4),
            "count": int(mask.sum()),
            "min_min": round(float(series[mask].min()), 2),
            "max_min": round(float(series[mask].max()), 2),
        })
    return out

q_dur = quartile_icu(df["frail_duration_min"])
q_pct = quartile_icu(df["pct_volatile"])

log.info(f"Quartile volatile duration: {q_dur}")
log.info(f"Quartile pct_volatile: {q_pct}")

results["quartile_volatile_dur"] = q_dur
results["quartile_pct_volatile"] = q_pct

# ===========================================================================
# ANALYSIS 2: Decision Curve Analysis
# ===========================================================================
log.info("--- Analysis 2: Decision Curve Analysis ---")

from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score

PREOP_FEATS = ["age", "sex_male", "bmi", "asa_3plus", "emop"]
HMM_FEATS   = ["pct_volatile", "transition_rate_hr", "max_streak_pct"]
COMBINED_FEATS = PREOP_FEATS + HMM_FEATS

def prep_features(df_, feats):
    X = df_[feats].copy()
    X = X.fillna(X.median())
    return X

X_train_preop = prep_features(df_train, PREOP_FEATS)
X_train_comb  = prep_features(df_train, COMBINED_FEATS)
X_test_preop  = prep_features(df_test,  PREOP_FEATS)
X_test_comb   = prep_features(df_test,  COMBINED_FEATS)

y_train = df_train["icu"].values
y_test  = df_test["icu"].values

# Scalers
sc_preop = StandardScaler().fit(X_train_preop)
sc_comb  = StandardScaler().fit(X_train_comb)

X_train_preop_s = sc_preop.transform(X_train_preop)
X_train_comb_s  = sc_comb.transform(X_train_comb)
X_test_preop_s  = sc_preop.transform(X_test_preop)
X_test_comb_s   = sc_comb.transform(X_test_comb)

# Fit models
lr_preop = LogisticRegression(max_iter=1000, random_state=42)
lr_comb  = LogisticRegression(max_iter=1000, random_state=42)
lr_preop.fit(X_train_preop_s, y_train)
lr_comb.fit(X_train_comb_s, y_train)

prob_preop = lr_preop.predict_proba(X_test_preop_s)[:, 1]
prob_comb  = lr_comb.predict_proba(X_test_comb_s)[:, 1]

auroc_preop = roc_auc_score(y_test, prob_preop)
auroc_comb  = roc_auc_score(y_test, prob_comb)
log.info(f"AUROC preop: {auroc_preop:.4f}, combined: {auroc_comb:.4f}")

# DCA computation
n = len(y_test)
prevalence = y_test.mean()
thresholds = np.arange(0.05, 0.51, 0.01)

def net_benefit(y_true, y_prob, threshold):
    tp = np.sum((y_prob >= threshold) & (y_true == 1))
    fp = np.sum((y_prob >= threshold) & (y_true == 0))
    return (tp - fp * threshold / (1 - threshold)) / len(y_true)

nb_comb     = [net_benefit(y_test, prob_comb, pt) for pt in thresholds]
nb_preop    = [net_benefit(y_test, prob_preop, pt) for pt in thresholds]
nb_treat_all = [prevalence - (1 - prevalence) * pt / (1 - pt) for pt in thresholds]

results["dca"] = {
    "thresholds": [round(float(t), 4) for t in thresholds],
    "combined_nb": [round(float(v), 6) for v in nb_comb],
    "preop_nb": [round(float(v), 6) for v in nb_preop],
    "treat_all_nb": [round(float(v), 6) for v in nb_treat_all],
}

# DCA figure
fig, ax = plt.subplots(figsize=(8, 5))
ax.plot(thresholds, nb_comb, 'b-',  linewidth=2,  label=f"Combined (peak={max(nb_comb):.3f})")
ax.plot(thresholds, nb_preop, 'r--', linewidth=2, label=f"Pre-op (peak={max(nb_preop):.3f})")
ax.plot(thresholds, nb_treat_all, 'gray', linestyle='dotted', linewidth=1.5, label="Treat All")
ax.axhline(0, color='black', linestyle='dotted', linewidth=1.5, label="Treat None")
ax.set_xlabel("Threshold Probability", fontsize=12)
ax.set_ylabel("Net Benefit", fontsize=12)
ax.set_title("Decision Curve Analysis: ICU Admission Prediction", fontsize=13)
ax.legend(fontsize=10)
ax.set_xlim(0.05, 0.50)
ax.grid(True, alpha=0.3)
fig.tight_layout()
dca_fig_path = safe_path(FIGURES_DIR / "fig_dca.png")
fig.savefig(dca_fig_path, dpi=300)
plt.close(fig)
log.info(f"Saved DCA figure: {dca_fig_path}")

# ===========================================================================
# ANALYSIS 3: Calibration slope and intercept
# ===========================================================================
log.info("--- Analysis 3: Calibration Slope & Intercept ---")

from scipy.special import logit
from scipy.stats import pearsonr

def calibration_stats(y_true, y_prob, model_name="model"):
    mean_pred = float(np.mean(y_prob))
    mean_obs  = float(np.mean(y_true))

    # Calibration slope: regress outcome on logit(predicted)
    logodds = logit(np.clip(y_prob, 1e-6, 1-1e-6))
    cal_lr = LogisticRegression(fit_intercept=True, max_iter=1000)
    cal_lr.fit(logodds.reshape(-1, 1), y_true)
    slope     = float(cal_lr.coef_[0][0])
    intercept = float(cal_lr.intercept_[0])
    log.info(f"  {model_name}: slope={slope:.4f}, intercept={intercept:.4f}, mean_pred={mean_pred:.4f}, mean_obs={mean_obs:.4f}")
    return {"intercept": round(intercept, 4), "slope": round(slope, 4),
            "mean_pred": round(mean_pred, 4), "mean_obs": round(mean_obs, 4)}

cal_preop = calibration_stats(y_test, prob_preop, "preop")
cal_comb  = calibration_stats(y_test, prob_comb, "combined")

results["calibration"] = {
    "combined": cal_comb,
    "preop": cal_preop,
}

# Calibration figure - decile-based
def decile_calibration(y_true, y_prob):
    df_cal = pd.DataFrame({"y": y_true, "p": y_prob})
    df_cal["decile"] = pd.qcut(df_cal["p"], q=10, labels=False, duplicates="drop")
    grp = df_cal.groupby("decile").agg(mean_pred=("p","mean"), mean_obs=("y","mean"), n=("y","count"))
    return grp["mean_pred"].values, grp["mean_obs"].values

fig, axes = plt.subplots(1, 2, figsize=(12, 5))
for ax, y_prob, title, slope in [
    (axes[0], prob_comb,  "Combined Model", cal_comb["slope"]),
    (axes[1], prob_preop, "Pre-op Model",   cal_preop["slope"]),
]:
    px, py = decile_calibration(y_test, y_prob)
    ax.scatter(px, py, s=80, zorder=5, color="steelblue")
    # Fitted line
    xfit = np.linspace(0, 1, 100)
    yfit = 1 / (1 + np.exp(-(logit(np.clip(xfit, 1e-6, 1-1e-6)) * slope)))
    ax.plot(xfit, yfit, 'r-', linewidth=1.5, label=f"Slope={slope:.2f}")
    ax.plot([0, 1], [0, 1], 'k--', linewidth=1, alpha=0.5, label="Perfect calibration")
    ax.set_xlabel("Mean Predicted Probability", fontsize=11)
    ax.set_ylabel("Observed Proportion", fontsize=11)
    ax.set_title(title, fontsize=12)
    ax.legend(fontsize=9)
    ax.set_xlim(0, 1); ax.set_ylim(0, 1)
    ax.grid(True, alpha=0.3)

fig.suptitle("Calibration Plots (by decile)", fontsize=13, y=1.02)
fig.tight_layout()
cal_fig_path = safe_path(FIGURES_DIR / "fig_calibration_slope.png")
fig.savefig(cal_fig_path, dpi=300, bbox_inches="tight")
plt.close(fig)
log.info(f"Saved calibration figure: {cal_fig_path}")

# ===========================================================================
# ANALYSIS 4: Bootstrap optimism-corrected AUROC
# ===========================================================================
log.info("--- Analysis 4: Bootstrap Optimism-Corrected AUROC ---")

np.random.seed(42)
N_BOOT = 200

X_all_comb = np.vstack([X_train_comb_s, X_test_comb_s])
y_all = np.concatenate([y_train, y_test])

# Test set AUROC (already computed)
test_auroc_comb = auroc_comb

optimisms = []
for i in range(N_BOOT):
    idx = np.random.choice(len(X_train_comb_s), size=len(X_train_comb_s), replace=True)
    X_b = X_train_comb_s[idx]
    y_b = y_train[idx]
    if len(np.unique(y_b)) < 2:
        continue
    lr_b = LogisticRegression(max_iter=500, random_state=i)
    try:
        lr_b.fit(X_b, y_b)
    except Exception:
        continue
    # Apparent: on bootstrap sample
    try:
        apparent = roc_auc_score(y_b, lr_b.predict_proba(X_b)[:, 1])
    except Exception:
        continue
    # Test: on original training set
    try:
        test_on_orig = roc_auc_score(y_train, lr_b.predict_proba(X_train_comb_s)[:, 1])
    except Exception:
        continue
    optimisms.append(apparent - test_on_orig)

mean_optimism = float(np.mean(optimisms))
corrected_auroc = float(test_auroc_comb - mean_optimism)
log.info(f"Mean optimism: {mean_optimism:.4f}, Corrected AUROC: {corrected_auroc:.4f}")

results["bootstrap_optimism"] = {
    "optimism": round(mean_optimism, 4),
    "corrected_auroc": round(corrected_auroc, 4),
    "n_bootstrap": N_BOOT,
    "test_auroc": round(test_auroc_comb, 4),
}

# ===========================================================================
# ANALYSIS 5: Bhattacharyya coefficient (state reproducibility)
# ===========================================================================
log.info("--- Analysis 5: Bhattacharyya Coefficient ---")

def bhattacharyya_gaussian(mu1, S1, mu2, S2):
    """Bhattacharyya coefficient for two multivariate Gaussians."""
    S_avg = (S1 + S2) / 2.0
    diff = mu1 - mu2
    try:
        S_avg_inv = np.linalg.inv(S_avg)
        det_S1  = max(np.linalg.det(S1), 1e-300)
        det_S2  = max(np.linalg.det(S2), 1e-300)
        det_avg = max(np.linalg.det(S_avg), 1e-300)

        exponent = -0.125 * float(diff @ S_avg_inv @ diff)
        det_term = (det_avg / np.sqrt(det_S1 * det_S2)) ** 0.5
        bc = np.exp(exponent) * det_term
        return float(np.clip(bc, 0, 1))
    except np.linalg.LinAlgError:
        return float("nan")

means  = hmm_model.means_       # shape (K, n_features)
covars = hmm_model.covars_      # shape (K, n_features, n_features) for full

# Map state indices by mean MAP (first feature assumed to be MAP or first feature)
# Let's label states by their mean value to identify stable/volatile/hypotensive
# Use n_features and emission means to label
log.info(f"HMM means shape: {means.shape}, covars shape: {covars.shape}")
log.info(f"State means:\n{means}")

# Label states by overall mean magnitude (descending = stable > volatile > hypotensive)
state_order = np.argsort(means[:, 0])[::-1]  # sort by first feature descending
log.info(f"State ordering by first feature: {state_order}")

stable_idx     = int(state_order[0])
volatile_idx   = int(state_order[1])
hypo_idx       = int(state_order[2])

log.info(f"Stable={stable_idx}, Volatile={volatile_idx}, Hypotensive={hypo_idx}")

def get_cov(idx):
    if covars.ndim == 3:
        return covars[idx]
    elif covars.ndim == 2:  # diagonal
        return np.diag(covars[idx])
    else:
        return np.diag(covars[idx])

bc_stable_hypo     = bhattacharyya_gaussian(means[stable_idx], get_cov(stable_idx),
                                             means[hypo_idx],  get_cov(hypo_idx))
bc_stable_volatile = bhattacharyya_gaussian(means[stable_idx], get_cov(stable_idx),
                                             means[volatile_idx], get_cov(volatile_idx))
bc_hypo_volatile   = bhattacharyya_gaussian(means[hypo_idx],  get_cov(hypo_idx),
                                             means[volatile_idx], get_cov(volatile_idx))

log.info(f"BC Stable-Hypo: {bc_stable_hypo:.4f}")
log.info(f"BC Stable-Volatile: {bc_stable_volatile:.4f}")
log.info(f"BC Hypo-Volatile: {bc_hypo_volatile:.4f}")

results["bhattacharyya"] = {
    "stable_hypo": round(bc_stable_hypo, 4) if not np.isnan(bc_stable_hypo) else None,
    "stable_volatile": round(bc_stable_volatile, 4) if not np.isnan(bc_stable_volatile) else None,
    "hypo_volatile": round(bc_hypo_volatile, 4) if not np.isnan(bc_hypo_volatile) else None,
}

# Reproducibility figure (emission distributions visualization)
fig, axes = plt.subplots(1, means.shape[1], figsize=(4 * means.shape[1], 4))
if means.shape[1] == 1:
    axes = [axes]
feature_names = ["MAP", "HR", "Pulse Pressure", "SI"][:means.shape[1]]
colors = ["steelblue", "darkorange", "green"]
state_labels = ["Stable", "Volatile", "Hypotensive"]
state_idx_list = [stable_idx, volatile_idx, hypo_idx]

for fi, ax in enumerate(axes):
    for si, (s_idx, s_label, color) in enumerate(zip(state_idx_list, state_labels, colors)):
        mu  = means[s_idx, fi]
        cov = get_cov(s_idx)
        sigma = np.sqrt(cov[fi, fi]) if cov.ndim == 2 else np.sqrt(cov[fi])
        x = np.linspace(mu - 3*sigma, mu + 3*sigma, 300)
        y = (1 / (sigma * np.sqrt(2 * np.pi))) * np.exp(-0.5 * ((x - mu) / sigma) ** 2)
        ax.plot(x, y, color=color, linewidth=2, label=s_label)
        ax.axvline(mu, color=color, linestyle='--', linewidth=1, alpha=0.5)
    feat_name = feature_names[fi] if fi < len(feature_names) else f"Feature {fi}"
    ax.set_title(feat_name, fontsize=11)
    ax.set_xlabel("Value", fontsize=9)
    ax.set_ylabel("Density", fontsize=9)
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)

# Annotate BC values
fig.suptitle(
    f"HMM State Emission Distributions\n"
    f"Bhattacharyya: S-H={bc_stable_hypo:.3f}, S-V={bc_stable_volatile:.3f}, H-V={bc_hypo_volatile:.3f}",
    fontsize=11
)
fig.tight_layout()
repr_fig_path = safe_path(FIGURES_DIR / "fig_reproducibility.png")
fig.savefig(repr_fig_path, dpi=300)
plt.close(fig)
log.info(f"Saved reproducibility figure: {repr_fig_path}")

# ===========================================================================
# ANALYSIS 6: Vasopressor stratified analysis
# ===========================================================================
log.info("--- Analysis 6: Vasopressor Stratified Analysis ---")

from scipy.stats import mannwhitneyu

# Check available vasopressor columns
vaso_cols = [c for c in df_test.columns if any(x in c.lower() for x in
             ["eph", "phe", "epi", "vaso", "norepinephrine", "phenyl", "ephedrine"])]
log.info(f"Vasopressor columns found: {vaso_cols}")

if vaso_cols:
    # Use intraop_eph and/or intraop_phe if available
    use_cols = [c for c in vaso_cols if c in df_test.columns]
    df_test_v = df_test.copy()
    df_test_v["vasopressor_use"] = df_test_v[use_cols].fillna(0).sum(axis=1) > 0
    vaso_users    = df_test_v[df_test_v["vasopressor_use"]]
    vaso_nonusers = df_test_v[~df_test_v["vasopressor_use"]]
    log.info(f"Vasopressor users: {len(vaso_users)}, non-users: {len(vaso_nonusers)}")

    def safe_auroc(y_true, y_prob):
        if len(np.unique(y_true)) < 2 or len(y_true) < 5:
            return float("nan")
        return float(roc_auc_score(y_true, y_prob))

    # Get predictions for test set individuals
    prob_comb_test = prob_comb  # already computed for df_test

    # Build index mapping
    test_idx = df_test.index.tolist()
    vaso_mask = df_test_v["vasopressor_use"].values

    prob_users    = prob_comb_test[vaso_mask]
    prob_nonusers = prob_comb_test[~vaso_mask]
    y_users       = y_test[vaso_mask]
    y_nonusers    = y_test[~vaso_mask]

    auroc_users    = safe_auroc(y_users,    prob_users)
    auroc_nonusers = safe_auroc(y_nonusers, prob_nonusers)

    # Mann-Whitney for volatile duration: ICU vs non-ICU, by vaso use
    def mw_volatile(subdf, label):
        icu_dur    = subdf[subdf["icu"] == 1]["frail_duration_min"].dropna()
        nonicu_dur = subdf[subdf["icu"] == 0]["frail_duration_min"].dropna()
        if len(icu_dur) < 3 or len(nonicu_dur) < 3:
            return {"stat": None, "p": None}
        stat, p = mannwhitneyu(icu_dur, nonicu_dur, alternative='two-sided')
        log.info(f"  MW ({label}): U={stat:.1f}, p={p:.4f}")
        return {"stat": float(stat), "p": float(p)}

    mw_users    = mw_volatile(df_test_v[df_test_v["vasopressor_use"]], "vaso users")
    mw_nonusers = mw_volatile(df_test_v[~df_test_v["vasopressor_use"]], "vaso non-users")

    log.info(f"AUROC vaso users: {auroc_users:.4f}, non-users: {auroc_nonusers:.4f}")
    results["vasopressor_stratified"] = {
        "users_auroc": round(auroc_users, 4) if not np.isnan(auroc_users) else None,
        "nonusers_auroc": round(auroc_nonusers, 4) if not np.isnan(auroc_nonusers) else None,
        "n_users": int(len(vaso_users)),
        "n_nonusers": int(len(vaso_nonusers)),
        "vaso_columns_used": use_cols,
        "mw_users_icu_vs_nonicu": mw_users,
        "mw_nonusers_icu_vs_nonicu": mw_nonusers,
    }
else:
    log.warning("No vasopressor columns found in the dataset. Skipping vasopressor stratification.")
    results["vasopressor_stratified"] = {
        "note": "No vasopressor columns found in eligible_cases_with_info.csv",
        "users_auroc": None,
        "nonusers_auroc": None,
    }

# ===========================================================================
# SAVE RESULTS
# ===========================================================================
out_path = safe_path(METRICS_DIR / "step12_supplementary.json")

# Convert any numpy types
def convert(obj):
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        return float(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, dict):
        return {k: convert(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [convert(x) for x in obj]
    return obj

results_clean = convert(results)
with open(out_path, "w") as f:
    json.dump(results_clean, f, indent=2)

log.info(f"Results saved to: {out_path}")

# ===========================================================================
# SUMMARY REPORT
# ===========================================================================
log.info("\n========== SUMMARY ==========")
log.info("1. Quartile Analysis (volatile duration):")
for q in results["quartile_volatile_dur"]:
    log.info(f"   {q['quartile']}: ICU rate={q['icu_rate']:.3f}, n={q['count']}, range={q['min_min']:.1f}-{q['max_min']:.1f} min")
log.info("2. Quartile Analysis (pct_volatile):")
for q in results["quartile_pct_volatile"]:
    log.info(f"   {q['quartile']}: ICU rate={q['icu_rate']:.3f}, n={q['count']}")
log.info(f"3. DCA: Combined peak NB={max(results['dca']['combined_nb']):.4f}")
log.info(f"4. Calibration: Combined slope={cal_comb['slope']:.3f}, intercept={cal_comb['intercept']:.3f}")
log.info(f"5. Bootstrap: optimism={results['bootstrap_optimism']['optimism']:.4f}, corrected AUROC={results['bootstrap_optimism']['corrected_auroc']:.4f}")
log.info(f"6. Bhattacharyya: S-H={results['bhattacharyya']['stable_hypo']}, S-V={results['bhattacharyya']['stable_volatile']}, H-V={results['bhattacharyya']['hypo_volatile']}")
log.info(f"7. Vasopressor: users={results['vasopressor_stratified'].get('users_auroc')}, non-users={results['vasopressor_stratified'].get('nonusers_auroc')}")
log.info("=== Step 12 COMPLETE ===")
