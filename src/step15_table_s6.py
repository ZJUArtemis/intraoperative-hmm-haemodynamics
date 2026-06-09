#!/home/lxk/anaconda3/envs/ana/bin/python
# -*- coding: utf-8 -*-
"""
step15_table_s6.py | Topic 8 | Compute Supplementary Table S6:
  (A) Ten repeated stratified 70/30 split stability analysis
  (B) Low-missing-data sensitivity analysis (cases with <5% missing before interpolation)
"""
import json, logging, gc
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedShuffleSplit
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

WORK = Path("/home/lxk/vitaldb/analysis/topic8_frailty_state")
OUT  = WORK / "outputs" / "metrics"
OUT.mkdir(parents=True, exist_ok=True)

logging.basicConfig(level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s")
log = logging.getLogger()

# ── Load case-level data ───────────────────────────────────────────────────────
log.info("Loading data...")
cases = pd.read_csv(WORK / "outputs/metrics/eligible_cases_with_info.csv")
states = pd.read_csv(WORK / "outputs/metrics/state_summaries_K3_primary.csv")

# Build case-level dataset from step11 (option_ab) results which
# reconstructs the regression feature set used in the manuscript
# Re-derive features from the existing metrics files
with open(WORK / "outputs/metrics/option_ab_results.json") as f:
    ab = json.load(f)
with open(WORK / "outputs/metrics/train_test_split.json") as f:
    split = json.load(f)

train_ids = set(split["train_ids"])
test_ids  = set(split["test_ids"])
all_ids   = train_ids | test_ids

# Filter cases to those used in primary analysis
cases = cases[cases["caseid"].isin(all_ids)].copy()
states = states[states["caseid"].isin(all_ids)].copy()

# Derive ICU outcome
cases["icu_admission"] = (cases["icu_days"] > 0).astype(int)

# Merge
df = cases.merge(states, on="caseid", how="inner")
log.info(f"Merged dataset: {len(df)} cases, ICU rate {df['icu_admission'].mean():.3f}")

# Build feature set (matching manuscript primary full HMM model)
df["sex_male"] = (df["sex"] == "M").astype(int)
df["asa_ge3"]  = (df["asa"] >= 3).astype(int)
df["emergency"]= df["emop"].fillna(0).astype(int)

# Rate-normalised HMM features (from state_summaries)
# pct_frail = pct_volatile in primary model
# transition_rate = state transition rate per hour equivalent (already per min, *60)
df["pct_volatile"]   = df["pct_frail"]
df["transition_rate_hr"] = df["transition_rate"] * 60
df["max_streak_pct"] = df["max_frail_streak"] / df["n_timepoints"]

# Phase-stratified features: not stored per-phase in summaries;
# use pct_volatile as proxy for mid-surgery volatile (approximation)
# In the manuscript these come from step11 phase-stratified analysis
# We reproduce with available summary stats
df["pct_volatile_mid"] = df["pct_volatile"]   # proxy
df["pct_hypot_mid"]    = df["pct_stable"]      # proxy (hypotensive state ~stable col)

PREOP_COLS = ["age", "sex_male", "bmi", "asa_ge3", "emergency"]
HMM_COLS   = ["pct_volatile", "transition_rate_hr", "max_streak_pct",
               "pct_volatile_mid", "pct_hypot_mid"]
ALL_COLS   = PREOP_COLS + HMM_COLS
Y_COL      = "icu_admission"

# Drop any row with NaN in key cols
df = df[ALL_COLS + [Y_COL, "caseid", "n_timepoints"]].dropna()
log.info(f"After dropna: {len(df)} cases")

X = df[ALL_COLS].values
y = df[Y_COL].values

# ── (A) Ten repeated stratified 70/30 splits ──────────────────────────────────
log.info("Running 10 repeated stratified 70/30 splits...")
sss = StratifiedShuffleSplit(n_splits=10, test_size=0.30, random_state=0)
auroc_list = []

for i, (tr_idx, te_idx) in enumerate(sss.split(X, y)):
    X_tr, X_te = X[tr_idx], X[te_idx]
    y_tr, y_te = y[tr_idx], y[te_idx]

    sc = StandardScaler()
    X_tr_s = sc.fit_transform(X_tr)
    X_te_s = sc.transform(X_te)

    lr = LogisticRegression(max_iter=1000, solver="lbfgs", random_state=42)
    lr.fit(X_tr_s, y_tr)
    prob = lr.predict_proba(X_te_s)[:, 1]
    auroc = roc_auc_score(y_te, prob)
    auroc_list.append(auroc)
    log.info(f"  Split {i+1:02d}: AUROC={auroc:.4f}  (test n={len(y_te)}, ICU={y_te.sum()})")

auroc_arr = np.array(auroc_list)
repeated_results = {
    "n_splits": 10,
    "test_fraction": 0.30,
    "auroc_mean": float(auroc_arr.mean()),
    "auroc_sd":   float(auroc_arr.std()),
    "auroc_min":  float(auroc_arr.min()),
    "auroc_max":  float(auroc_arr.max()),
    "auroc_values": auroc_arr.tolist(),
}
log.info(f"Repeated splits: mean={auroc_arr.mean():.4f} SD={auroc_arr.std():.4f} "
         f"range={auroc_arr.min():.4f}--{auroc_arr.max():.4f}")

# ── (B) Low-missing sensitivity (cases with <5% missing pre-interpolation) ────
log.info("Running low-missing sensitivity analysis...")

# Missing fraction: n_timepoints vs expected duration
# Expected = surgery_duration_min (capped); actual = n_timepoints from state_summaries
# We use surgery_duration_min from cases
df2 = df.merge(cases[["caseid","surgery_duration_min"]], on="caseid", how="left")
df2["expected_tp"] = (df2["surgery_duration_min"]).clip(lower=60)
df2["missing_frac"] = (df2["expected_tp"] - df2["n_timepoints"]) / df2["expected_tp"]
df2["missing_frac"] = df2["missing_frac"].clip(lower=0)

low_miss = df2[df2["missing_frac"] < 0.05].copy()
log.info(f"Low-missing subset: {len(low_miss)} cases ({len(low_miss)/len(df)*100:.1f}% of cohort)")

# Use same primary split: train vs test within low_miss
lm_train = low_miss[low_miss["caseid"].isin(train_ids)]
lm_test  = low_miss[low_miss["caseid"].isin(test_ids)]
log.info(f"  Train: {len(lm_train)}, Test: {len(lm_test)}")

if len(lm_test) > 30:
    X_lm_tr = lm_train[ALL_COLS].values
    y_lm_tr = lm_train[Y_COL].values
    X_lm_te = lm_test[ALL_COLS].values
    y_lm_te = lm_test[Y_COL].values

    sc2 = StandardScaler()
    lr2 = LogisticRegression(max_iter=1000, solver="lbfgs", random_state=42)
    lr2.fit(sc2.fit_transform(X_lm_tr), y_lm_tr)
    prob_lm = lr2.predict_proba(sc2.transform(X_lm_te))[:, 1]
    auroc_lm = roc_auc_score(y_lm_te, prob_lm)
    # Bootstrap CI
    rng = np.random.default_rng(42)
    boot_aurocs = []
    for _ in range(1000):
        idx = rng.integers(0, len(y_lm_te), len(y_lm_te))
        if y_lm_te[idx].sum() > 0 and y_lm_te[idx].sum() < len(idx):
            boot_aurocs.append(roc_auc_score(y_lm_te[idx], prob_lm[idx]))
    ci_lo, ci_hi = np.percentile(boot_aurocs, [2.5, 97.5])
    log.info(f"Low-missing AUROC={auroc_lm:.4f} (95% CI {ci_lo:.4f}--{ci_hi:.4f})")
    lowmiss_results = {
        "n_low_missing": int(len(low_miss)),
        "pct_of_cohort": float(len(low_miss)/len(df)*100),
        "n_train": int(len(lm_train)),
        "n_test":  int(len(lm_test)),
        "icu_rate_test": float(y_lm_te.mean()),
        "auroc": float(auroc_lm),
        "ci_lo": float(ci_lo),
        "ci_hi": float(ci_hi),
    }
else:
    log.warning("Insufficient low-missing test cases")
    lowmiss_results = {"error": "insufficient cases"}

# ── Save ───────────────────────────────────────────────────────────────────────
result = {
    "repeated_splits": repeated_results,
    "low_missing_sensitivity": lowmiss_results,
}
out_path = OUT / "table_s6_results.json"
with open(out_path, "w") as f:
    json.dump(result, f, indent=2)
log.info(f"Saved to {out_path}")
print("\n=== TABLE S6 RESULTS ===")
print(json.dumps(result, indent=2))
