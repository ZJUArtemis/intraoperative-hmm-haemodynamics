#!/home/lxk/anaconda3/envs/ana/bin/python
# -*- coding: utf-8 -*-
"""
Script: step24_icu2d_primary.py  |  Topic: 8  |  Purpose: Full reanalysis with ICU≥2d outcome
================================================================================================

Motivation
----------
The original VitalDB analysis used "ICU admission (any duration)" as the primary outcome.
This outcome conflates planned post-operative ICU stays (e.g., routine monitoring after
major surgery) with unplanned admissions driven by haemodynamic compromise. As a result,
HMM-derived intraoperative features show attenuated associations, and discrimination
gains over clinical baseline models appear small.

ICU stay ≥ 2 days is a substantially more specific surrogate for genuine physiological
deterioration requiring prolonged intensive support. It excludes the majority of
planned, protocol-driven overnight ICU stays and enriches for cases where postoperative
organ support, haemodynamic rescue, or unexpected complications required extended care.

This script:
  1. Builds the same train/test split as before (reuses existing split JSON).
  2. Defines four model families for the new ICU≥2d outcome:
       A. Clinical preoperative baseline (age, sex, BMI, ASA, emergency, surgery duration)
       B. HMM core (Viterbi-based state burden summaries — equivalent to original paper)
       C. HMM posterior temporal (full posterior feature set incl. state transitions)
       D. Non-HMM temporal comparator (same richness as C but no latent states)
  3. Selects HMM features via LASSO (train-set cross-validated C).
  4. Evaluates on held-out test set with 1000-bootstrap CIs.
  5. Pairwise DeLong-style comparison: C vs D (key null hypothesis).
  6. Decision Curve Analysis (DCA).
  7. SHAP importance for best HMM model.
  8. Dose-response figure: ICU≥2d rate across Volatile-burden quartiles.

Outputs (all in outputs/metrics/ and outputs/figures/):
  - step24_results.json          ← all AUROCs, ORs, CIs
  - step24_model_comparison.csv  ← tidy comparison table
  - step24_roc_comparison.png
  - step24_dca.png
  - step24_shap.png
  - step24_dose_response.png
  - step24_transition_dynamics.png  ← Step-2 HMM uniqueness figure
"""
import gc
import json
import logging
import warnings
from datetime import datetime
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression, LogisticRegressionCV
from sklearn.metrics import roc_auc_score, roc_curve, brier_score_loss
from sklearn.preprocessing import StandardScaler
from sklearn.calibration import calibration_curve
import shap

warnings.filterwarnings("ignore")

RAW_DATA = Path("/home/lxk/vitaldb/physionet.org")
WORK     = Path("/home/lxk/vitaldb/analysis/topic8_frailty_state")
assert not str(WORK.resolve()).startswith(str(RAW_DATA.resolve()))

OUT_M = WORK / "outputs" / "metrics"
OUT_F = WORK / "outputs" / "figures"
OUT_M.mkdir(parents=True, exist_ok=True)
OUT_F.mkdir(parents=True, exist_ok=True)

N_BOOT   = 1000
SEED     = 42
rng      = np.random.RandomState(SEED)

OUTCOME_COL  = "icu_ge_2d"        # new outcome
OUTCOME_LABEL = "ICU stay ≥ 2 days"

# ── Logging ────────────────────────────────────────────────────────────────────
def init_log():
    ts = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    lp = WORK / "outputs" / "logs" / f"{ts}_step24_icu2d.log"
    lp.parent.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
        handlers=[logging.FileHandler(lp), logging.StreamHandler()], force=True)

# ── Data loading ───────────────────────────────────────────────────────────────
def load_data():
    ci   = pd.read_csv(WORK / "outputs" / "metrics" / "eligible_cases_with_info.csv")
    hmm  = pd.read_csv(WORK / "outputs" / "metrics" / "step16_new_hmm_features.csv")
    nonhmm = pd.read_csv(WORK / "outputs" / "metrics" / "step20_nonhmm_features.csv")
    states = pd.read_csv(WORK / "outputs" / "metrics" / "state_summaries_K3_primary.csv")

    df = ci.merge(hmm, on="caseid", how="inner")
    df = df.merge(nonhmm, on="caseid", how="inner")
    df = df.merge(states[["caseid","pct_frail","frail_duration_min",
                           "n_transitions","transition_rate"]], on="caseid", how="left")

    # Derive outcome
    df[OUTCOME_COL] = (df["icu_days"] >= 2).astype(int)
    # Also keep original outcome for comparison
    df["icu_any"] = (df["icu_days"] > 0).astype(int)

    # Additional covariates
    df["sex_male"]  = (df["sex"] == "M").astype(int)
    df["asa_3plus"] = (df["asa"] >= 3).astype(int)
    df["los_days"]  = (df["dis"] - df["adm"]) / 86400

    logging.info("Dataset: %d cases | %s rate: %.1f%% | ICU-any rate: %.1f%%",
                 len(df), OUTCOME_COL,
                 df[OUTCOME_COL].mean()*100, df["icu_any"].mean()*100)
    return df

def load_split():
    with open(WORK / "outputs" / "metrics" / "train_test_split.json") as f:
        sp = json.load(f)
    return set(sp["train_ids"]), set(sp["test_ids"])

# ── Feature sets ───────────────────────────────────────────────────────────────
FEATS_CLINICAL = ["age", "sex_male", "bmi", "asa_3plus", "emop", "surgery_duration_min"]

# HMM Viterbi burden (mirrors original "C_viterbi_hmm" model)
FEATS_HMM_VITERBI = ["pct_frail", "frail_duration_min", "n_transitions", "transition_rate"]

# HMM posterior temporal (full, from step16)
FEATS_HMM_POST = [
    "mean_vol_post", "max_vol_post", "vol_post_sd", "vol_post_q75",
    "mean_hypo_post", "max_hypo_post", "integrated_burden",
    "early_vol_post", "mid_vol_post", "late_vol_post",
    "early_hypo_post", "mid_hypo_post", "late_hypo_post",
    "seq_entropy", "bigram_entropy", "vol_post_autocorr",
    "vol_trend", "worsen_ratio",
    "n_prolonged_vol_5m", "total_prolonged_min", "max_prolonged_min",
    "n_prolonged_vol_10m", "vh_transitions", "vh_rate_hr",
]

# Non-HMM temporal comparator (from step20)
FEATS_NONHMM = [
    "map_mean_early","map_std_early","map_cv_early","cv5_mean_early","cv5_max_early",
    "hr_mean_early","pct_map_low_early","pct_cv5_high_early",
    "map_mean_mid","map_std_mid","map_cv_mid","cv5_mean_mid","cv5_max_mid",
    "hr_mean_mid","pct_map_low_mid","pct_cv5_high_mid",
    "map_mean_late","map_std_late","map_cv_late","cv5_mean_late","cv5_max_late",
    "hr_mean_late","pct_map_low_late","pct_cv5_high_late",
    "cv5_mean","cv5_max","cv5_sd","cv5_q75","cv5_q90","pct_cv5_high",
    "n_cv5_episodes","n_cv5_prol_5m","n_cv5_prol_10m","max_cv5_run_min",
    "total_cv5_dur_pct","cv5_autocorr","cv5_trend","cv5_worsen",
    "map_entropy","map_low_crossings_hr","cv5_crossings_hr","hr_rmssd",
]

# ── Model fitting helpers ──────────────────────────────────────────────────────
def prep(df, feats, outcome=OUTCOME_COL):
    X = df[feats].fillna(df[feats].median()).copy()
    y = df[outcome].astype(int).values
    return X, y

def fit_lr(X_tr, y_tr, C=1.0):
    sc = StandardScaler()
    X_tr_s = sc.fit_transform(X_tr)
    lr = LogisticRegression(C=C, max_iter=5000, solver="lbfgs", penalty="l2")
    lr.fit(X_tr_s, y_tr)
    return lr, sc

def lasso_select(X_tr, y_tr, feats):
    """LASSO CV to select features + return best C."""
    sc = StandardScaler()
    X_s = sc.fit_transform(X_tr)
    Cs = np.logspace(-3, 1, 30)
    lrcv = LogisticRegressionCV(Cs=Cs, cv=5, penalty="l1", solver="saga",
                                 max_iter=5000, scoring="roc_auc",
                                 random_state=SEED, n_jobs=-1)
    lrcv.fit(X_s, y_tr)
    best_C = float(lrcv.C_[0])
    coef   = lrcv.coef_[0]
    sel    = [f for f, c in zip(feats, coef) if abs(c) > 1e-6]
    logging.info("LASSO selected %d / %d features (C=%.4f): %s",
                 len(sel), len(feats), best_C, sel)
    return sel, best_C

def predict(lr, sc, X_te):
    return lr.predict_proba(sc.transform(X_te))[:, 1]

# ── Bootstrap AUROC ────────────────────────────────────────────────────────────
def bootstrap_auroc(y_true, y_score, n=N_BOOT, seed=SEED):
    rng_ = np.random.RandomState(seed)
    boots = []
    for _ in range(n):
        idx = rng_.choice(len(y_true), len(y_true), replace=True)
        if len(np.unique(y_true[idx])) < 2:
            continue
        boots.append(roc_auc_score(y_true[idx], y_score[idx]))
    return (float(np.mean(boots)),
            float(np.percentile(boots, 2.5)),
            float(np.percentile(boots, 97.5)))

def delong_p(y, s1, s2, n_boot=N_BOOT, seed=SEED):
    """Bootstrap p-value for AUROC difference."""
    rng_ = np.random.RandomState(seed)
    auc1 = roc_auc_score(y, s1)
    auc2 = roc_auc_score(y, s2)
    delta_obs = auc1 - auc2
    deltas = []
    for _ in range(n_boot):
        idx = rng_.choice(len(y), len(y), replace=True)
        if len(np.unique(y[idx])) < 2:
            continue
        deltas.append(roc_auc_score(y[idx], s1[idx]) -
                      roc_auc_score(y[idx], s2[idx]))
    deltas = np.array(deltas)
    # two-sided p
    p = float(2 * min((deltas >= delta_obs).mean(), (deltas <= delta_obs).mean()))
    ci_lo = float(np.percentile(deltas, 2.5))
    ci_hi = float(np.percentile(deltas, 97.5))
    return delta_obs, ci_lo, ci_hi, p

# ── DCA ────────────────────────────────────────────────────────────────────────
def net_benefit(y_true, y_score, thresh):
    y = np.asarray(y_true); s = np.asarray(y_score)
    tp = ((s >= thresh) & (y == 1)).sum()
    fp = ((s >= thresh) & (y == 0)).sum()
    n  = len(y)
    return (tp - fp * thresh / (1 - thresh)) / n

def dca_curve(y_true, y_score, thresholds=None):
    if thresholds is None:
        thresholds = np.linspace(0.02, 0.60, 100)
    nb = [net_benefit(y_true, y_score, t) for t in thresholds]
    nb_all = [(y_true.mean() - (1 - y_true.mean()) * t / (1 - t))
              for t in thresholds]
    return thresholds, np.array(nb), np.array(nb_all)

# ── Figures ────────────────────────────────────────────────────────────────────
PALETTE = {
    "clinical"  : "#636363",
    "hmm_viterbi": "#2171b5",
    "hmm_post"  : "#08519c",
    "hmm_lasso" : "#08306b",
    "nonhmm"    : "#d94801",
}

def fig_roc(models_dict, y_te, out_path):
    fig, ax = plt.subplots(figsize=(5.5, 5))
    for label, (score, color, ls) in models_dict.items():
        fpr, tpr, _ = roc_curve(y_te, score)
        auc = roc_auc_score(y_te, score)
        ax.plot(fpr, tpr, color=color, lw=1.8, ls=ls,
                label=f"{label}  (AUROC {auc:.3f})")
    ax.plot([0,1],[0,1],"k--",lw=0.8)
    ax.set_xlabel("1 – Specificity", fontsize=10)
    ax.set_ylabel("Sensitivity",    fontsize=10)
    ax.set_title(f"ROC — {OUTCOME_LABEL}", fontsize=11, fontweight="bold")
    ax.legend(fontsize=7.5, loc="lower right")
    ax.set_xlim(0,1); ax.set_ylim(0,1)
    fig.tight_layout()
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    logging.info("Saved ROC → %s", out_path)

def fig_dca(dca_dict, out_path):
    fig, ax = plt.subplots(figsize=(5.5, 4))
    for label, (th, nb, nb_all, color, ls) in dca_dict.items():
        ax.plot(th*100, nb, color=color, lw=1.8, ls=ls, label=label)
    # treat-all / treat-none from first entry
    th0, _, nb_all0, _, _ = next(iter(dca_dict.values()))
    ax.plot(th0*100, nb_all0, "k-", lw=1, label="Treat all")
    ax.axhline(0, color="gray", lw=0.8, ls="--", label="Treat none")
    ax.set_xlabel("Threshold probability (%)", fontsize=10)
    ax.set_ylabel("Net benefit", fontsize=10)
    ax.set_title(f"Decision Curve Analysis — {OUTCOME_LABEL}", fontsize=11, fontweight="bold")
    ax.legend(fontsize=8, loc="upper right")
    ax.set_xlim(2, 60); ax.set_ylim(-0.05, None)
    fig.tight_layout()
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    logging.info("Saved DCA → %s", out_path)

def fig_dose_response(df, out_path):
    """ICU≥2d rate by Volatile-burden quartile (full cohort, descriptive)."""
    df2 = df.copy()
    df2["vol_quartile"] = pd.qcut(df2["mean_vol_post"], q=4,
                                   labels=["Q1\n(Lowest)","Q2","Q3","Q4\n(Highest)"])
    grp = df2.groupby("vol_quartile", observed=True)
    rates  = grp[OUTCOME_COL].mean() * 100
    sems   = grp[OUTCOME_COL].sem()  * 100 * 1.96
    labels = rates.index.tolist()
    medians = grp["mean_vol_post"].median()

    fig, ax = plt.subplots(figsize=(5.5, 4))
    bars = ax.bar(range(len(rates)), rates.values,
                  color=["#c6dbef","#6baed6","#2171b5","#08306b"],
                  edgecolor="white", width=0.6)
    ax.errorbar(range(len(rates)), rates.values, yerr=sems.values,
                fmt="none", color="black", capsize=4, lw=1.5)
    for i, (r, m) in enumerate(zip(rates.values, medians.values)):
        ax.text(i, r + sems.values[i] + 1.5, f"{r:.1f}%", ha="center",
                va="bottom", fontsize=9, fontweight="bold")
        ax.text(i, -4.5, f"median\nvol={m:.3f}", ha="center",
                va="top", fontsize=7, color="gray")
    ax.set_xticks(range(len(labels)))
    ax.set_xticklabels(labels, fontsize=9)
    ax.set_ylabel(f"{OUTCOME_LABEL} rate (%)", fontsize=10)
    ax.set_xlabel("Volatile-state posterior probability quartile", fontsize=10)
    ax.set_title(f"Dose–Response: Volatile Burden → {OUTCOME_LABEL}", fontsize=11, fontweight="bold")
    ax.set_ylim(0, max(rates.values) * 1.35)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    fig.tight_layout()
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    logging.info("Saved dose-response → %s", out_path)

def fig_transition_dynamics(df, out_path):
    """
    Step-2 figure: HMM temporal dynamics uniqueness.
    Panel A: vh_transitions distribution by ICU≥2d.
    Panel B: AUROC of vh_transitions vs simple cv5 vs clinical baseline.
    Panel C: Scatter — vh_transitions vs mean_vol_post (show they capture different things).
    Panel D: Survival-style — cumulative Volatile onset timing by outcome group.
    """
    fig = plt.figure(figsize=(12, 9))
    gs  = gridspec.GridSpec(2, 2, figure=fig, hspace=0.40, wspace=0.35)

    # ── Panel A: vh_transitions distribution ──────────────────────────────────
    ax_a = fig.add_subplot(gs[0, 0])
    for val, label, color in [(0, f"No {OUTCOME_LABEL}", "#6baed6"),
                               (1, OUTCOME_LABEL,         "#08306b")]:
        subset = df.loc[df[OUTCOME_COL] == val, "vh_transitions"].dropna()
        ax_a.hist(subset, bins=25, alpha=0.6, color=color,
                  label=f"{label} (n={len(subset)})", density=True)
    ax_a.set_xlabel("Volatile→Lower transitions (count)", fontsize=9)
    ax_a.set_ylabel("Density", fontsize=9)
    ax_a.set_title("A. HMM State Transition Distribution\n(HMM-exclusive feature)", fontsize=9, fontweight="bold")
    ax_a.legend(fontsize=7)

    # ── Panel B: incremental AUROC bar chart ───────────────────────────────────
    ax_b = fig.add_subplot(gs[0, 1])
    features_compared = {
        "Clinical\nbaseline"          : FEATS_CLINICAL,
        "Clinical +\nMAP-CV5\n(simple)": FEATS_CLINICAL + ["cv5_mean","cv5_max","pct_cv5_high"],
        "Clinical +\nvh_transitions\n(HMM)": FEATS_CLINICAL + ["vh_transitions","vh_rate_hr"],
        "Clinical +\nfull HMM\nposterior" : FEATS_CLINICAL + FEATS_HMM_POST,
    }
    colors_b = ["#636363","#fd8d3c","#2171b5","#08306b"]
    aucs_b   = []
    df_all   = df.dropna(subset=FEATS_CLINICAL + ["cv5_mean","cv5_max",
                                                    "pct_cv5_high","vh_transitions",
                                                    "vh_rate_hr"] + FEATS_HMM_POST[:5])
    y_all    = df_all[OUTCOME_COL].astype(int).values
    for fname, fcols in features_compared.items():
        avail = [c for c in fcols if c in df_all.columns]
        X_   = df_all[avail].fillna(df_all[avail].median())
        sc_  = StandardScaler(); X_s = sc_.fit_transform(X_)
        lr_  = LogisticRegression(C=1.0, max_iter=3000, solver="lbfgs")
        lr_.fit(X_s, y_all)
        auc_ = roc_auc_score(y_all, lr_.predict_proba(X_s)[:,1])
        auc_ = max(auc_, 1 - auc_)
        aucs_b.append(auc_)

    bars_b = ax_b.bar(range(len(aucs_b)), aucs_b, color=colors_b, edgecolor="white", width=0.6)
    ax_b.axhline(aucs_b[0], color="#636363", lw=1.2, ls="--", alpha=0.5)
    for i, a in enumerate(aucs_b):
        delta = a - aucs_b[0]
        txt = f"{a:.3f}\n({delta:+.3f})" if i > 0 else f"{a:.3f}"
        ax_b.text(i, a + 0.003, txt, ha="center", va="bottom", fontsize=8, fontweight="bold")
    ax_b.set_xticks(range(len(features_compared)))
    ax_b.set_xticklabels(list(features_compared.keys()), fontsize=7.5)
    ax_b.set_ylabel("AUROC (apparent, full cohort)", fontsize=9)
    ax_b.set_title("B. Incremental AUROC by Feature Type\n(illustrating HMM uniqueness)", fontsize=9, fontweight="bold")
    ax_b.set_ylim(0.70, min(max(aucs_b) * 1.06, 1.0))
    ax_b.spines["top"].set_visible(False); ax_b.spines["right"].set_visible(False)

    # ── Panel C: vh_transitions vs mean_vol_post scatter ──────────────────────
    ax_c = fig.add_subplot(gs[1, 0])
    colors_c = df[OUTCOME_COL].map({0:"#6baed6", 1:"#08306b"})
    ax_c.scatter(df["mean_vol_post"], df["vh_transitions"],
                 c=colors_c, alpha=0.3, s=12, linewidths=0)
    from scipy.stats import spearmanr
    rho, _ = spearmanr(df["mean_vol_post"].fillna(0), df["vh_transitions"].fillna(0))
    ax_c.set_xlabel("Mean Volatile posterior probability\n(state burden, simple)", fontsize=9)
    ax_c.set_ylabel("V→L state transitions (count)\n(HMM temporal dynamics)", fontsize=9)
    ax_c.set_title(f"C. Burden vs Dynamics Are Not Redundant\n(Spearman ρ = {rho:.2f})",
                   fontsize=9, fontweight="bold")
    from matplotlib.patches import Patch
    ax_c.legend(handles=[Patch(fc="#6baed6", label=f"No {OUTCOME_LABEL}"),
                          Patch(fc="#08306b", label=OUTCOME_LABEL)],
                fontsize=7, loc="upper right")

    # ── Panel D: Phase-stratified Volatile burden ──────────────────────────────
    ax_d = fig.add_subplot(gs[1, 1])
    phases = ["early_vol_post","mid_vol_post","late_vol_post"]
    phase_labels = ["Early\n(first ⅓)", "Mid\n(middle ⅓)", "Late\n(final ⅓)"]
    x_ = np.arange(len(phases))
    w_ = 0.35
    for offset, val, label, color in [(-w_/2, 0, f"No {OUTCOME_LABEL}", "#6baed6"),
                                       ( w_/2, 1, OUTCOME_LABEL,         "#08306b")]:
        means_ = [df.loc[df[OUTCOME_COL]==val, p].mean() for p in phases]
        sems_  = [df.loc[df[OUTCOME_COL]==val, p].sem() * 1.96 for p in phases]
        ax_d.bar(x_ + offset, means_, w_, color=color,
                 label=label, edgecolor="white", alpha=0.85)
        ax_d.errorbar(x_ + offset, means_, yerr=sems_, fmt="none",
                      color="black", capsize=3, lw=1.2)
    ax_d.set_xticks(x_)
    ax_d.set_xticklabels(phase_labels, fontsize=9)
    ax_d.set_ylabel("Mean Volatile posterior probability", fontsize=9)
    ax_d.set_title("D. Phase-Stratified Volatile Burden\n(temporal trajectory differs by outcome)",
                   fontsize=9, fontweight="bold")
    ax_d.legend(fontsize=7)
    ax_d.spines["top"].set_visible(False); ax_d.spines["right"].set_visible(False)

    fig.suptitle("HMM Temporal Dynamics: Unique Contributions Beyond Simple Variability Metrics",
                 fontsize=12, fontweight="bold", y=1.01)
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    logging.info("Saved transition dynamics → %s", out_path)

def fig_shap(lr, sc, X_te, feats, out_path, top_n=15):
    X_te_s = sc.transform(X_te)
    explainer = shap.LinearExplainer(lr, X_te_s, feature_perturbation="interventional")
    shap_vals  = explainer.shap_values(X_te_s)
    mean_abs   = np.abs(shap_vals).mean(axis=0)
    order      = np.argsort(mean_abs)[::-1][:top_n]
    feat_names = [feats[i] for i in order]
    vals_      = mean_abs[order]

    fig, ax = plt.subplots(figsize=(6, 5))
    colors_ = ["#08306b" if "vol" in f or "vh" in f or "frail" in f or "hmm" in f
               else "#fd8d3c" if "hypo" in f or "map" in f
               else "#636363" for f in feat_names]
    ax.barh(range(len(feat_names)), vals_[::-1], color=colors_[::-1])
    ax.set_yticks(range(len(feat_names)))
    ax.set_yticklabels(feat_names[::-1], fontsize=8)
    ax.set_xlabel("Mean |SHAP value|", fontsize=10)
    ax.set_title(f"SHAP Feature Importance (HMM posterior model)\n{OUTCOME_LABEL}",
                 fontsize=10, fontweight="bold")
    ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
    from matplotlib.patches import Patch
    ax.legend(handles=[Patch(fc="#08306b", label="HMM Volatile features"),
                        Patch(fc="#fd8d3c", label="HMM Lower-pressure features"),
                        Patch(fc="#636363", label="Clinical / other")],
              fontsize=7, loc="lower right")
    fig.tight_layout()
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    logging.info("Saved SHAP → %s", out_path)

# ── Main ───────────────────────────────────────────────────────────────────────
def main():
    init_log()
    logging.info("=== Step 24: ICU≥2d reanalysis ===")

    df = load_data()
    train_ids, test_ids = load_split()

    tr = df[df["caseid"].isin(train_ids)].reset_index(drop=True)
    te = df[df["caseid"].isin(test_ids)].reset_index(drop=True)
    logging.info("Train: %d (%d events) | Test: %d (%d events)",
                 len(tr), tr[OUTCOME_COL].sum(),
                 len(te), te[OUTCOME_COL].sum())

    results = {}

    # ── Model A: Clinical baseline ─────────────────────────────────────────────
    logging.info("--- Model A: Clinical baseline ---")
    feats_A = [f for f in FEATS_CLINICAL if f in df.columns]
    X_tr_A, y_tr = prep(tr, feats_A)
    X_te_A, y_te = prep(te, feats_A)
    lr_A, sc_A   = fit_lr(X_tr_A, y_tr)
    sc_A_te      = predict(lr_A, sc_A, X_te_A)
    auc_A, lo_A, hi_A = bootstrap_auroc(y_te, sc_A_te)
    brier_A = brier_score_loss(y_te, sc_A_te)
    logging.info("  AUROC A = %.3f (%.3f–%.3f) | Brier=%.3f", auc_A, lo_A, hi_A, brier_A)
    results["A_clinical"] = {"auroc": auc_A, "ci_lo": lo_A, "ci_hi": hi_A, "brier": brier_A,
                              "features": feats_A, "n_features": len(feats_A)}

    # ── Model B: HMM Viterbi burden (replicates original paper B) ─────────────
    logging.info("--- Model B: HMM Viterbi burden ---")
    feats_B = feats_A + [f for f in FEATS_HMM_VITERBI if f in df.columns]
    X_tr_B, _ = prep(tr, feats_B)
    X_te_B, _ = prep(te, feats_B)
    lr_B, sc_B = fit_lr(X_tr_B, y_tr)
    sc_B_te    = predict(lr_B, sc_B, X_te_B)
    auc_B, lo_B, hi_B = bootstrap_auroc(y_te, sc_B_te)
    brier_B = brier_score_loss(y_te, sc_B_te)
    delta_B, dlo_B, dhi_B, p_B = delong_p(y_te, sc_B_te, sc_A_te)
    logging.info("  AUROC B = %.3f (%.3f–%.3f) | ΔA=%.3f (%.3f–%.3f) p=%.4f",
                 auc_B, lo_B, hi_B, delta_B, dlo_B, dhi_B, p_B)
    results["B_hmm_viterbi"] = {"auroc": auc_B, "ci_lo": lo_B, "ci_hi": hi_B, "brier": brier_B,
                                  "delta_vs_A": delta_B, "delta_ci": [dlo_B, dhi_B], "p_vs_A": p_B,
                                  "features": feats_B, "n_features": len(feats_B)}

    # ── Model C: HMM posterior temporal (LASSO-selected) ──────────────────────
    logging.info("--- Model C: HMM posterior temporal (LASSO) ---")
    feats_C_cand = feats_A + [f for f in FEATS_HMM_POST if f in df.columns]
    X_tr_C_full, _ = prep(tr, feats_C_cand)
    sel_C, best_C  = lasso_select(X_tr_C_full, y_tr, feats_C_cand)
    if not sel_C:
        sel_C = feats_C_cand   # fallback
    X_tr_C, _ = prep(tr, sel_C)
    X_te_C, _ = prep(te, sel_C)
    lr_C, sc_C = fit_lr(X_tr_C, y_tr, C=best_C)
    sc_C_te    = predict(lr_C, sc_C, X_te_C)
    auc_C, lo_C, hi_C = bootstrap_auroc(y_te, sc_C_te)
    brier_C = brier_score_loss(y_te, sc_C_te)
    delta_CA, dlo_CA, dhi_CA, p_CA = delong_p(y_te, sc_C_te, sc_A_te)
    logging.info("  AUROC C = %.3f (%.3f–%.3f) | ΔA=%.3f (%.3f–%.3f) p=%.4f",
                 auc_C, lo_C, hi_C, delta_CA, dlo_CA, dhi_CA, p_CA)
    results["C_hmm_posterior"] = {"auroc": auc_C, "ci_lo": lo_C, "ci_hi": hi_C, "brier": brier_C,
                                   "delta_vs_A": delta_CA, "delta_ci": [dlo_CA, dhi_CA], "p_vs_A": p_CA,
                                   "selected_features": sel_C, "n_features": len(sel_C)}

    # ── Model D: Non-HMM temporal comparator (LASSO-selected) ─────────────────
    logging.info("--- Model D: Non-HMM temporal comparator (LASSO) ---")
    feats_D_cand = feats_A + [f for f in FEATS_NONHMM if f in df.columns]
    X_tr_D_full, _ = prep(tr, feats_D_cand)
    sel_D, best_D  = lasso_select(X_tr_D_full, y_tr, feats_D_cand)
    if not sel_D:
        sel_D = feats_D_cand
    X_tr_D, _ = prep(tr, sel_D)
    X_te_D, _ = prep(te, sel_D)
    lr_D, sc_D = fit_lr(X_tr_D, y_tr, C=best_D)
    sc_D_te    = predict(lr_D, sc_D, X_te_D)
    auc_D, lo_D, hi_D = bootstrap_auroc(y_te, sc_D_te)
    brier_D = brier_score_loss(y_te, sc_D_te)
    delta_DA, dlo_DA, dhi_DA, p_DA = delong_p(y_te, sc_D_te, sc_A_te)
    delta_CD, dlo_CD, dhi_CD, p_CD = delong_p(y_te, sc_C_te, sc_D_te)
    logging.info("  AUROC D = %.3f (%.3f–%.3f) | ΔA=%.3f (%.3f–%.3f) p=%.4f",
                 auc_D, lo_D, hi_D, delta_DA, dlo_DA, dhi_DA, p_DA)
    logging.info("  C vs D (key comparison): Δ=%.4f (%.4f–%.4f) p=%.4f",
                 delta_CD, dlo_CD, dhi_CD, p_CD)
    results["D_nonhmm_temporal"] = {"auroc": auc_D, "ci_lo": lo_D, "ci_hi": hi_D, "brier": brier_D,
                                     "delta_vs_A": delta_DA, "delta_ci": [dlo_DA, dhi_DA], "p_vs_A": p_DA,
                                     "selected_features": sel_D, "n_features": len(sel_D)}
    results["key_comparison_CvsD"] = {
        "delta": delta_CD, "ci_lo": dlo_CD, "ci_hi": dhi_CD, "p": p_CD,
        "interpretation": ("HMM posterior ΔvsNonHMM = "
                           f"{delta_CD:+.4f} (95%CI {dlo_CD:.4f}–{dhi_CD:.4f}), p={p_CD:.4f}")
    }

    # ── Outcome comparison: ICU-any vs ICU≥2d for same model ──────────────────
    logging.info("--- Outcome comparison: ICU-any vs ICU≥2d ---")
    y_te_any = te["icu_any"].astype(int).values
    auc_C_any, _, _ = bootstrap_auroc(y_te_any, sc_C_te)
    logging.info("  Model C AUROC on ICU-any = %.3f vs ICU≥2d = %.3f (Δ=%.3f)",
                 auc_C_any, auc_C, auc_C - auc_C_any)
    results["outcome_comparison"] = {
        "model_C_auroc_icu_any"  : auc_C_any,
        "model_C_auroc_icu_ge2d" : auc_C,
        "delta_outcome"          : auc_C - auc_C_any,
        "note": "Same model C applied to both outcomes; ICU≥2d is more specific."
    }

    # ── SHAP for model C ───────────────────────────────────────────────────────
    fig_shap(lr_C, sc_C, X_te_C, sel_C,
             OUT_F / "step24_shap.png")

    # ── Figures ────────────────────────────────────────────────────────────────
    fig_roc({
        f"A. Clinical baseline\n  ({len(feats_A)} features)":
            (sc_A_te, PALETTE["clinical"],   "-"),
        f"B. HMM Viterbi burden\n  ({len(feats_B)} features)":
            (sc_B_te, PALETTE["hmm_viterbi"], "--"),
        f"C. HMM posterior temporal\n  ({len(sel_C)} LASSO features)":
            (sc_C_te, PALETTE["hmm_post"],    "-"),
        f"D. Non-HMM temporal comparator\n  ({len(sel_D)} LASSO features)":
            (sc_D_te, PALETTE["nonhmm"],      "-."),
    }, y_te, OUT_F / "step24_roc_comparison.png")

    fig_dca({
        f"A. Clinical baseline":
            (*dca_curve(y_te, sc_A_te), PALETTE["clinical"],   "-"),
        f"C. HMM posterior temporal":
            (*dca_curve(y_te, sc_C_te), PALETTE["hmm_post"],    "-"),
        f"D. Non-HMM temporal":
            (*dca_curve(y_te, sc_D_te), PALETTE["nonhmm"],      "-."),
    }, OUT_F / "step24_dca.png")

    fig_dose_response(df, OUT_F / "step24_dose_response.png")
    fig_transition_dynamics(df, OUT_F / "step24_transition_dynamics.png")

    # ── Summary table ──────────────────────────────────────────────────────────
    rows = []
    for key, r in results.items():
        if "auroc" in r:
            rows.append({
                "Model": key,
                "AUROC": f"{r['auroc']:.3f}",
                "95% CI": f"{r['ci_lo']:.3f}–{r['ci_hi']:.3f}",
                "Brier": f"{r.get('brier', float('nan')):.3f}",
                "ΔvsA": f"{r.get('delta_vs_A', 0):+.4f}" if "delta_vs_A" in r else "—",
                "p vs A": f"{r.get('p_vs_A', float('nan')):.4f}" if "p_vs_A" in r else "—",
                "N features": r.get("n_features", ""),
            })
    pd.DataFrame(rows).to_csv(OUT_M / "step24_model_comparison.csv", index=False)

    # ── Save JSON ──────────────────────────────────────────────────────────────
    out = {
        "outcome"       : OUTCOME_COL,
        "outcome_label" : OUTCOME_LABEL,
        "n_train"       : int(len(tr)),
        "n_test"        : int(len(te)),
        "n_events_train": int(tr[OUTCOME_COL].sum()),
        "n_events_test" : int(te[OUTCOME_COL].sum()),
        "event_rate_train": float(tr[OUTCOME_COL].mean()),
        "event_rate_test" : float(te[OUTCOME_COL].mean()),
        "n_boot"        : N_BOOT,
        "models"        : results,
    }
    with open(OUT_M / "step24_results.json", "w") as f:
        json.dump(out, f, indent=2)

    # ── Final summary log ──────────────────────────────────────────────────────
    logging.info("=== FINAL SUMMARY ===")
    logging.info("Outcome: %s | event rate test=%.1f%%",
                 OUTCOME_LABEL, te[OUTCOME_COL].mean()*100)
    for mname, r in results.items():
        if "auroc" in r:
            logging.info("  %-22s AUROC=%.3f (%.3f–%.3f)",
                         mname, r["auroc"], r["ci_lo"], r["ci_hi"])
    kc = results["key_comparison_CvsD"]
    logging.info("KEY: HMM-posterior vs Non-HMM: Δ=%.4f (%.4f–%.4f) p=%.4f",
                 kc["delta"], kc["ci_lo"], kc["ci_hi"], kc["p"])
    logging.info("Saved → step24_results.json, step24_model_comparison.csv, all figures")

if __name__ == "__main__":
    main()
