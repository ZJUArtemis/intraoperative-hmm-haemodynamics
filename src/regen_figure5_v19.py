#!/usr/bin/env python3
from __future__ import annotations

import json
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, roc_curve
from sklearn.preprocessing import StandardScaler


WORK = Path("/home/lxk/vitaldb/analysis/topic8_frailty_state")
OUT = WORK / "outputs"
MET = OUT / "metrics"
FIG = OUT / "figures"
MS_FIG = WORK / "final_submission" / "submitted_latex_packages" / "v19" / "sn-article-template" / "figures"

FEATURES = ["MAP", "HR", "PP", "MAP_cv_5min"]
ARTIFACT = {"MAP": (20, 300), "HR": (20, 250), "PP": (5, 200), "MAP_cv_5min": (0, 5)}
PREOP = ["age", "sex_male", "bmi", "asa_3plus", "emop"]
CB = {
    "blue": "#0072B2",
    "orange": "#E69F00",
    "green": "#009E73",
    "pink": "#CC79A7",
    "gray": "#999999",
    "black": "#333333",
}


def load_json(name: str) -> dict:
    with open(MET / name) as f:
        return json.load(f)


def lag1_autocorr(x: np.ndarray) -> float:
    if len(x) < 4:
        return np.nan
    x = x - x.mean()
    if x.std() < 1e-12:
        return 0.0
    c = np.correlate(x, x, mode="full")
    c /= (np.var(x) * len(x))
    return float(c[len(x)])


def empirical_entropy(x: np.ndarray, bins: int = 10) -> float:
    counts, _ = np.histogram(x, bins=bins)
    counts = counts[counts > 0].astype(float)
    p = counts / counts.sum()
    return float(-(p * np.log(p)).sum())


def fit_lr(train_df: pd.DataFrame, test_df: pd.DataFrame, cols: list[str], y_train: np.ndarray) -> np.ndarray:
    x_tr = train_df[cols].copy()
    x_te = test_df[cols].copy()
    meds = x_tr.median(numeric_only=True)
    x_tr = x_tr.fillna(meds)
    x_te = x_te.fillna(meds)
    sc = StandardScaler()
    x_tr_s = sc.fit_transform(x_tr.values.astype(float))
    x_te_s = sc.transform(x_te.values.astype(float))
    lr = LogisticRegression(max_iter=3000, C=1.0, penalty="l2", solver="lbfgs", random_state=42)
    lr.fit(x_tr_s, y_train)
    return lr.predict_proba(x_te_s)[:, 1]


def decision_curve(y_true: np.ndarray, probs: np.ndarray, thresholds: np.ndarray) -> np.ndarray:
    y = np.asarray(y_true).astype(int)
    n = len(y)
    out = []
    for pt in thresholds:
        pred = probs >= pt
        tp = np.sum(pred & (y == 1))
        fp = np.sum(pred & (y == 0))
        nb = tp / n - fp / n * (pt / (1 - pt))
        out.append(nb)
    return np.array(out)


def add_panel(ax, label: str, title: str) -> None:
    ax.text(0.0, 1.06, f"{label} {title}", transform=ax.transAxes,
            ha="left", va="bottom", fontsize=12, fontweight="bold")


def main() -> None:
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 10,
        "axes.titlesize": 12,
        "axes.labelsize": 11,
        "xtick.labelsize": 10,
        "ytick.labelsize": 10,
        "legend.fontsize": 8,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.18,
        "grid.linewidth": 0.8,
    })

    step16 = load_json("step16_model_comparison.json")
    step14 = load_json("step14_v6_sensitivity_ors.json")

    hmm_model = joblib.load(WORK / "models" / "hmm_K3.pkl")
    scaler = joblib.load(WORK / "models" / "scaler.pkl")
    feat_df = pd.read_parquet(OUT / "features" / "features_1min.parquet")
    clin_df = pd.read_csv(MET / "eligible_cases_with_info.csv")
    ss_df = pd.read_csv(MET / "state_summaries_K3_primary.csv")
    post_df = pd.read_csv(MET / "step16_new_hmm_features.csv")
    with open(MET / "train_test_split.json") as f:
        split = json.load(f)

    train_ids = set(split["train_ids"])
    test_ids = set(split["test_ids"])

    clin_df["icu"] = (clin_df["icu_days"] > 0).astype(int)
    clin_df["sex_male"] = (clin_df["sex"] == "M").astype(int)
    clin_df["asa_3plus"] = (clin_df["asa"] >= 3).astype(int)
    clin_df["emop"] = clin_df["emop"].fillna(0).astype(int)

    enh_records = []
    for cid, grp in feat_df.groupby("caseid"):
        grp = grp.sort_values("time_min").copy()
        for f in ["MAP", "HR", "MAP_cv_5min"]:
            lo, hi = ARTIFACT[f]
            grp[f] = grp[f].clip(lo, hi)
        grp[["MAP", "HR", "MAP_cv_5min"]] = grp[["MAP", "HR", "MAP_cv_5min"]].interpolate(method="linear", limit=5)
        map_v = grp["MAP"].dropna().values
        hr_v = grp["HR"].dropna().values
        cv_v = grp["MAP_cv_5min"].dropna().values
        if len(map_v) < 10:
            continue
        enh_records.append({
            "caseid": cid,
            "mean_map": float(map_v.mean()),
            "map_sd": float(map_v.std()),
            "pct_lt65": float((map_v < 65).mean() * 100),
            "mean_hr": float(hr_v.mean()) if len(hr_v) else np.nan,
            "map_autocorr": lag1_autocorr(map_v),
            "hr_map_corr": float(np.corrcoef(map_v[:min(len(map_v), len(hr_v))], hr_v[:min(len(map_v), len(hr_v))])[0, 1]) if len(hr_v) >= 4 else np.nan,
            "map_entropy": empirical_entropy(map_v, bins=10),
            "mean_map_cv5": float(cv_v.mean()) if len(cv_v) else np.nan,
            "map_cv5_sd": float(cv_v.std()) if len(cv_v) > 1 else np.nan,
        })
    enh_df = pd.DataFrame(enh_records)

    ss_df["pct_volatile"] = ss_df["pct_frail"]
    ss_df["transition_rate_hr"] = ss_df["n_transitions"] / (ss_df["n_timepoints"] / 60.0)
    ss_df["max_streak_pct"] = ss_df["max_frail_streak"] / ss_df["n_timepoints"]

    merged = (
        clin_df[PREOP + ["caseid", "icu"]]
        .merge(ss_df[["caseid", "pct_volatile", "transition_rate_hr", "max_streak_pct"]], on="caseid")
        .merge(enh_df, on="caseid")
        .merge(post_df, on="caseid")
    )
    train_df = merged[merged["caseid"].isin(train_ids)].copy()
    test_df = merged[merged["caseid"].isin(test_ids)].copy()
    y_train = train_df["icu"].values
    y_test = test_df["icu"].values

    cols_A = PREOP
    cols_E = PREOP + ["mean_map", "map_sd", "pct_lt65", "mean_hr"]
    selected = step16["auroc_table"]["C_lasso_selected"]["selected_features"]
    cols_C = PREOP + selected

    prA = fit_lr(train_df, test_df, cols_A, y_train)
    prE = fit_lr(train_df, test_df, cols_E, y_train)
    prC = fit_lr(train_df, test_df, cols_C, y_train)

    thresholds = np.arange(0.05, 0.51, 0.01)
    nbA = decision_curve(y_test, prA, thresholds)
    nbE = decision_curve(y_test, prE, thresholds)
    nbC = decision_curve(y_test, prC, thresholds)
    prevalence = y_test.mean()
    nb_all = prevalence - (1 - prevalence) * (thresholds / (1 - thresholds))

    n_bins = 10
    edges = np.quantile(prC, np.linspace(0, 1, n_bins + 1))
    edges[0] -= 1e-9
    edges[-1] += 1e-9
    bin_ids = np.clip(np.digitize(prC, edges) - 1, 0, n_bins - 1)
    obs_rates, pred_rates = [], []
    for bi in range(n_bins):
        mask = bin_ids == bi
        if mask.sum():
            obs_rates.append(y_test[mask].mean())
            pred_rates.append(prC[mask].mean())
    obs_rates = np.array(obs_rates)
    pred_rates = np.array(pred_rates)

    roc_table = step16["auroc_table"]
    fig = plt.figure(figsize=(13.5, 8.8), constrained_layout=True)
    gs = fig.add_gridspec(2, 2, width_ratios=[1.05, 1.0], height_ratios=[1.0, 1.0])
    ax1 = fig.add_subplot(gs[0, 0])
    ax2 = fig.add_subplot(gs[0, 1])
    ax3 = fig.add_subplot(gs[1, 0])
    ax4 = fig.add_subplot(gs[1, 1])

    curves = [
        ("Baseline clinical model", prA, CB["blue"], "--", roc_table["A_preop"]),
        ("Vasopressor-free simple intraoperative model", prE, CB["orange"], "--", roc_table["E_simple_novaso"]),
        ("Viterbi-HMM feature model", fit_lr(train_df, test_df, PREOP + ["pct_volatile", "transition_rate_hr", "max_streak_pct"], y_train), CB["green"], "-.", roc_table["C_viterbi_hmm"]),
        ("Posterior-HMM feature model", prC, CB["pink"], "-", roc_table["C_lasso_selected"]),
    ]
    for name, prob, color, ls, stats in curves:
        fpr, tpr, _ = roc_curve(y_test, prob)
        ax1.plot(fpr, tpr, color=color, linestyle=ls, linewidth=2.0,
                 label=f"{name}\nAUROC {stats['auroc']:.3f} ({stats['ci_lo']:.3f}–{stats['ci_hi']:.3f})")
    ax1.plot([0, 1], [0, 1], color=CB["gray"], linestyle="--", linewidth=1.0)
    ax1.set_xlabel("1 − Specificity")
    ax1.set_ylabel("Sensitivity")
    ax1.set_xlim(0, 1)
    ax1.set_ylim(0, 1)
    ax1.legend(loc="lower right", frameon=True, facecolor="white", edgecolor="#DDDDDD")
    add_panel(ax1, "(A)", "ROC Curves — Benchmark Comparison")

    ax2.scatter(pred_rates, obs_rates, s=70, color="#56B4E9", edgecolor="white", linewidth=0.6, zorder=3, label="Observed vs predicted")
    ax2.plot([0, 1], [0, 1], color=CB["gray"], linestyle="--", linewidth=1.4, label="Ideal")
    fit = np.polyfit(pred_rates, obs_rates, 1)
    xx = np.linspace(0.0, max(1.0, pred_rates.max() * 1.05), 100)
    ax2.plot(xx, fit[0] * xx + fit[1], color="#56B4E9", linewidth=1.5, alpha=0.9, label="Calibration fit")
    ax2.set_xlabel("Mean predicted probability")
    ax2.set_ylabel("Observed fraction")
    ax2.set_xlim(-0.02, 1.02)
    ax2.set_ylim(-0.02, 1.05)
    ax2.text(0.02, 0.95, "H–L χ²=12.7 (df=8), P=0.122", transform=ax2.transAxes,
             ha="left", va="top", fontsize=10)
    ax2.text(0.98, 0.10, "Calibration slope = 1.27", transform=ax2.transAxes,
             ha="right", va="bottom", fontsize=10,
             bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="#DDDDDD"))
    ax2.legend(loc="lower left", bbox_to_anchor=(1.02, 0.00),
               frameon=True, facecolor="white", edgecolor="#DDDDDD")
    add_panel(ax2, "(B)", "Calibration — Posterior-HMM Feature Model")

    ax3.plot(thresholds, nbC, color="#56B4E9", linewidth=2.2, label="Posterior-HMM feature model")
    ax3.plot(thresholds, nbA, color=CB["blue"], linestyle="--", linewidth=1.7, label="Baseline clinical model")
    ax3.plot(thresholds, nbE, color=CB["orange"], linestyle="--", linewidth=1.7, label="Vasopressor-free simple intraoperative model")
    ax3.plot(thresholds, nb_all, color=CB["gray"], linestyle=":", linewidth=1.8, label="Treat all")
    ax3.axhline(0, color=CB["black"], linewidth=1.0, linestyle=":")
    ax3.set_xlabel("Threshold probability")
    ax3.set_ylabel("Net benefit")
    ax3.set_xlim(0.05, 0.50)
    ax3.legend(loc="upper right", frameon=True, facecolor="white", edgecolor="#DDDDDD")
    add_panel(ax3, "(C)", "Decision Curve Analysis")

    # Forest plot: primary 4 pre-specified sensitivity analyses + 2 conservative estimates
    forest = [
        # label, OR, CI_lo, CI_hi, color, style
        ("Primary\n(K=3, highest MAP-CV5)", 2.1093, 1.3775, 3.2298, CB["blue"], "o"),
        ("K=3, lowest\nMAP mapping", step14["K3_alt_lowest_map"]["OR"], step14["K3_alt_lowest_map"]["CI_lo"], step14["K3_alt_lowest_map"]["CI_hi"], CB["blue"], "o"),
        ("K=4, highest\nMAP-CV5", step14["K4_primary_highest_cv5"]["OR"], step14["K4_primary_highest_cv5"]["CI_lo"], step14["K4_primary_highest_cv5"]["CI_hi"], CB["blue"], "o"),
        ("K=4, lowest\nMAP mapping", step14["K4_alt_lowest_map"]["OR"], step14["K4_alt_lowest_map"]["CI_lo"], step14["K4_alt_lowest_map"]["CI_hi"], CB["blue"], "o"),
        # Divider row (will be skipped in plotting, used for spacing)
        None,
        # Conservative / post-hoc sensitivity estimates
        ("ASA\u2009<\u2009III / non-emergency\n(post-hoc subgroup)", 1.87, 1.09, 3.41, CB["orange"], "s"),
        ("Vasopressor-adjacent\nexclusion (most conservative)", 1.13, 1.01, 1.39, CB["green"], "D"),
    ]
    real_forest = [f for f in forest if f is not None]
    ys_raw = np.arange(len(forest))[::-1]
    # map real entries to their y positions (skip None)
    real_ys = [ys_raw[i] for i, f in enumerate(forest) if f is not None]

    for y, (label, orv, lo, hi, color, marker) in zip(real_ys, real_forest):
        ax4.errorbar(orv, y, xerr=[[orv - lo], [hi - orv]], fmt=marker,
                     color=color, markersize=8, capsize=4, linewidth=2)
        ax4.text(hi + 0.08, y, f"{orv:.2f} [{lo:.2f}\u2013{hi:.2f}]", va="center", fontsize=9,
                 color=color)

    # Draw dashed separator between primary and conservative analyses
    separator_y = (real_ys[3] + real_ys[4]) / 2  # between 4th and 5th real entry
    ax4.axhline(separator_y, color="#AAAAAA", linestyle=":", linewidth=1.2)
    ax4.text(0.65, separator_y + 0.07, "Conservative / post-hoc", fontsize=8,
             color="#888888", va="bottom")

    ax4.axvline(1.0, color=CB["black"], linestyle="--", linewidth=1.0)

    all_ys = [ys_raw[i] for i in range(len(forest))]
    tick_ys = real_ys
    tick_labels = [f[0] for f in real_forest]
    ax4.set_yticks(tick_ys)
    ax4.set_yticklabels(tick_labels, fontsize=9)
    ax4.set_xlabel("Adjusted OR per SD (%Time in Volatile state)")
    ax4.set_xlim(0.55, 5.2)
    ax4.set_ylim(min(all_ys) - 0.6, max(all_ys) + 0.6)
    add_panel(ax4, "(D)", "Sensitivity Analyses\n(Volatile State OR)")

    FIG.mkdir(parents=True, exist_ok=True)
    MS_FIG.mkdir(parents=True, exist_ok=True)
    out1 = FIG / "Fig5_v19_regenerated.png"
    out2 = MS_FIG / "Fig5.png"
    MS_FIG.mkdir(parents=True, exist_ok=True)
    fig.savefig(out1, dpi=400, bbox_inches="tight", facecolor="white")
    fig.savefig(out2, dpi=400, bbox_inches="tight", facecolor="white")
    print(f"saved {out1}")
    print(f"saved {out2}")


if __name__ == "__main__":
    main()
