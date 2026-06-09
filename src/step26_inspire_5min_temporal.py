#!/home/lxk/anaconda3/envs/ana/bin/python
# -*- coding: utf-8 -*-
"""
Script: step26_inspire_5min_temporal.py | Topic: 8
Purpose: Exploratory 5-minute adapted temporal model for INSPIRE pseudo-external validation.

This analysis does not claim external validation of the original HMM pipeline.
Instead, it asks a narrower transportability question:
  Can richer temporal dynamics, adapted to a 5-minute sampling scale, retain
  discriminative value in the INSPIRE pseudo-external cohort?

Models evaluated
----------------
  1. Baseline clinical model
  2. 5-minute adapted simple intraoperative model
  3. 5-minute adapted rich temporal model (no HMM; temporal proxy)

Outputs
-------
  - outputs/metrics/step26_inspire_5min_temporal.json
  - outputs/metrics/step26_inspire_5min_temporal_cohort.csv
"""
from __future__ import annotations

import csv
import json
import logging
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import entropy as sp_entropy
from sklearn.linear_model import LogisticRegression, LogisticRegressionCV
from sklearn.metrics import brier_score_loss, roc_auc_score
from sklearn.preprocessing import StandardScaler


RAW_DATA = Path("/home/lxk/vitaldb/physionet.org")
WORK = Path("/home/lxk/vitaldb/analysis/topic8_frailty_state")
INSPIRE = Path("/home/lxk/vitaldb/inspire/physionet.org/files/inspire/1.3")

DEV_CLIN = WORK / "outputs" / "metrics" / "eligible_cases_with_info.csv"
DEV_SPLIT = WORK / "outputs" / "metrics" / "train_test_split.json"
DEV_1MIN = WORK / "outputs" / "features" / "features_1min.parquet"
PSEUDO_COHORT = WORK / "outputs" / "metrics" / "step25_inspire_pseudo_external_cohort.csv"
VITALS_CSV = INSPIRE / "vitals.csv"

OUT_DIR = WORK / "outputs" / "metrics"
BASELINE_COLS = ["age", "sex_male", "bmi", "asa_3plus", "emop"]
SIMPLE_COLS = BASELINE_COLS + ["mean_map_5m", "map_sd_5m", "pct_lt65_5m", "mean_hr_5m"]
ROLLING_K = 5
MIN_BINS = 12
BOOT_N = 1000
VITAL_ITEMS = {"art_mbp": "MAP", "hr": "HR"}


def safe_path(path: Path) -> Path:
    assert not str(path.resolve()).startswith(str(RAW_DATA.resolve()))
    return path


def init_log(name: str) -> Path:
    ts = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    log_path = safe_path(WORK / "outputs" / "logs" / f"{ts}_{name}.log")
    log_path.parent.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
        handlers=[logging.FileHandler(log_path), logging.StreamHandler()],
        force=True,
    )
    return log_path


def bootstrap_auc(y_true: np.ndarray, y_score: np.ndarray, n: int = BOOT_N, seed: int = 42) -> list[float]:
    rng = np.random.default_rng(seed)
    aucs = []
    for _ in range(n):
        idx = rng.integers(0, len(y_true), len(y_true))
        if len(np.unique(y_true[idx])) < 2:
            continue
        aucs.append(float(roc_auc_score(y_true[idx], y_score[idx])))
    return [float(np.percentile(aucs, 2.5)), float(np.percentile(aucs, 97.5))]


def calibration_metrics(y_true: np.ndarray, y_score: np.ndarray) -> dict[str, float | None]:
    eps = 1e-6
    p = np.clip(y_score, eps, 1 - eps)
    logit_p = np.log(p / (1 - p))
    try:
        slope_model = LogisticRegression(fit_intercept=True, penalty=None, solver="lbfgs", max_iter=1000)
        slope_model.fit(logit_p.reshape(-1, 1), y_true)
        slope = float(slope_model.coef_[0][0])
        intercept = float(slope_model.intercept_[0])
    except Exception:
        slope = None
        intercept = None
    return {
        "brier": float(brier_score_loss(y_true, y_score)),
        "calibration_slope": slope,
        "calibration_intercept": intercept,
    }


def to_float(val) -> float | None:
    if val is None:
        return None
    sval = str(val).strip()
    if not sval:
        return None
    try:
        return float(sval)
    except ValueError:
        return None


def aggregate_dev_to_5min(feat_df: pd.DataFrame) -> pd.DataFrame:
    df = feat_df.copy()
    df["bin5"] = (df["time_min"] // 5).astype(int)
    agg = (
        df.groupby(["caseid", "bin5"], as_index=False)
        .agg({"MAP": "mean", "HR": "mean"})
        .sort_values(["caseid", "bin5"])
    )
    return agg


def add_cv_proxy(seq: pd.DataFrame) -> pd.DataFrame:
    seq = seq.copy().sort_values("bin5")
    roll_std = seq["MAP"].rolling(ROLLING_K, min_periods=3).std()
    roll_mean = seq["MAP"].rolling(ROLLING_K, min_periods=3).mean()
    seq["cv_proxy"] = (roll_std / roll_mean.replace(0, np.nan)).clip(0, 5)
    return seq


def extract_temporal_features(seq: pd.DataFrame, cv_high_thresh: float) -> dict[str, float] | None:
    seq = seq.copy().sort_values("bin5")
    seq["MAP"] = pd.to_numeric(seq["MAP"], errors="coerce").clip(20, 300)
    seq["HR"] = pd.to_numeric(seq["HR"], errors="coerce").clip(20, 250)
    seq = seq.dropna(subset=["MAP", "HR"])
    if len(seq) < MIN_BINS:
        return None
    seq = add_cv_proxy(seq)
    seq["cv_proxy"] = seq["cv_proxy"].fillna(seq["cv_proxy"].median())

    map_ = seq["MAP"].to_numpy(dtype=float)
    hr_ = seq["HR"].to_numpy(dtype=float)
    cv_ = seq["cv_proxy"].to_numpy(dtype=float)
    t = len(seq)
    e_end = max(1, int(t * 0.20))
    l_start = min(t - 1, int(t * 0.80))
    phases = {"early": (0, e_end), "mid": (e_end, l_start), "late": (l_start, t)}

    rec: dict[str, float] = {}
    for ph, (s, e) in phases.items():
        seg_map = map_[s:e] if e > s else map_[s:s + 1]
        seg_hr = hr_[s:e] if e > s else hr_[s:s + 1]
        seg_cv = cv_[s:e] if e > s else cv_[s:s + 1]
        rec[f"map_mean_{ph}"] = float(np.mean(seg_map))
        rec[f"map_std_{ph}"] = float(np.std(seg_map))
        rec[f"hr_mean_{ph}"] = float(np.mean(seg_hr))
        rec[f"cv_mean_{ph}"] = float(np.mean(seg_cv))
        rec[f"cv_max_{ph}"] = float(np.max(seg_cv))
        rec[f"pct_map_low_{ph}"] = float(np.mean(seg_map < 65))
        rec[f"pct_cv_high_{ph}"] = float(np.mean(seg_cv >= cv_high_thresh))

    rec["mean_map_5m"] = float(np.mean(map_))
    rec["map_sd_5m"] = float(np.std(map_))
    rec["pct_lt65_5m"] = float(np.mean(map_ < 65) * 100.0)
    rec["mean_hr_5m"] = float(np.mean(hr_))

    rec["cv_mean"] = float(np.mean(cv_))
    rec["cv_sd"] = float(np.std(cv_))
    rec["cv_max"] = float(np.max(cv_))
    rec["cv_q75"] = float(np.percentile(cv_, 75))
    rec["pct_cv_high"] = float(np.mean(cv_ >= cv_high_thresh))

    in_run = False
    run_len = 0
    runs: list[int] = []
    for v in cv_:
        if v >= cv_high_thresh:
            in_run = True
            run_len += 1
        else:
            if in_run:
                runs.append(run_len)
            in_run = False
            run_len = 0
    if in_run:
        runs.append(run_len)
    rec["n_cv_episodes"] = float(len(runs))
    rec["n_cv_prol_3bins"] = float(sum(r >= 3 for r in runs))
    rec["max_cv_run_bins"] = float(max(runs) if runs else 0)
    rec["total_cv_dur_pct"] = float(sum(runs) / t if runs else 0.0)

    if t > 2:
        x_prev = cv_[:-1]
        x_next = cv_[1:]
        if np.std(x_prev) == 0 or np.std(x_next) == 0:
            rec["cv_autocorr"] = 0.0
        else:
            rec["cv_autocorr"] = float(np.corrcoef(x_prev, x_next)[0, 1])
        rec["hr_rmssd_5m"] = float(np.sqrt(np.mean(np.diff(hr_) ** 2)))
    else:
        rec["cv_autocorr"] = 0.0
        rec["hr_rmssd_5m"] = 0.0

    x = np.arange(t, dtype=float) / t
    rec["cv_trend"] = float(np.polyfit(x, cv_, 1)[0]) if t > 1 else 0.0
    rec["cv_worsen"] = float(np.mean(cv_[l_start:]) / (np.mean(cv_[:e_end]) + 1e-6))
    cross_cv = sum((cv_[i] >= cv_high_thresh) != (cv_[i + 1] >= cv_high_thresh) for i in range(t - 1))
    cross_low = sum((map_[i] < 65) != (map_[i + 1] < 65) for i in range(t - 1))
    dur_hr = t * 5.0 / 60.0
    rec["cv_crossings_hr"] = float(cross_cv / dur_hr) if dur_hr > 0 else 0.0
    rec["map_low_crossings_hr"] = float(cross_low / dur_hr) if dur_hr > 0 else 0.0

    hist, _ = np.histogram(map_, bins=10, range=(50, 150), density=False)
    hist = hist + 1
    rec["map_entropy"] = float(sp_entropy(hist / hist.sum()))
    return rec


def fit_score_model(
    train_df: pd.DataFrame,
    eval_df: pd.DataFrame,
    cols: list[str],
    y_col: str = "icu",
) -> tuple[dict[str, object], np.ndarray]:
    medians = {c: float(train_df[c].median()) for c in cols}
    x_train = train_df[cols].copy()
    x_eval = eval_df[cols].copy()
    for c, m in medians.items():
        x_train[c] = x_train[c].fillna(m)
        x_eval[c] = x_eval[c].fillna(m)
    scaler = StandardScaler()
    model = LogisticRegression(max_iter=3000, solver="lbfgs", random_state=42)
    model.fit(scaler.fit_transform(x_train.values.astype(float)), train_df[y_col].values.astype(int))
    pred = model.predict_proba(scaler.transform(x_eval.values.astype(float)))[:, 1]
    y_eval = eval_df[y_col].values.astype(int)
    auc = float(roc_auc_score(y_eval, pred))
    ci_lo, ci_hi = bootstrap_auc(y_eval, pred)
    return {
        "n": int(len(eval_df)),
        "events": int(y_eval.sum()),
        "event_rate": float(y_eval.mean()),
        "auroc": auc,
        "auroc_ci_95": [ci_lo, ci_hi],
        **calibration_metrics(y_eval, pred),
    }, pred


def main() -> None:
    log_path = init_log("step26_inspire_5min_temporal")
    logging.info("=== Step 26: INSPIRE 5-minute adapted temporal exploration ===")

    clin = pd.read_csv(DEV_CLIN)
    with open(DEV_SPLIT) as f:
        split = json.load(f)
    train_ids = set(split["train_ids"])
    test_ids = set(split["test_ids"])

    clin["icu"] = (pd.to_numeric(clin["icu_days"], errors="coerce").fillna(0) > 0).astype(int)
    clin["sex_male"] = (clin["sex"] == "M").astype(int)
    clin["asa_3plus"] = (pd.to_numeric(clin["asa"], errors="coerce").fillna(0) >= 3).astype(int)
    clin["emop"] = pd.to_numeric(clin["emop"], errors="coerce").fillna(0).astype(int)

    logging.info("Loading development 1-minute features and aggregating to 5-minute bins...")
    feat_df = pd.read_parquet(DEV_1MIN, columns=["caseid", "time_min", "MAP", "HR"])
    dev5 = aggregate_dev_to_5min(feat_df)
    dev_train5 = dev5[dev5["caseid"].isin(train_ids)].copy()
    dev_train5 = add_cv_proxy(dev_train5)
    cv_high_thresh = float(np.nanpercentile(dev_train5["cv_proxy"].dropna(), 75))
    logging.info("Development 5-minute CV threshold (75th percentile): %.4f", cv_high_thresh)

    logging.info("Extracting development 5-minute temporal features...")
    dev_records = []
    for caseid, grp in dev5.groupby("caseid", sort=False):
        feats = extract_temporal_features(grp, cv_high_thresh)
        if feats is None:
            continue
        feats["caseid"] = int(caseid)
        dev_records.append(feats)
    dev_temporal = pd.DataFrame(dev_records)
    dev_merged = clin[["caseid", "icu"] + BASELINE_COLS].merge(dev_temporal, on="caseid", how="inner")
    train_dev = dev_merged[dev_merged["caseid"].isin(train_ids)].copy()
    test_dev = dev_merged[dev_merged["caseid"].isin(test_ids)].copy()
    logging.info("Development 5-minute merged cohort: train=%d, test=%d", len(train_dev), len(test_dev))

    temporal_cols = [c for c in dev_temporal.columns if c not in {"caseid"}]
    candidate_cols = BASELINE_COLS + [c for c in temporal_cols if c not in SIMPLE_COLS]

    logging.info("Running LASSO feature selection for 5-minute temporal model...")
    med = train_dev[candidate_cols].median()
    x_train_cand = train_dev[candidate_cols].fillna(med).values.astype(float)
    y_train = train_dev["icu"].values.astype(int)
    sc_lasso = StandardScaler()
    x_train_std = sc_lasso.fit_transform(x_train_cand)
    lasso = LogisticRegressionCV(
        Cs=[0.001, 0.003, 0.01, 0.03, 0.1, 0.3, 1.0, 3.0],
        penalty="l1",
        solver="liblinear",
        cv=5,
        scoring="roc_auc",
        max_iter=3000,
        random_state=42,
        n_jobs=-1,
    )
    lasso.fit(x_train_std, y_train)
    coef = lasso.coef_[0]
    temporal_selected = [candidate_cols[i] for i, v in enumerate(coef) if v != 0]
    logging.info("Selected %d/%d temporal-model columns", len(temporal_selected), len(candidate_cols))
    logging.info("Selected columns: %s", temporal_selected)

    baseline_dev_metrics, _ = fit_score_model(train_dev, test_dev, BASELINE_COLS)
    simple_dev_metrics, _ = fit_score_model(train_dev, test_dev, SIMPLE_COLS)
    temporal_dev_metrics, _ = fit_score_model(train_dev, test_dev, temporal_selected)
    logging.info(
        "Development adapted test AUROC: baseline=%.3f simple=%.3f temporal=%.3f",
        baseline_dev_metrics["auroc"],
        simple_dev_metrics["auroc"],
        temporal_dev_metrics["auroc"],
    )

    logging.info("Loading INSPIRE pseudo-external cohort from step25...")
    ext = pd.read_csv(PSEUDO_COHORT)
    ext["op_id"] = ext["op_id"].astype(str)
    target_ops = set(ext["op_id"].tolist())

    logging.info("Streaming INSPIRE vitals for 5-minute MAP/HR sequences...")
    rows = []
    with open(VITALS_CSV, encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            op_id = row["op_id"]
            if op_id not in target_ops:
                continue
            item = row["item_name"]
            if item not in VITAL_ITEMS:
                continue
            val = to_float(row["value"])
            t = to_float(row["chart_time"])
            if val is None or t is None:
                continue
            rows.append((op_id, int(round(t)), VITAL_ITEMS[item], val))
    ext_long = pd.DataFrame(rows, columns=["op_id", "chart_time", "signal", "value"])
    ext_wide = (
        ext_long.pivot_table(index=["op_id", "chart_time"], columns="signal", values="value", aggfunc="median")
        .reset_index()
        .sort_values(["op_id", "chart_time"])
    )
    ext_wide["bin5"] = ext_wide.groupby("op_id").cumcount()

    logging.info("Extracting INSPIRE 5-minute temporal features...")
    ext_records = []
    for op_id, grp in ext_wide.groupby("op_id", sort=False):
        feats = extract_temporal_features(grp[["bin5", "MAP", "HR"]], cv_high_thresh)
        if feats is None:
            continue
        feats["op_id"] = op_id
        ext_records.append(feats)
    ext_temporal = pd.DataFrame(ext_records)

    ext_eval = ext.merge(ext_temporal, on="op_id", how="inner")
    logging.info(
        "INSPIRE temporal-evaluable subset: %d operations, ICU events=%d (%.2f%%)",
        len(ext_eval),
        int(ext_eval["icu"].sum()),
        100.0 * float(ext_eval["icu"].mean()),
    )

    baseline_ext_metrics, pred_baseline = fit_score_model(train_dev, ext_eval, BASELINE_COLS)
    simple_ext_metrics, pred_simple = fit_score_model(train_dev, ext_eval, SIMPLE_COLS)
    temporal_ext_metrics, pred_temporal = fit_score_model(train_dev, ext_eval, temporal_selected)

    ext_eval["pred_baseline_5m"] = pred_baseline
    ext_eval["pred_simple_5m"] = pred_simple
    ext_eval["pred_temporal_5m"] = pred_temporal

    results = {
        "description": "INSPIRE pseudo-external exploration with a 5-minute adapted rich temporal model",
        "development": {
            "cv_high_threshold_5min": cv_high_thresh,
            "train_n": int(len(train_dev)),
            "test_n": int(len(test_dev)),
            "selected_temporal_features": temporal_selected,
            "baseline_test": baseline_dev_metrics,
            "simple_5min_test": simple_dev_metrics,
            "temporal_5min_test": temporal_dev_metrics,
        },
        "pseudo_external": {
            "n": int(len(ext_eval)),
            "events": int(ext_eval["icu"].sum()),
            "event_rate": float(ext_eval["icu"].mean()),
            "baseline_clinical": baseline_ext_metrics,
            "simple_5min": simple_ext_metrics,
            "temporal_5min": temporal_ext_metrics,
        },
        "limitations": [
            "This is an adapted 5-minute temporal proxy model, not the original 1-minute HMM pipeline.",
            "The external cohort remains a same-system pseudo-external INSPIRE subset, not a true multi-center validation.",
            "Only operations with sufficient 5-minute MAP/HR measurements are evaluable for the temporal analysis.",
        ],
    }

    out_json = safe_path(OUT_DIR / "step26_inspire_5min_temporal.json")
    out_csv = safe_path(OUT_DIR / "step26_inspire_5min_temporal_cohort.csv")
    with open(out_json, "w") as f:
        json.dump(results, f, indent=2)
    keep_cols = [
        "op_id",
        "icu",
        "age",
        "sex_male",
        "bmi",
        "asa_3plus",
        "emop",
        "mean_map_5m",
        "map_sd_5m",
        "pct_lt65_5m",
        "mean_hr_5m",
        "pred_baseline_5m",
        "pred_simple_5m",
        "pred_temporal_5m",
    ]
    ext_eval[keep_cols].to_csv(out_csv, index=False)

    logging.info(
        "INSPIRE external AUROC: baseline=%.3f simple_5m=%.3f temporal_5m=%.3f",
        baseline_ext_metrics["auroc"],
        simple_ext_metrics["auroc"],
        temporal_ext_metrics["auroc"],
    )
    logging.info("Saved -> %s", out_json)
    logging.info("Saved -> %s", out_csv)
    logging.info("Log -> %s", log_path)


if __name__ == "__main__":
    main()
