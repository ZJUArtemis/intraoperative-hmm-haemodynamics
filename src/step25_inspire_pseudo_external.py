#!/home/lxk/anaconda3/envs/ana/bin/python
# -*- coding: utf-8 -*-
"""
Script: step25_inspire_pseudo_external.py | Topic: 8
Purpose: Build and evaluate an INSPIRE pseudo-external validation cohort for the
  transportable models from the Topic 8 manuscript.

Scope of this script
--------------------
This script deliberately validates only models that can be reasonably transported to
INSPIRE without re-fitting the latent-state machinery:
  1. Baseline clinical model
  2. Expanded clinical model
  3. Vasopressor-free simple intraoperative model

The HMM / Posterior-HMM models are not validated here because INSPIRE provides 5-minute
sampled intraoperative vitals rather than the 1-minute data used to derive MAP-CV5 and
HMM features in the development cohort.

Pseudo-external cohort definition
---------------------------------
INSPIRE operations are retained if they are:
  - adult (age >= 18)
  - general anesthesia
  - non-cardiothoracic surgery (department != CTS)
  - anesthesia duration >= 60 minutes
  - not directly linked to VitalDB (case_id missing)
  - from subjects who never appear in any linked VitalDB operation

Outputs
-------
  - outputs/metrics/step25_inspire_pseudo_external.json
  - outputs/metrics/step25_inspire_pseudo_external_cohort.csv
"""
from __future__ import annotations

import csv
import json
import logging
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, roc_auc_score
from sklearn.preprocessing import StandardScaler


RAW_DATA = Path("/home/lxk/vitaldb/physionet.org")
WORK = Path("/home/lxk/vitaldb/analysis/topic8_frailty_state")
INSPIRE = Path("/home/lxk/vitaldb/inspire/physionet.org/files/inspire/1.3")

DEV_CLIN = WORK / "outputs" / "metrics" / "eligible_cases_with_info.csv"
DEV_SPLIT = WORK / "outputs" / "metrics" / "train_test_split.json"
DEV_1MIN = WORK / "outputs" / "features" / "features_1min.parquet"

OPS_CSV = INSPIRE / "operations.csv"
DX_CSV = INSPIRE / "diagnosis.csv"
LAB_CSV = INSPIRE / "labs.csv"
VITALS_CSV = INSPIRE / "vitals.csv"

OUT_DIR = WORK / "outputs" / "metrics"

BASELINE_COLS = ["age", "sex_male", "bmi", "asa_3plus", "emop"]
EXPANDED_COLS = BASELINE_COLS + [
    "preop_htn",
    "preop_dm",
    "dept_general",
    "preop_hb",
    "preop_cr",
    "preop_alb",
]
SIMPLE_COLS = BASELINE_COLS + ["mean_map", "map_sd", "pct_lt65", "mean_hr"]
LAB_ITEM_MAP = {"hb": "preop_hb", "creatinine": "preop_cr", "albumin": "preop_alb"}
VITAL_SIGNAL_MAP = {"art_mbp": "MAP", "hr": "HR"}
HTN_PREFIXES = tuple(f"I{i}" for i in range(10, 16))
DM_PREFIXES = tuple(f"E{i}" for i in range(10, 15))
BOOT_N = 1000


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


def to_float(val: str) -> float | None:
    if val is None:
        return None
    val = str(val).strip()
    if not val:
        return None
    try:
        return float(val)
    except ValueError:
        return None


def to_int(val: str) -> int | None:
    x = to_float(val)
    return None if x is None else int(round(x))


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


def fit_and_score(
    train_df: pd.DataFrame,
    ext_df: pd.DataFrame,
    cols: list[str],
    outcome: str = "icu",
) -> dict[str, object]:
    medians = {c: float(train_df[c].median()) for c in cols}
    x_train = train_df[cols].copy()
    x_ext = ext_df[cols].copy()
    for c, m in medians.items():
        x_train[c] = x_train[c].fillna(m)
        x_ext[c] = x_ext[c].fillna(m)

    scaler = StandardScaler()
    model = LogisticRegression(max_iter=3000, solver="lbfgs", random_state=42)
    model.fit(scaler.fit_transform(x_train.values.astype(float)), train_df[outcome].values.astype(int))

    pred = model.predict_proba(scaler.transform(x_ext.values.astype(float)))[:, 1]
    y_ext = ext_df[outcome].values.astype(int)
    auc = float(roc_auc_score(y_ext, pred))
    ci_lo, ci_hi = bootstrap_auc(y_ext, pred)
    cal = calibration_metrics(y_ext, pred)
    return {
        "n": int(len(ext_df)),
        "events": int(y_ext.sum()),
        "event_rate": float(y_ext.mean()),
        "auroc": auc,
        "auroc_ci_95": [ci_lo, ci_hi],
        **cal,
        "train_medians": medians,
    }, pred


def build_dev_training_sets() -> tuple[pd.DataFrame, pd.DataFrame]:
    logging.info("Loading development cohort and train/test split...")
    clin = pd.read_csv(DEV_CLIN)
    with open(DEV_SPLIT) as f:
        split = json.load(f)
    train_ids = set(split["train_ids"])

    clin = clin.copy()
    clin["icu"] = (pd.to_numeric(clin["icu_days"], errors="coerce").fillna(0) > 0).astype(int)
    clin["sex_male"] = (clin["sex"] == "M").astype(int)
    clin["asa_3plus"] = (pd.to_numeric(clin["asa"], errors="coerce").fillna(0) >= 3).astype(int)
    clin["emop"] = pd.to_numeric(clin["emop"], errors="coerce").fillna(0).astype(int)
    clin["dept_general"] = (clin["department"] == "General surgery").astype(int)

    dev = clin[clin["caseid"].isin(train_ids)].copy()
    logging.info("Development training cohort: %d cases", len(dev))

    logging.info("Deriving development simple intraoperative features from 1-minute parquet...")
    feat_df = pd.read_parquet(DEV_1MIN, columns=["caseid", "time_min", "MAP", "HR"])
    records = []
    for caseid, grp in feat_df.groupby("caseid", sort=False):
        if caseid not in train_ids:
            continue
        g = grp.sort_values("time_min").copy()
        g["MAP"] = pd.to_numeric(g["MAP"], errors="coerce").clip(20, 300)
        g["HR"] = pd.to_numeric(g["HR"], errors="coerce").clip(20, 250)
        g[["MAP", "HR"]] = g[["MAP", "HR"]].interpolate(method="linear", limit=5)
        map_v = g["MAP"].dropna().to_numpy()
        hr_v = g["HR"].dropna().to_numpy()
        if len(map_v) < 10:
            continue
        records.append(
            {
                "caseid": int(caseid),
                "mean_map": float(map_v.mean()),
                "map_sd": float(map_v.std()),
                "pct_lt65": float((map_v < 65).mean() * 100.0),
                "mean_hr": float(hr_v.mean()) if len(hr_v) else np.nan,
            }
        )
    simple = pd.DataFrame(records)
    dev_simple = dev.merge(simple, on="caseid", how="inner")
    logging.info("Development training cohort with simple intraop features: %d cases", len(dev_simple))
    return dev, dev_simple


def collect_linked_subjects() -> set[str]:
    linked_subjects: set[str] = set()
    with open(OPS_CSV, encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            if row["case_id"].strip():
                linked_subjects.add(row["subject_id"])
    logging.info("Linked VitalDB subjects in INSPIRE operations: %d", len(linked_subjects))
    return linked_subjects


def build_pseudo_external_core() -> pd.DataFrame:
    linked_subjects = collect_linked_subjects()
    rows = []
    with open(OPS_CSV, encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            age = to_float(row["age"])
            anstart = to_float(row["anstart_time"])
            anend = to_float(row["anend_time"])
            if age is None or anstart is None or anend is None:
                continue
            if age < 18:
                continue
            if row["antype"] != "General":
                continue
            if row["department"] == "CTS":
                continue
            if (anend - anstart) < 60:
                continue
            if row["case_id"].strip():
                continue
            if row["subject_id"] in linked_subjects:
                continue

            weight = to_float(row["weight"])
            height = to_float(row["height"])
            bmi = None
            if weight and height and height > 0:
                bmi = weight / ((height / 100.0) ** 2)

            asa = to_float(row["asa"])
            rows.append(
                {
                    "op_id": row["op_id"],
                    "subject_id": row["subject_id"],
                    "hadm_id": row["hadm_id"],
                    "age": age,
                    "sex_male": 1 if row["sex"] == "M" else 0,
                    "bmi": bmi,
                    "asa_3plus": 1 if (asa is not None and asa >= 3) else 0,
                    "emop": 1 if row["emop"] == "1" else 0,
                    "dept_general": 1 if row["department"] == "GS" else 0,
                    "department": row["department"],
                    "admission_time": to_float(row["admission_time"]),
                    "anstart_time": anstart,
                    "anend_time": anend,
                    "duration_min": anend - anstart,
                    "icu": 1 if row["icuin_time"].strip() else 0,
                }
            )
    cohort = pd.DataFrame(rows)
    logging.info(
        "Pseudo-external core cohort: %d operations, ICU events=%d (%.2f%%)",
        len(cohort),
        int(cohort["icu"].sum()),
        100.0 * float(cohort["icu"].mean()),
    )
    return cohort


def enrich_with_diagnosis(cohort: pd.DataFrame) -> pd.DataFrame:
    logging.info("Streaming diagnosis.csv for hypertension / diabetes flags...")
    windows: dict[str, list[tuple[float, float, str]]] = {}
    for row in cohort.itertuples(index=False):
        adm = row.admission_time if row.admission_time is not None else -np.inf
        windows.setdefault(row.subject_id, []).append((adm, row.anstart_time, row.op_id))

    htn = {op_id: 0 for op_id in cohort["op_id"]}
    dm = {op_id: 0 for op_id in cohort["op_id"]}

    with open(DX_CSV, encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            subject_id = row["subject_id"]
            if subject_id not in windows:
                continue
            chart_time = to_float(row["chart_time"])
            if chart_time is None:
                continue
            code = row["icd10_cm"].strip().upper()
            is_htn = code.startswith(HTN_PREFIXES)
            is_dm = code.startswith(DM_PREFIXES)
            if not (is_htn or is_dm):
                continue
            for adm, anstart, op_id in windows[subject_id]:
                if adm <= chart_time <= anstart:
                    if is_htn:
                        htn[op_id] = 1
                    if is_dm:
                        dm[op_id] = 1

    cohort["preop_htn"] = cohort["op_id"].map(htn).astype(int)
    cohort["preop_dm"] = cohort["op_id"].map(dm).astype(int)
    return cohort


def enrich_with_labs(cohort: pd.DataFrame) -> pd.DataFrame:
    logging.info("Streaming labs.csv for preoperative Hb/Cr/Alb...")
    windows: dict[str, list[tuple[float, float, str]]] = {}
    for row in cohort.itertuples(index=False):
        adm = row.admission_time if row.admission_time is not None else -np.inf
        windows.setdefault(row.subject_id, []).append((adm, row.anstart_time, row.op_id))

    best_time: dict[str, dict[str, float]] = {op_id: {} for op_id in cohort["op_id"]}
    best_val: dict[str, dict[str, float]] = {op_id: {} for op_id in cohort["op_id"]}

    with open(LAB_CSV, encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            subject_id = row["subject_id"]
            if subject_id not in windows:
                continue
            item = row["item_name"].strip()
            if item not in LAB_ITEM_MAP:
                continue
            chart_time = to_float(row["chart_time"])
            val = to_float(row["value"])
            if chart_time is None or val is None:
                continue
            out_col = LAB_ITEM_MAP[item]
            for adm, anstart, op_id in windows[subject_id]:
                if adm <= chart_time <= anstart:
                    prev_t = best_time[op_id].get(out_col, -np.inf)
                    if chart_time >= prev_t:
                        best_time[op_id][out_col] = chart_time
                        best_val[op_id][out_col] = val

    for out_col in LAB_ITEM_MAP.values():
        cohort[out_col] = cohort["op_id"].map(lambda op: best_val.get(op, {}).get(out_col, np.nan))
    return cohort


def enrich_with_simple_vitals(cohort: pd.DataFrame) -> pd.DataFrame:
    logging.info("Streaming vitals.csv for simple intraoperative features...")
    target_ops = set(cohort["op_id"].tolist())
    stats = {
        op_id: {"map_n": 0, "map_sum": 0.0, "map_sumsq": 0.0, "map_lt65": 0, "hr_n": 0, "hr_sum": 0.0}
        for op_id in target_ops
    }

    with open(VITALS_CSV, encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            op_id = row["op_id"]
            if op_id not in target_ops:
                continue
            item = row["item_name"]
            if item not in VITAL_SIGNAL_MAP:
                continue
            val = to_float(row["value"])
            if val is None:
                continue
            if item == "art_mbp":
                if 20 <= val <= 300:
                    stats[op_id]["map_n"] += 1
                    stats[op_id]["map_sum"] += val
                    stats[op_id]["map_sumsq"] += val * val
                    stats[op_id]["map_lt65"] += int(val < 65)
            elif item == "hr":
                if 20 <= val <= 250:
                    stats[op_id]["hr_n"] += 1
                    stats[op_id]["hr_sum"] += val

    def mean_map(op_id: str) -> float:
        n = stats[op_id]["map_n"]
        return stats[op_id]["map_sum"] / n if n else np.nan

    def map_sd(op_id: str) -> float:
        n = stats[op_id]["map_n"]
        if not n:
            return np.nan
        mean = stats[op_id]["map_sum"] / n
        var = max(stats[op_id]["map_sumsq"] / n - mean * mean, 0.0)
        return float(np.sqrt(var))

    def pct_lt65(op_id: str) -> float:
        n = stats[op_id]["map_n"]
        return 100.0 * stats[op_id]["map_lt65"] / n if n else np.nan

    def mean_hr(op_id: str) -> float:
        n = stats[op_id]["hr_n"]
        return stats[op_id]["hr_sum"] / n if n else np.nan

    cohort["mean_map"] = cohort["op_id"].map(mean_map)
    cohort["map_sd"] = cohort["op_id"].map(map_sd)
    cohort["pct_lt65"] = cohort["op_id"].map(pct_lt65)
    cohort["mean_hr"] = cohort["op_id"].map(mean_hr)
    return cohort


def main() -> None:
    log_path = init_log("step25_inspire_pseudo_external")
    logging.info("=== Step 25: INSPIRE pseudo-external validation ===")

    dev_base, dev_simple = build_dev_training_sets()

    cohort = build_pseudo_external_core()
    cohort = enrich_with_diagnosis(cohort)
    cohort = enrich_with_labs(cohort)
    cohort = enrich_with_simple_vitals(cohort)

    simple_ready = cohort.dropna(subset=["mean_map", "map_sd", "pct_lt65", "mean_hr"]).copy()
    logging.info(
        "Pseudo-external cohort with simple intraop features: %d operations, ICU events=%d (%.2f%%)",
        len(simple_ready),
        int(simple_ready["icu"].sum()),
        100.0 * float(simple_ready["icu"].mean()),
    )

    baseline_metrics, baseline_pred = fit_and_score(dev_base, cohort.copy(), BASELINE_COLS)
    expanded_metrics, expanded_pred = fit_and_score(dev_base, cohort.copy(), EXPANDED_COLS)
    simple_metrics, simple_pred = fit_and_score(dev_simple, simple_ready.copy(), SIMPLE_COLS)

    expanded_complete = cohort.dropna(subset=["preop_hb", "preop_cr", "preop_alb"]).copy()
    baseline_on_simple_subset, _ = fit_and_score(dev_base, simple_ready.copy(), BASELINE_COLS)
    expanded_on_simple_subset, _ = fit_and_score(dev_base, simple_ready.copy(), EXPANDED_COLS)
    baseline_on_expanded_complete, _ = fit_and_score(dev_base, expanded_complete.copy(), BASELINE_COLS)
    expanded_on_complete_case, _ = fit_and_score(dev_base, expanded_complete.copy(), EXPANDED_COLS)

    cohort["pred_baseline"] = baseline_pred
    cohort["pred_expanded"] = expanded_pred
    simple_ready["pred_simple"] = simple_pred
    export_cols = [
        "op_id",
        "subject_id",
        "hadm_id",
        "icu",
        "age",
        "sex_male",
        "bmi",
        "asa_3plus",
        "emop",
        "dept_general",
        "preop_htn",
        "preop_dm",
        "preop_hb",
        "preop_cr",
        "preop_alb",
        "mean_map",
        "map_sd",
        "pct_lt65",
        "mean_hr",
        "pred_baseline",
        "pred_expanded",
        "pred_simple",
    ]
    export = cohort.merge(
        simple_ready[["op_id", "mean_map", "map_sd", "pct_lt65", "mean_hr", "pred_simple"]],
        on="op_id",
        how="left",
        suffixes=("", "_y"),
    )
    export = export[export_cols]

    results = {
        "cohort_definition": {
            "adult": True,
            "general_anesthesia_only": True,
            "exclude_department": ["CTS"],
            "anesthesia_duration_min_ge": 60,
            "case_id_missing_only": True,
            "exclude_subjects_with_any_linked_vitaldb_operation": True,
        },
        "cohort_counts": {
            "pseudo_external_core_n": int(len(cohort)),
            "pseudo_external_core_events": int(cohort["icu"].sum()),
            "pseudo_external_core_event_rate": float(cohort["icu"].mean()),
            "simple_model_evaluable_n": int(len(simple_ready)),
            "simple_model_evaluable_events": int(simple_ready["icu"].sum()),
            "simple_model_evaluable_event_rate": float(simple_ready["icu"].mean()),
        },
        "models": {
            "baseline_clinical": baseline_metrics,
            "expanded_clinical": expanded_metrics,
            "vasopressor_free_simple_intraoperative": simple_metrics,
        },
        "same_subset_comparisons": {
            "simple_evaluable_subset": {
                "n": int(len(simple_ready)),
                "events": int(simple_ready["icu"].sum()),
                "event_rate": float(simple_ready["icu"].mean()),
                "baseline_clinical": baseline_on_simple_subset,
                "expanded_clinical": expanded_on_simple_subset,
                "vasopressor_free_simple_intraoperative": simple_metrics,
            },
            "expanded_complete_case_subset": {
                "n": int(len(expanded_complete)),
                "events": int(expanded_complete["icu"].sum()),
                "event_rate": float(expanded_complete["icu"].mean()),
                "baseline_clinical": baseline_on_expanded_complete,
                "expanded_clinical": expanded_on_complete_case,
            },
        },
        "limitations": [
            "INSPIRE intraoperative vitals are 5-minute sampled rather than 1-minute sampled.",
            "This is a pseudo-external same-system validation, not a true multi-center external validation.",
            "Hypertension and diabetes are reconstructed from ICD-10 diagnosis prefixes within the admission-to-anesthesia window.",
            "Preoperative laboratory values are defined as the latest measurement between admission_time and anesthesia start.",
        ],
    }

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out_json = safe_path(OUT_DIR / "step25_inspire_pseudo_external.json")
    out_csv = safe_path(OUT_DIR / "step25_inspire_pseudo_external_cohort.csv")
    with open(out_json, "w") as f:
        json.dump(results, f, indent=2)
    export.to_csv(out_csv, index=False)

    logging.info("Baseline clinical AUROC: %.3f", baseline_metrics["auroc"])
    logging.info("Expanded clinical AUROC: %.3f", expanded_metrics["auroc"])
    logging.info("Simple intraoperative AUROC: %.3f", simple_metrics["auroc"])
    logging.info("Saved results -> %s", out_json)
    logging.info("Saved cohort -> %s", out_csv)
    logging.info("Log -> %s", log_path)


if __name__ == "__main__":
    main()
