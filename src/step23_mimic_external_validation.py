#!/home/lxk/anaconda3/envs/ana/bin/python
# -*- coding: utf-8 -*-
"""
Script: step23_mimic_external_validation.py
Purpose:
  Partial external validation / transportability experiment using local MIMIC-IV
  hosp + icu tables. This is not a one-to-one replication of the VitalDB
  intraoperative cohort; instead, it evaluates whether a VitalDB-trained 3-state
  HMM identifies a similar volatility phenotype in an external surgical ICU
  population with invasive arterial pressure monitoring.

Design:
  1. Build a surgery-related, non-cardiac ICU cohort from MIMIC-IV using
     hospital service lines and surgical ICU care units.
  2. Extract the first 12 hours of ICU charted invasive arterial BP + HR.
  3. Resample to 1-minute resolution and compute VitalDB-compatible HMM inputs:
       MAP, HR, PP, MAP_cv_5min
  4. Apply the frozen VitalDB-trained HMM/scaler.
  5. Derive case-level volatile-state burden summaries.
  6. Benchmark adjusted associations against two external proxy outcomes:
       - prolonged ICU stay >= 2 days
       - in-hospital mortality
     and compare the primary HMM exposure with a conventional non-latent
     variability metric (mean MAP_cv_5min).

Outputs:
  - outputs/metrics/step23_mimic_external_validation.json
  - outputs/metrics/step23_mimic_external_validation_cohort.csv
"""
from __future__ import annotations

import json
import logging
import warnings
from datetime import datetime
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

warnings.filterwarnings("ignore")

WORK = Path("/home/lxk/vitaldb/analysis/topic8_frailty_state")
MIMIC = Path("/home/lxk/vitaldb/mimic/data/physionet.org/files/mimiciv/3.1")

SURG_SERVICES = {"SURG", "ORTHO", "NSURG", "TRAUM", "GYN", "GU", "TSURG", "PSURG", "ENT", "DENT", "EYE"}
CAREUNITS = {
    "Surgical Intensive Care Unit (SICU)",
    "Trauma SICU (TSICU)",
    "Medical/Surgical Intensive Care Unit (MICU/SICU)",
    "Neuro Surgical Intensive Care Unit (Neuro SICU)",
}
ITEM_MAP = {
    220045: "HR",
    220050: "SBP",
    225309: "SBP",
    220051: "DBP",
    225310: "DBP",
    220052: "MAP",
    225312: "MAP",
}
ITEMIDS = set(ITEM_MAP)
FEATURES = ["MAP", "HR", "PP", "MAP_cv_5min"]
ARTIFACT_RULES = {"MAP": (20, 300), "HR": (20, 250), "PP": (5, 200), "MAP_cv_5min": (0, 5)}


def init_log(name: str) -> Path:
    ts = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    log_path = WORK / "outputs" / "logs" / f"{ts}_{name}.log"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
        handlers=[logging.FileHandler(log_path), logging.StreamHandler()],
    )
    return log_path


def build_candidate_cohort() -> pd.DataFrame:
    logging.info("Building surgery-related MIMIC ICU cohort...")
    svc = pd.read_csv(MIMIC / "hosp" / "services.csv.gz", usecols=["hadm_id", "curr_service"])
    surg_hadm = set(svc.loc[svc["curr_service"].isin(SURG_SERVICES), "hadm_id"].astype(int))

    icu = pd.read_csv(
        MIMIC / "icu" / "icustays.csv.gz",
        usecols=["subject_id", "hadm_id", "stay_id", "first_careunit", "intime", "outtime", "los"],
        parse_dates=["intime", "outtime"],
    )
    icu = icu[icu["hadm_id"].isin(surg_hadm) & icu["first_careunit"].isin(CAREUNITS)].copy()
    icu = icu.sort_values(["hadm_id", "intime"]).drop_duplicates("hadm_id", keep="first")

    adm = pd.read_csv(
        MIMIC / "hosp" / "admissions.csv.gz",
        usecols=["subject_id", "hadm_id", "admission_type", "hospital_expire_flag"],
    )
    pat = pd.read_csv(
        MIMIC / "hosp" / "patients.csv.gz",
        usecols=["subject_id", "gender", "anchor_age"],
    )

    cohort = icu.merge(adm, on=["subject_id", "hadm_id"], how="left").merge(pat, on="subject_id", how="left")
    cohort["sex_male"] = (cohort["gender"] == "M").astype(int)
    cohort["age"] = pd.to_numeric(cohort["anchor_age"], errors="coerce")
    cohort["emergency_adm"] = cohort["admission_type"].fillna("").str.contains(
        "EMERGENCY|URGENT|EW EMER", case=False, regex=True
    ).astype(int)
    cohort["icu_los_days"] = pd.to_numeric(cohort["los"], errors="coerce")
    cohort["icu_los_ge_2d"] = (cohort["icu_los_days"] >= 2.0).astype(int)
    cohort["hospital_mortality"] = pd.to_numeric(cohort["hospital_expire_flag"], errors="coerce").fillna(0).astype(int)

    logging.info("Candidate cohort: %d stays across %d admissions", len(cohort), cohort["hadm_id"].nunique())
    logging.info("Careunit breakdown:\n%s", cohort["first_careunit"].value_counts().to_string())
    return cohort


def extract_charted_vitals(candidate_stays: pd.DataFrame, hours: int = 12, chunksize: int = 1_000_000) -> pd.DataFrame:
    cache_path = WORK / "outputs" / "metrics" / "step23_mimic_minute_wide.parquet"
    if cache_path.exists():
        logging.info("Loading cached minute-level MIMIC vitals from %s", cache_path)
        return pd.read_parquet(cache_path)

    logging.info("Streaming MIMIC chartevents for candidate stays...")
    stay_ids = set(candidate_stays["stay_id"].astype(int))
    intime_map = candidate_stays.set_index("stay_id")["intime"].to_dict()
    chunks = []
    n_rows_in = 0
    n_rows_keep = 0

    usecols = ["stay_id", "charttime", "itemid", "valuenum"]
    for i, chunk in enumerate(pd.read_csv(MIMIC / "icu" / "chartevents.csv.gz", usecols=usecols, chunksize=chunksize)):
        n_rows_in += len(chunk)
        chunk = chunk[chunk["itemid"].isin(ITEMIDS)]
        if chunk.empty:
            continue
        chunk = chunk[chunk["stay_id"].isin(stay_ids)].copy()
        if chunk.empty:
            continue
        chunk["charttime"] = pd.to_datetime(chunk["charttime"], errors="coerce")
        chunk["intime"] = chunk["stay_id"].map(intime_map)
        delta_h = (chunk["charttime"] - chunk["intime"]).dt.total_seconds() / 3600.0
        chunk = chunk[(delta_h >= 0) & (delta_h < hours)].copy()
        if chunk.empty:
            continue
        chunk["minute"] = chunk["charttime"].dt.floor("min")
        chunk["signal"] = chunk["itemid"].map(ITEM_MAP)
        chunk = (
            chunk.groupby(["stay_id", "minute", "signal"], as_index=False)["valuenum"]
            .median()
            .rename(columns={"valuenum": "value"})
        )
        n_rows_keep += len(chunk)
        chunks.append(chunk)
        if (i + 1) % 50 == 0:
            logging.info("Scanned %d chunks; kept %d grouped rows so far", i + 1, n_rows_keep)

    if not chunks:
        raise RuntimeError("No MIMIC charted vitals found for the candidate cohort.")

    long_df = pd.concat(chunks, ignore_index=True)
    long_df = long_df.groupby(["stay_id", "minute", "signal"], as_index=False)["value"].median()
    wide = long_df.pivot_table(index=["stay_id", "minute"], columns="signal", values="value", aggfunc="median").reset_index()
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    wide.to_parquet(cache_path, index=False)
    logging.info("chartevents scanned rows=%d; grouped rows kept=%d; final minute rows=%d", n_rows_in, n_rows_keep, len(wide))
    logging.info("Cached minute-level MIMIC vitals to %s", cache_path)
    return wide


def compute_case_features(raw_case: pd.DataFrame) -> pd.DataFrame:
    feats = pd.DataFrame(index=raw_case.index)
    feats["MAP"] = raw_case["MAP"]
    feats["HR"] = raw_case["HR"]
    feats["PP"] = raw_case["SBP"] - raw_case["DBP"]
    roll_std = feats["MAP"].rolling(5, min_periods=1).std()
    roll_mean = feats["MAP"].rolling(5, min_periods=1).mean()
    feats["MAP_cv_5min"] = roll_std / roll_mean.replace(0, np.nan)
    return feats


def clean_feature_frame(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    for col, (lo, hi) in ARTIFACT_RULES.items():
        df[col] = df[col].clip(lo, hi)
    df[FEATURES] = df[FEATURES].interpolate(method="linear", limit=5)
    return df


def max_run(states: np.ndarray, state_id: int) -> int:
    cur = best = 0
    for s in states:
        if s == state_id:
            cur += 1
            best = max(best, cur)
        else:
            cur = 0
    return best


def summarize_states(states: np.ndarray, volatile_id: int, lower_id: int) -> dict:
    n = len(states)
    trans = int(np.sum(np.diff(states) != 0)) if n > 1 else 0
    return {
        "pct_volatile": float((states == volatile_id).mean() * 100.0),
        "pct_lower_pressure": float((states == lower_id).mean() * 100.0),
        "transition_rate_hr": float(trans / (n / 60.0)),
        "max_streak_pct": float(max_run(states, volatile_id) / n * 100.0),
    }


def build_external_dataset(candidate_stays: pd.DataFrame, minute_wide: pd.DataFrame, model, scaler_hmm, volatile_id: int, lower_id: int) -> pd.DataFrame:
    logging.info("Projecting frozen VitalDB HMM onto MIMIC minute-level traces...")
    records = []
    intime_floor = candidate_stays.set_index("stay_id")["intime"].dt.floor("min").to_dict()

    for stay_id, sub in minute_wide.groupby("stay_id", sort=False):
        sub = sub.sort_values("minute").copy()
        base_minute = intime_floor.get(stay_id)
        if pd.isna(base_minute):
            continue
        sub["time_min"] = ((sub["minute"] - base_minute).dt.total_seconds() / 60.0).round().astype(int)
        sub = sub[(sub["time_min"] >= 0) & (sub["time_min"] < 720)]
        if sub.empty:
            continue
        sub = sub.drop_duplicates("time_min").set_index("time_min")
        full = sub.reindex(np.arange(720))
        for col in ["MAP", "HR", "SBP", "DBP"]:
            if col not in full:
                full[col] = np.nan
        full["stay_id"] = stay_id
        full = full.reset_index().rename(columns={"index": "time_min"})

        observed_map = int(full["MAP"].notna().sum())
        observed_hr = int(full["HR"].notna().sum())
        observed_map_hr = int(min(observed_map, observed_hr))
        if observed_map_hr < 20:
            continue

        for col in ["MAP", "HR", "SBP", "DBP"]:
            full[col] = full[col].interpolate(method="linear", limit=30, limit_direction="both")
            full[col] = full[col].ffill(limit=30).bfill(limit=30)

        feats = compute_case_features(full)
        feats = clean_feature_frame(feats)
        X = feats[FEATURES].dropna()
        if len(X) < 60:
            continue

        states = model.predict(scaler_hmm.transform(X.values.astype(np.float32)))
        mimic_means = feats.loc[X.index, FEATURES].mean()
        row = summarize_states(states, volatile_id, lower_id)
        row.update(
            {
                "stay_id": int(stay_id),
                "n_minutes_raw_complete": observed_map_hr,
                "n_minutes_hmm": int(len(X)),
                "mean_MAP": float(mimic_means["MAP"]),
                "mean_HR": float(mimic_means["HR"]),
                "mean_PP": float(mimic_means["PP"]),
                "mean_MAP_cv_5min": float(mimic_means["MAP_cv_5min"]),
                "sd_MAP": float(feats.loc[X.index, "MAP"].std()),
            }
        )
        records.append(row)

    ext = pd.DataFrame(records)
    logging.info("Usable external-validation stays: %d", len(ext))
    return ext


def bootstrap_or(df: pd.DataFrame, outcome: str, exposure: str, covars: list[str], seed: int = 42, n_boot: int = 300) -> dict:
    cols = covars + [exposure]
    x = df[cols].copy()
    y = df[outcome].astype(int).values
    x = x.fillna(x.median(numeric_only=True))

    for col in [c for c in ["age", exposure] if c in x.columns]:
        mu = x[col].mean()
        sd = x[col].std()
        x[col] = 0.0 if pd.isna(sd) or sd == 0 else (x[col] - mu) / sd

    lr = LogisticRegression(max_iter=3000, penalty="l2", C=1.0, solver="lbfgs")
    lr.fit(x, y)
    coef_idx = list(x.columns).index(exposure)
    point_or = float(np.exp(lr.coef_[0][coef_idx]))
    pred = lr.predict_proba(x)[:, 1]

    rng = np.random.RandomState(seed)
    boots = []
    for _ in range(n_boot):
        idx = rng.choice(len(x), len(x), replace=True)
        xb = x.iloc[idx].copy()
        yb = y[idx]
        if len(np.unique(yb)) < 2:
            continue
        lrb = LogisticRegression(max_iter=3000, penalty="l2", C=1.0, solver="lbfgs")
        lrb.fit(xb, yb)
        boots.append(float(np.exp(lrb.coef_[0][coef_idx])))

    return {
        "n": int(len(x)),
        "or": point_or,
        "ci_lo": float(np.percentile(boots, 2.5)) if boots else float('nan'),
        "ci_hi": float(np.percentile(boots, 97.5)) if boots else float('nan'),
        "mean_pred": float(pred.mean()),
    }


def main():
    init_log("step23_mimic_external_validation")

    logging.info("Loading frozen VitalDB HMM...")
    model = joblib.load(WORK / "models" / "hmm_K3.pkl")
    scaler_hmm = joblib.load(WORK / "models" / "scaler.pkl")
    means_orig = scaler_hmm.inverse_transform(model.means_)
    volatile_id = int(np.argmax(means_orig[:, 3]))
    lower_id = int(np.argmin(means_orig[:, 0]))
    if lower_id == volatile_id:
        order = np.argsort(means_orig[:, 0])
        lower_id = int(order[1] if order[0] == volatile_id else order[0])
    stable_id = int(({0, 1, 2} - {volatile_id, lower_id}).pop())
    logging.info(
        "State mapping from VitalDB HMM: Stable=%d, Lower-pressure=%d, Volatile=%d",
        stable_id, lower_id, volatile_id,
    )

    cohort = build_candidate_cohort()
    minute_wide = extract_charted_vitals(cohort, hours=12)
    ext = build_external_dataset(cohort, minute_wide, model, scaler_hmm, volatile_id, lower_id)
    df = cohort.merge(ext, on="stay_id", how="inner")

    if df.empty:
        raise RuntimeError("No usable MIMIC stays after monitoring completeness filters.")

    df["first_careunit_TSICU"] = (df["first_careunit"] == "Trauma SICU (TSICU)").astype(int)
    df["first_careunit_MICU_SICU"] = (df["first_careunit"] == "Medical/Surgical Intensive Care Unit (MICU/SICU)").astype(int)
    df["first_careunit_Neuro_SICU"] = (df["first_careunit"] == "Neuro Surgical Intensive Care Unit (Neuro SICU)").astype(int)
    covars = ["age", "sex_male", "emergency_adm", "first_careunit_TSICU", "first_careunit_MICU_SICU", "first_careunit_Neuro_SICU"]

    prolonged_hmm = bootstrap_or(df, "icu_los_ge_2d", "pct_volatile", covars)
    prolonged_cv5 = bootstrap_or(df, "icu_los_ge_2d", "mean_MAP_cv_5min", covars)
    mortality_hmm = bootstrap_or(df, "hospital_mortality", "pct_volatile", covars)
    mortality_cv5 = bootstrap_or(df, "hospital_mortality", "mean_MAP_cv_5min", covars)

    out = {
        "description": "External transportability experiment using frozen VitalDB-trained HMM on MIMIC-IV surgical ICU early invasive monitoring",
        "cohort_definition": {
            "source": "MIMIC-IV v3.1 hosp+icu",
            "surgical_services": sorted(SURG_SERVICES),
            "careunits": sorted(CAREUNITS),
            "window_hours": 12,
            "minimum_complete_minutes": 60,
            "outcomes": ["icu_los_ge_2d", "hospital_mortality"],
        },
        "n_candidate_stays": int(len(cohort)),
        "n_usable_stays": int(len(df)),
        "careunit_breakdown_usable": df["first_careunit"].value_counts().to_dict(),
        "outcome_rates_usable": {
            "icu_los_ge_2d": float(df["icu_los_ge_2d"].mean()),
            "hospital_mortality": float(df["hospital_mortality"].mean()),
        },
        "monitoring_summary": {
            "median_minutes_raw_complete": float(df["n_minutes_raw_complete"].median()),
            "median_minutes_hmm": float(df["n_minutes_hmm"].median()),
        },
        "external_hmm_feature_summary": {
            "pct_volatile_median": float(df["pct_volatile"].median()),
            "pct_volatile_iqr": [float(df["pct_volatile"].quantile(0.25)), float(df["pct_volatile"].quantile(0.75))],
            "mean_MAP_cv_5min_median": float(df["mean_MAP_cv_5min"].median()),
        },
        "associations": {
            "prolonged_icu_stay_hmm": prolonged_hmm,
            "prolonged_icu_stay_mean_map_cv5": prolonged_cv5,
            "hospital_mortality_hmm": mortality_hmm,
            "hospital_mortality_mean_map_cv5": mortality_cv5,
        },
        "state_reference": {
            "Stable": {k: float(v) for k, v in zip(FEATURES, means_orig[stable_id])},
            "Lower-pressure": {k: float(v) for k, v in zip(FEATURES, means_orig[lower_id])},
            "Volatile": {k: float(v) for k, v in zip(FEATURES, means_orig[volatile_id])},
        },
    }

    out_dir = WORK / "outputs" / "metrics"
    out_dir.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_dir / "step23_mimic_external_validation_cohort.csv", index=False)
    with open(out_dir / "step23_mimic_external_validation.json", "w") as f:
        json.dump(out, f, indent=2)

    logging.info("Saved cohort CSV and JSON outputs.")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
