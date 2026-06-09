#!/home/lxk/anaconda3/envs/ana/bin/python
# -*- coding: utf-8 -*-
"""
Script: step23_v2_fixed.py  |  Topic: 8  |  Purpose: MIMIC-IV external validation (v2)
=========================================================================================

Path-A Fix vs step23 v1
-----------------------
Root cause of v1 failure: MIMIC chartevents is NURSE-CHARTED (~1 obs per 30 min), not
continuous waveform. v1 expanded each stay to a 720-minute grid and filled with
interpolate(limit=30), making MAP_cv_5min ≈ 0 for all stays (interpolated flat line).
Result: Volatile state never activated (pct_volatile median = 0%).

v2 fixes:
  1. Work with REAL OBSERVATIONS ONLY — no 720-minute grid expansion.
  2. MAP_cv_5min computed on 5 consecutive real observations (~2.5 h window at 30-min
     cadence) rather than on 5 consecutive interpolated minutes. This is an observation-
     indexed rolling CV, conceptually equivalent to a "multi-hour MAP variability index".
  3. Dual-track analysis:
       Primary (3-feature):  MAP + HR + PP only — these are unambiguous at hourly
                             resolution and the HMM can cleanly discriminate Lower-
                             pressure vs other states. MAP_cv_5min set to scaler mean
                             (zero-centred after scaling) so it contributes no
                             information to state assignment.
       Secondary (4-feature): all 4 features including obs-based MAP_cv_5min.
                              Explicitly labelled "multi-hour variability proxy".
  4. Short gaps filled with limit=3 min (not 30) to bridge brief chartevents gaps,
     then observations extracted from the filled-but-short-gap series.
  5. Minimum 20 REAL (non-interpolated) joint MAP+HR observations (≈10 h at 30-min
     cadence) — same as v1 to preserve sample size.
  6. Bootstrap n=500 (was 300) for tighter CIs.
  7. Transparent metadata: observation cadence, time-scale caveat documented in output.

Clinical context of MIMIC cohort:
  - Surgical ICU stays (SICU, TSICU, MICU/SICU, Neuro SICU)
  - First 12 hours of ICU admission
  - Outcomes: prolonged ICU stay (≥2 days), in-hospital mortality
  - This is a TRANSPORTABILITY experiment, not a one-to-one replication.
    VitalDB: intraoperative (OR suite, continuous waveform).
    MIMIC:   postoperative (ICU, nurse-charted hourly).

Outputs:
  - outputs/metrics/step23_v2_external_validation.json
  - outputs/metrics/step23_v2_external_validation_cohort.csv
  - outputs/figures/step23_v2_state_distributions.png
  - outputs/logs/<timestamp>_step23_v2_fixed.log
"""
from __future__ import annotations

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
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

warnings.filterwarnings("ignore")

# ── Paths ──────────────────────────────────────────────────────────────────────
RAW_DATA = Path("/home/lxk/vitaldb/physionet.org")
WORK     = Path("/home/lxk/vitaldb/analysis/topic8_frailty_state")
MIMIC    = Path("/home/lxk/vitaldb/mimic/data/physionet.org/files/mimiciv/3.1")

assert not str(WORK.resolve()).startswith(str(RAW_DATA.resolve())), "FATAL: write to RAW_DATA!"

# ── Constants ──────────────────────────────────────────────────────────────────
SURG_SERVICES = {"SURG","ORTHO","NSURG","TRAUM","GYN","GU","TSURG","PSURG","ENT","DENT","EYE"}
CAREUNITS = {
    "Surgical Intensive Care Unit (SICU)",
    "Trauma SICU (TSICU)",
    "Medical/Surgical Intensive Care Unit (MICU/SICU)",
    "Neuro Surgical Intensive Care Unit (Neuro SICU)",
}
ITEM_MAP = {
    220045: "HR",
    220050: "SBP", 225309: "SBP",
    220051: "DBP", 225310: "DBP",
    220052: "MAP", 225312: "MAP",
}
ITEMIDS  = set(ITEM_MAP)
FEATURES_4 = ["MAP", "HR", "PP", "MAP_cv_5min"]
FEATURES_3 = ["MAP", "HR", "PP"]
ARTIFACT_RULES = {"MAP": (20, 300), "HR": (20, 250), "PP": (5, 200), "MAP_cv_5min": (0, 5)}

# v2 tuning parameters
MIN_REAL_OBS      = 20    # minimum real MAP+HR joint observations
SHORT_GAP_FILL    = 3     # interpolate limit (minutes) for short gaps
ROLLING_K         = 5     # rolling window size in observations (not minutes)
ROLLING_MIN_PER   = 3     # rolling min_periods
WINDOW_HOURS      = 12    # first N hours of ICU stay
N_BOOT            = 500   # bootstrap iterations for CI


# ── Logging ────────────────────────────────────────────────────────────────────
def init_log(name: str) -> Path:
    ts = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    lp = WORK / "outputs" / "logs" / f"{ts}_{name}.log"
    lp.parent.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
        handlers=[logging.FileHandler(lp), logging.StreamHandler()],
        force=True,
    )
    return lp


# ── Cohort ─────────────────────────────────────────────────────────────────────
def build_candidate_cohort() -> pd.DataFrame:
    logging.info("Building surgery-related MIMIC ICU cohort...")
    svc = pd.read_csv(MIMIC / "hosp" / "services.csv.gz",
                      usecols=["hadm_id", "curr_service"])
    surg_hadm = set(svc.loc[svc["curr_service"].isin(SURG_SERVICES), "hadm_id"].astype(int))

    icu = pd.read_csv(
        MIMIC / "icu" / "icustays.csv.gz",
        usecols=["subject_id","hadm_id","stay_id","first_careunit","intime","outtime","los"],
        parse_dates=["intime","outtime"],
    )
    icu = icu[icu["hadm_id"].isin(surg_hadm) & icu["first_careunit"].isin(CAREUNITS)].copy()
    icu = icu.sort_values(["hadm_id","intime"]).drop_duplicates("hadm_id", keep="first")

    adm = pd.read_csv(
        MIMIC / "hosp" / "admissions.csv.gz",
        usecols=["subject_id","hadm_id","admission_type","hospital_expire_flag"],
    )
    pat = pd.read_csv(
        MIMIC / "hosp" / "patients.csv.gz",
        usecols=["subject_id","gender","anchor_age"],
    )
    cohort = icu.merge(adm, on=["subject_id","hadm_id"], how="left")\
                .merge(pat, on="subject_id", how="left")
    cohort["sex_male"]       = (cohort["gender"] == "M").astype(int)
    cohort["age"]            = pd.to_numeric(cohort["anchor_age"], errors="coerce")
    cohort["emergency_adm"]  = cohort["admission_type"].fillna("").str.contains(
        "EMERGENCY|URGENT|EW EMER", case=False, regex=True).astype(int)
    cohort["icu_los_days"]   = pd.to_numeric(cohort["los"], errors="coerce")
    cohort["icu_los_ge_2d"]  = (cohort["icu_los_days"] >= 2.0).astype(int)
    cohort["hospital_mortality"] = pd.to_numeric(
        cohort["hospital_expire_flag"], errors="coerce").fillna(0).astype(int)
    logging.info("Candidate: %d stays (%d unique admissions)",
                 len(cohort), cohort["hadm_id"].nunique())
    logging.info("Careunit breakdown:\n%s", cohort["first_careunit"].value_counts().to_string())
    return cohort


# ── Charted vitals (reuse v1 cache if present) ─────────────────────────────────
def load_minute_cache(cohort: pd.DataFrame) -> pd.DataFrame:
    cache = WORK / "outputs" / "metrics" / "step23_mimic_minute_wide.parquet"
    if cache.exists():
        logging.info("Loading minute-level cache from %s", cache)
        return pd.read_parquet(cache)

    logging.info("Streaming MIMIC chartevents (this takes ~5 min)...")
    stay_ids   = set(cohort["stay_id"].astype(int))
    intime_map = cohort.set_index("stay_id")["intime"].to_dict()
    chunks, n_in, n_keep = [], 0, 0

    for i, chunk in enumerate(pd.read_csv(
            MIMIC / "icu" / "chartevents.csv.gz",
            usecols=["stay_id","charttime","itemid","valuenum"],
            chunksize=1_000_000)):
        n_in += len(chunk)
        chunk = chunk[chunk["itemid"].isin(ITEMIDS)]
        if chunk.empty: continue
        chunk = chunk[chunk["stay_id"].isin(stay_ids)].copy()
        if chunk.empty: continue
        chunk["charttime"] = pd.to_datetime(chunk["charttime"], errors="coerce")
        chunk["intime"]    = chunk["stay_id"].map(intime_map)
        delta_h = (chunk["charttime"] - chunk["intime"]).dt.total_seconds() / 3600
        chunk = chunk[(delta_h >= 0) & (delta_h < WINDOW_HOURS)].copy()
        if chunk.empty: continue
        chunk["minute"] = chunk["charttime"].dt.floor("min")
        chunk["signal"] = chunk["itemid"].map(ITEM_MAP)
        chunk = (chunk.groupby(["stay_id","minute","signal"], as_index=False)["valuenum"]
                 .median().rename(columns={"valuenum":"value"}))
        n_keep += len(chunk)
        chunks.append(chunk)
        if (i+1) % 50 == 0:
            logging.info("Scanned %d chunks; kept %d rows", i+1, n_keep)

    long_df = pd.concat(chunks, ignore_index=True)
    long_df = long_df.groupby(["stay_id","minute","signal"], as_index=False)["value"].median()
    wide = (long_df.pivot_table(index=["stay_id","minute"], columns="signal",
                                values="value", aggfunc="median").reset_index())
    cache.parent.mkdir(parents=True, exist_ok=True)
    wide.to_parquet(cache, index=False)
    logging.info("Cached %d rows → %s", len(wide), cache)
    return wide


# ── Per-stay feature computation (v2 — observation-indexed) ───────────────────
def extract_obs_features(obs: pd.DataFrame) -> pd.DataFrame:
    """
    obs: DataFrame with columns [MAP, HR, SBP, DBP], indexed by elapsed_min.
         Contains only real observations (not interpolated fill).
    Returns: DataFrame with [MAP, HR, PP, MAP_cv_5min] on the same observation index.
    """
    feats = pd.DataFrame(index=obs.index)
    feats["MAP"] = obs["MAP"].clip(*ARTIFACT_RULES["MAP"])
    feats["HR"]  = obs["HR"].clip(*ARTIFACT_RULES["HR"])
    feats["PP"]  = (obs["SBP"] - obs["DBP"]).clip(*ARTIFACT_RULES["PP"])

    # Observation-indexed rolling CV (5 consecutive observations, not 5 minutes)
    roll_std  = feats["MAP"].rolling(ROLLING_K, min_periods=ROLLING_MIN_PER).std()
    roll_mean = feats["MAP"].rolling(ROLLING_K, min_periods=ROLLING_MIN_PER).mean()
    feats["MAP_cv_5min"] = (roll_std / roll_mean.replace(0, np.nan)).clip(0, 5)
    return feats


def process_stay(sub: pd.DataFrame, intime_floor, model, scaler,
                 volatile_id: int, lower_id: int, stable_id: int,
                 cv_mean_fill: float) -> dict | None:
    """Process one ICU stay → return feature dict or None if excluded."""
    sub = sub.sort_values("minute").copy()
    if pd.isna(intime_floor):
        return None

    sub["elapsed_min"] = ((sub["minute"] - intime_floor).dt.total_seconds() / 60
                          ).round().astype(int)
    sub = sub[(sub["elapsed_min"] >= 0) & (sub["elapsed_min"] < WINDOW_HOURS * 60)]
    if sub.empty:
        return None
    sub = sub.drop_duplicates("elapsed_min").set_index("elapsed_min")

    for col in ["MAP","HR","SBP","DBP"]:
        if col not in sub.columns:
            sub[col] = np.nan

    # ── Step 1: Identify real observations (both MAP and HR present) ───────────
    real_mask = sub["MAP"].notna() & sub["HR"].notna()
    n_real = int(real_mask.sum())
    if n_real < MIN_REAL_OBS:
        return None  # too sparse

    # Mean inter-observation interval (minutes)
    real_idx = sub.index[real_mask].to_numpy()
    mean_gap_min = float(np.diff(real_idx).mean()) if len(real_idx) > 1 else np.nan

    # ── Step 2: Short-gap fill (limit=3 min) for SBP/DBP only ─────────────────
    # We fill short gaps to recover PP, but compute MAP_cv on real obs only.
    full_idx = np.arange(0, WINDOW_HOURS * 60)
    sub_full = sub.reindex(full_idx)
    sub_full[["SBP","DBP"]] = sub_full[["SBP","DBP"]].interpolate(
        method="linear", limit=SHORT_GAP_FILL)

    # ── Step 3: Extract feature rows at real-MAP-HR observation timestamps ─────
    real_obs = sub_full.loc[real_idx].copy()
    # Fill any remaining SBP/DBP NaN with row-median of adjacent obs
    real_obs[["SBP","DBP"]] = real_obs[["SBP","DBP"]].interpolate(
        method="linear", limit=4, limit_direction="both")

    feats = extract_obs_features(real_obs)

    # Keep rows where all 3 core features are present
    core_valid = feats[FEATURES_3].notna().all(axis=1)
    feats = feats[core_valid]
    if len(feats) < MIN_REAL_OBS:
        return None

    # ── Step 4a: 3-feature HMM (primary) ──────────────────────────────────────
    # Set MAP_cv_5min to scaler mean so it contributes zero after standardisation
    feats_3f = feats.copy()
    feats_3f["MAP_cv_5min"] = cv_mean_fill  # scaler mean → scaled to 0

    X_3f = feats_3f[FEATURES_4].dropna().values.astype(np.float32)
    if len(X_3f) < 5:
        return None
    states_3f = model.predict(scaler.transform(X_3f))

    # ── Step 4b: 4-feature HMM (secondary / sensitivity) ─────────────────────
    feats_4f = feats.copy()
    X_4f = feats_4f[FEATURES_4].dropna().values.astype(np.float32)
    states_4f_valid = len(X_4f) >= 5
    if states_4f_valid:
        states_4f = model.predict(scaler.transform(X_4f))
    else:
        states_4f = states_3f  # fallback to 3f

    # ── Step 5: Summarise ─────────────────────────────────────────────────────
    def summ(states, vt, lt):
        n = len(states)
        transitions = int(np.sum(np.diff(states) != 0)) if n > 1 else 0
        # max streak volatile
        cur = best = 0
        for s in states:
            cur = cur + 1 if s == vt else 0
            best = max(best, cur)
        return {
            "pct_volatile"      : float((states == vt).mean() * 100),
            "pct_lower"         : float((states == lt).mean() * 100),
            "pct_stable"        : float((states == ({0,1,2}-{vt,lt}).pop()).mean() * 100),
            "transition_rate_hr": float(transitions / (n / 60.0)) if n > 1 else 0.0,
            "max_streak_pct_v"  : float(best / n * 100),
        }

    row_3f = summ(states_3f, volatile_id, lower_id)
    row_4f = summ(states_4f, volatile_id, lower_id)

    # Mean feature values (over real observations)
    mean_map   = float(feats["MAP"].mean())
    mean_hr    = float(feats["HR"].mean())
    mean_pp    = float(feats["PP"].dropna().mean())
    mean_cv5   = float(feats["MAP_cv_5min"].dropna().mean())
    sd_map     = float(feats["MAP"].std())

    return {
        # identifiers
        "n_real_obs"       : n_real,
        "n_hmm_3f"         : len(X_3f),
        "n_hmm_4f"         : len(X_4f) if states_4f_valid else len(X_3f),
        "mean_gap_min"      : mean_gap_min,
        # 3-feature (primary)
        "pct_volatile_3f"  : row_3f["pct_volatile"],
        "pct_lower_3f"     : row_3f["pct_lower"],
        "pct_stable_3f"    : row_3f["pct_stable"],
        "trans_rate_3f"    : row_3f["transition_rate_hr"],
        "max_streak_3f"    : row_3f["max_streak_pct_v"],
        # 4-feature (secondary)
        "pct_volatile_4f"  : row_4f["pct_volatile"],
        "pct_lower_4f"     : row_4f["pct_lower"],
        "pct_stable_4f"    : row_4f["pct_stable"],
        "trans_rate_4f"    : row_4f["transition_rate_hr"],
        "max_streak_4f"    : row_4f["max_streak_pct_v"],
        # vitals summary
        "mean_MAP"         : mean_map,
        "mean_HR"          : mean_hr,
        "mean_PP"          : mean_pp,
        "mean_MAP_cv_obs"  : mean_cv5,
        "sd_MAP"           : sd_map,
    }


def build_external_dataset(cohort: pd.DataFrame, minute_wide: pd.DataFrame,
                           model, scaler, volatile_id, lower_id, stable_id,
                           cv_mean_fill: float) -> pd.DataFrame:
    logging.info("Processing %d candidate stays (v2 observation-based)...", len(cohort))
    minute_wide["minute"] = pd.to_datetime(minute_wide["minute"])
    intime_map = cohort.set_index("stay_id")["intime"].dt.floor("min").to_dict()

    records = []
    skipped_sparse = 0
    stay_ids_in_cache = set(minute_wide["stay_id"].unique())
    candidate_ids = set(cohort["stay_id"].astype(int))

    for stay_id, sub in minute_wide[minute_wide["stay_id"].isin(candidate_ids)]\
                                   .groupby("stay_id", sort=False):
        row = process_stay(sub, intime_map.get(stay_id), model, scaler,
                           volatile_id, lower_id, stable_id, cv_mean_fill)
        if row is None:
            skipped_sparse += 1
            continue
        row["stay_id"] = int(stay_id)
        records.append(row)

    logging.info("Usable stays: %d  |  Excluded (sparse): %d",
                 len(records), skipped_sparse)
    return pd.DataFrame(records)


# ── Bootstrap logistic regression ─────────────────────────────────────────────
def bootstrap_or(df: pd.DataFrame, outcome: str, exposure: str,
                 covars: list[str], seed: int = 42, n_boot: int = N_BOOT) -> dict:
    cols = covars + [exposure]
    x = df[cols].fillna(df[cols].median(numeric_only=True)).copy()
    y = df[outcome].astype(int).values

    # Standardise continuous vars
    for col in ["age", exposure]:
        if col in x.columns:
            mu, sd = x[col].mean(), x[col].std()
            x[col] = 0.0 if (pd.isna(sd) or sd == 0) else (x[col] - mu) / sd

    lr = LogisticRegression(max_iter=5000, penalty="l2", C=1.0, solver="lbfgs")
    lr.fit(x, y)
    idx_exp = list(x.columns).index(exposure)
    point_or = float(np.exp(lr.coef_[0][idx_exp]))
    pred = lr.predict_proba(x)[:, 1]

    rng = np.random.RandomState(seed)
    boots = []
    for _ in range(n_boot):
        bi = rng.choice(len(x), len(x), replace=True)
        xb, yb = x.iloc[bi].copy(), y[bi]
        if len(np.unique(yb)) < 2:
            continue
        lrb = LogisticRegression(max_iter=5000, penalty="l2", C=1.0, solver="lbfgs")
        lrb.fit(xb, yb)
        boots.append(float(np.exp(lrb.coef_[0][idx_exp])))

    boots = np.array(boots) if boots else np.array([point_or])
    return {
        "n"        : int(len(x)),
        "or"       : point_or,
        "ci_lo"    : float(np.percentile(boots, 2.5)),
        "ci_hi"    : float(np.percentile(boots, 97.5)),
        "mean_pred": float(pred.mean()),
        "n_events" : int(y.sum()),
    }


# ── Figure: state distribution comparison ─────────────────────────────────────
def plot_state_distributions(df: pd.DataFrame, state_ref: dict,
                             volatile_id: int, lower_id: int, stable_id: int,
                             out_path: Path):
    """Compare MIMIC state distributions vs VitalDB reference means."""
    fig, axes = plt.subplots(1, 3, figsize=(13, 4))

    metrics = [
        ("pct_volatile_3f",  "% Volatile state (3-feature)", "steelblue"),
        ("pct_lower_3f",     "% Lower-pressure state (3-feature)", "darkorange"),
        ("mean_MAP_cv_obs",  "MAP CV (obs-indexed, 5-obs window)", "seagreen"),
    ]
    vdb_ref = {
        "pct_volatile_3f" : 0.0,   # will note VitalDB Volatile burden separately
        "pct_lower_3f"    : 0.0,
        "mean_MAP_cv_obs" : state_ref["Stable"]["MAP_cv_5min"],
    }

    for ax, (col, title, color) in zip(axes, metrics):
        vals = df[col].dropna()
        ax.hist(vals, bins=40, color=color, alpha=0.7, edgecolor="none")
        ax.axvline(vals.median(), color="red", lw=1.5, label=f"Median {vals.median():.2f}")
        ax.set_title(title, fontsize=9)
        ax.set_xlabel(col, fontsize=8)
        ax.set_ylabel("Stays", fontsize=8)
        ax.legend(fontsize=7)
        ax.tick_params(labelsize=7)

    fig.suptitle(
        f"MIMIC-IV External Validation (v2)  |  n={len(df)} surgical-ICU stays\n"
        f"VitalDB HMM (frozen, 3-feature assignment)",
        fontsize=9, y=1.01,
    )
    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    logging.info("Saved figure → %s", out_path)


# ── Main ───────────────────────────────────────────────────────────────────────
def main():
    init_log("step23_v2_fixed")
    logging.info("=== Step23 v2: MIMIC-IV External Validation (observation-based) ===")

    # Load frozen VitalDB model
    logging.info("Loading frozen VitalDB HMM + scaler...")
    model  = joblib.load(WORK / "models" / "hmm_K3.pkl")
    scaler = joblib.load(WORK / "models" / "scaler.pkl")

    means_orig  = scaler.inverse_transform(model.means_)
    volatile_id = int(np.argmax(means_orig[:, 3]))   # highest MAP_cv_5min
    lower_id    = int(np.argmin(means_orig[:, 0]))   # lowest MAP
    if lower_id == volatile_id:
        order = np.argsort(means_orig[:, 0])
        lower_id = int(order[1] if order[0] == volatile_id else order[0])
    stable_id   = int(({0,1,2} - {volatile_id, lower_id}).pop())

    logging.info("State mapping: Stable=%d, Lower-pressure=%d, Volatile=%d",
                 stable_id, lower_id, volatile_id)

    state_ref = {
        "Stable"        : dict(zip(FEATURES_4, means_orig[stable_id])),
        "Lower-pressure": dict(zip(FEATURES_4, means_orig[lower_id])),
        "Volatile"      : dict(zip(FEATURES_4, means_orig[volatile_id])),
    }

    # MAP_cv_5min scaler mean — used to "zero out" the 4th feature in 3-feature mode
    cv_mean_fill = float(scaler.mean_[3])
    logging.info("MAP_cv_5min scaler mean (used for 3-feature fill) = %.5f", cv_mean_fill)

    # Build cohort
    cohort      = build_candidate_cohort()
    minute_wide = load_minute_cache(cohort)

    # Per-stay processing (v2)
    ext = build_external_dataset(cohort, minute_wide, model, scaler,
                                 volatile_id, lower_id, stable_id, cv_mean_fill)

    df = cohort.merge(ext, on="stay_id", how="inner")
    logging.info("Final merged cohort: %d stays", len(df))

    if df.empty:
        raise RuntimeError("No usable stays after v2 filters.")

    # Descriptives: mean gap, obs count
    logging.info("Observation cadence: median gap = %.1f min (IQR %.1f–%.1f)",
                 df["mean_gap_min"].median(),
                 df["mean_gap_min"].quantile(0.25),
                 df["mean_gap_min"].quantile(0.75))
    logging.info("Real obs per stay:  median = %.0f (IQR %.0f–%.0f)",
                 df["n_real_obs"].median(),
                 df["n_real_obs"].quantile(0.25),
                 df["n_real_obs"].quantile(0.75))
    logging.info("pct_volatile_3f:   median = %.1f%% (IQR %.1f–%.1f%%)",
                 df["pct_volatile_3f"].median(),
                 df["pct_volatile_3f"].quantile(0.25),
                 df["pct_volatile_3f"].quantile(0.75))
    logging.info("pct_lower_3f:      median = %.1f%% (IQR %.1f–%.1f%%)",
                 df["pct_lower_3f"].median(),
                 df["pct_lower_3f"].quantile(0.25),
                 df["pct_lower_3f"].quantile(0.75))

    # Care unit dummies
    df["first_careunit_TSICU"]    = (df["first_careunit"] == "Trauma SICU (TSICU)").astype(int)
    df["first_careunit_MICU_SICU"]= (df["first_careunit"] == "Medical/Surgical Intensive Care Unit (MICU/SICU)").astype(int)
    df["first_careunit_Neuro_SICU"]=(df["first_careunit"] == "Neuro Surgical Intensive Care Unit (Neuro SICU)").astype(int)
    covars = ["age","sex_male","emergency_adm",
              "first_careunit_TSICU","first_careunit_MICU_SICU","first_careunit_Neuro_SICU"]

    # Association analysis — 3-feature primary
    logging.info("=== Associations: 3-feature primary ===")
    res_icu_v3f   = bootstrap_or(df, "icu_los_ge_2d",    "pct_volatile_3f", covars)
    res_icu_l3f   = bootstrap_or(df, "icu_los_ge_2d",    "pct_lower_3f",    covars)
    res_mort_v3f  = bootstrap_or(df, "hospital_mortality","pct_volatile_3f", covars)
    res_mort_l3f  = bootstrap_or(df, "hospital_mortality","pct_lower_3f",    covars)

    for name, r in [("ICU≥2d ~ pct_volatile_3f", res_icu_v3f),
                    ("ICU≥2d ~ pct_lower_3f",    res_icu_l3f),
                    ("Mortality ~ pct_volatile_3f", res_mort_v3f),
                    ("Mortality ~ pct_lower_3f",    res_mort_l3f)]:
        logging.info("  %-36s OR=%.3f (95%%CI %.3f–%.3f)  events=%d",
                     name, r["or"], r["ci_lo"], r["ci_hi"], r["n_events"])

    # Association analysis — 4-feature secondary
    logging.info("=== Associations: 4-feature secondary (obs-based MAP_cv) ===")
    res_icu_v4f   = bootstrap_or(df, "icu_los_ge_2d",    "pct_volatile_4f", covars)
    res_mort_v4f  = bootstrap_or(df, "hospital_mortality","pct_volatile_4f", covars)
    res_icu_cv    = bootstrap_or(df, "icu_los_ge_2d",    "mean_MAP_cv_obs", covars)
    res_mort_cv   = bootstrap_or(df, "hospital_mortality","mean_MAP_cv_obs", covars)

    for name, r in [("ICU≥2d ~ pct_volatile_4f",   res_icu_v4f),
                    ("Mortality ~ pct_volatile_4f",  res_mort_v4f),
                    ("ICU≥2d ~ mean_MAP_cv_obs",     res_icu_cv),
                    ("Mortality ~ mean_MAP_cv_obs",   res_mort_cv)]:
        logging.info("  %-36s OR=%.3f (95%%CI %.3f–%.3f)  events=%d",
                     name, r["or"], r["ci_lo"], r["ci_hi"], r["n_events"])

    # Plot
    fig_path = WORK / "outputs" / "figures" / "step23_v2_state_distributions.png"
    plot_state_distributions(df, state_ref, volatile_id, lower_id, stable_id, fig_path)

    # Build output JSON
    out = {
        "version": "v2",
        "description": (
            "MIMIC-IV external transportability experiment (v2). "
            "Key fix: features computed on real nurse-charted observations "
            f"(median cadence ~{df['mean_gap_min'].median():.0f} min), "
            "not on a 720-min interpolated grid. "
            "Primary analysis uses 3 features (MAP, HR, PP); "
            "MAP_cv_5min zeroed to avoid misidentifying Volatile state "
            "from sparse data."
        ),
        "v1_root_cause": (
            "v1 expanded each stay to a 720-min grid and applied linear interpolation "
            "across gaps of ~30 min. The resulting MAP sequence was nearly flat, "
            "causing MAP_cv_5min ≈ 0 in 67% of stays and Volatile state never activated. "
            "This was an artefact of the interpolation design, not a true finding."
        ),
        "v2_method_notes": {
            "feature_basis"      : "real chartevents observations only (MAP+HR simultaneously present)",
            "MAP_cv_computation" : f"{ROLLING_K}-observation rolling CV (obs-indexed, not time-indexed)",
            "short_gap_fill"     : f"{SHORT_GAP_FILL} min interpolation for SBP/DBP only",
            "primary_features"   : "MAP, HR, PP (MAP_cv_5min set to scaler mean → no contribution)",
            "secondary_features" : "MAP, HR, PP, MAP_cv_obs (multi-hour variability proxy)",
            "min_real_obs"       : MIN_REAL_OBS,
            "n_boot"             : N_BOOT,
            "time_scale_caveat"  : (
                f"VitalDB MAP_cv_5min: 5-min window from continuous waveform (1-min resolution). "
                f"MIMIC MAP_cv_obs: {ROLLING_K}-obs window from nurse-charted data "
                f"(median cadence {df['mean_gap_min'].median():.0f} min ≈ "
                f"{df['mean_gap_min'].median() * ROLLING_K / 60:.1f} h). "
                "These measure variability at different time scales."
            ),
        },
        "cohort_definition": {
            "source"           : "MIMIC-IV v3.1 hosp+icu",
            "surgical_services": sorted(SURG_SERVICES),
            "careunits"        : sorted(CAREUNITS),
            "window_hours"     : WINDOW_HOURS,
            "min_real_obs"     : MIN_REAL_OBS,
            "outcomes"         : ["icu_los_ge_2d", "hospital_mortality"],
        },
        "n_candidate_stays": int(len(cohort)),
        "n_usable_stays"   : int(len(df)),
        "n_excluded_sparse": int(len(cohort)) - int(len(df)),
        "pct_usable"       : float(len(df) / len(cohort) * 100),
        "careunit_breakdown": df["first_careunit"].value_counts().to_dict(),
        "outcome_rates": {
            "icu_los_ge_2d"     : float(df["icu_los_ge_2d"].mean()),
            "hospital_mortality": float(df["hospital_mortality"].mean()),
        },
        "observation_quality": {
            "median_real_obs_per_stay" : float(df["n_real_obs"].median()),
            "iqr_real_obs"             : [float(df["n_real_obs"].quantile(0.25)),
                                          float(df["n_real_obs"].quantile(0.75))],
            "median_gap_min"           : float(df["mean_gap_min"].median()),
            "iqr_gap_min"              : [float(df["mean_gap_min"].quantile(0.25)),
                                          float(df["mean_gap_min"].quantile(0.75))],
        },
        "hmm_feature_summary": {
            "3f_pct_volatile_median"   : float(df["pct_volatile_3f"].median()),
            "3f_pct_volatile_iqr"      : [float(df["pct_volatile_3f"].quantile(0.25)),
                                           float(df["pct_volatile_3f"].quantile(0.75))],
            "3f_pct_lower_median"      : float(df["pct_lower_3f"].median()),
            "3f_pct_lower_iqr"         : [float(df["pct_lower_3f"].quantile(0.25)),
                                           float(df["pct_lower_3f"].quantile(0.75))],
            "3f_pct_volatile_zero_frac": float((df["pct_volatile_3f"] == 0).mean()),
            "4f_pct_volatile_median"   : float(df["pct_volatile_4f"].median()),
            "4f_pct_volatile_zero_frac": float((df["pct_volatile_4f"] == 0).mean()),
            "mean_MAP_cv_obs_median"   : float(df["mean_MAP_cv_obs"].median()),
        },
        "associations": {
            "primary_3feature": {
                "prolonged_icu_stay_hmm_volatile"    : res_icu_v3f,
                "prolonged_icu_stay_hmm_lower"       : res_icu_l3f,
                "hospital_mortality_hmm_volatile"    : res_mort_v3f,
                "hospital_mortality_hmm_lower"       : res_mort_l3f,
            },
            "secondary_4feature": {
                "prolonged_icu_stay_hmm_volatile_4f" : res_icu_v4f,
                "hospital_mortality_hmm_volatile_4f" : res_mort_v4f,
                "prolonged_icu_stay_map_cv_obs"      : res_icu_cv,
                "hospital_mortality_map_cv_obs"      : res_mort_cv,
            },
        },
        "state_reference_vitaldb": {k: {f: float(v) for f, v in vals.items()}
                                    for k, vals in state_ref.items()},
    }

    out_dir = WORK / "outputs" / "metrics"
    out_dir.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_dir / "step23_v2_external_validation_cohort.csv", index=False)
    with open(out_dir / "step23_v2_external_validation.json", "w") as fh:
        json.dump(out, fh, indent=2)

    logging.info("Saved → step23_v2_external_validation.json + _cohort.csv")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
