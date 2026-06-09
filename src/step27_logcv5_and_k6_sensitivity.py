#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Small additional robustness analyses for the v16 submission package.

Outputs
-------
1) A compact K=6 descriptive summary plus a descriptive ridge-adjusted
   association for the highest-MAP-CV5 state.
2) A log-MAP-CV5 sensitivity analysis in which the primary K=3 Gaussian HMM
   is re-fitted after replacing MAP-CV5 with log1p(MAP-CV5), followed by a
   ridge-adjusted association model using the manuscript's primary HMM
   covariate set.
"""

from __future__ import annotations

import json
import logging
import sys
from datetime import datetime
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from hmmlearn import hmm
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler


WORK = Path("/home/lxk/vitaldb/analysis/topic8_frailty_state")
OUT_DIR = WORK / "outputs" / "metrics"
LOG_DIR = WORK / "outputs" / "logs"
MODELS_DIR = WORK / "models"

LOG_DIR.mkdir(parents=True, exist_ok=True)
ts = datetime.now().strftime("%Y%m%d_%H%M%S")
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[
        logging.FileHandler(LOG_DIR / f"step27_{ts}.log"),
        logging.StreamHandler(sys.stdout),
    ],
)
log = logging.getLogger(__name__)

FEATS = ["MAP", "HR", "PP", "MAP_cv_5min"]
PREOP = ["age", "sex_male", "bmi", "asa_3plus", "emop"]
PRIMARY_HMM_FEATS = ["pct_volatile", "transition_rate_hr", "v_mid", "h_mid"]
PRIMARY_MODEL_FEATS = PREOP + PRIMARY_HMM_FEATS


def clean_signals(sub: pd.DataFrame) -> pd.DataFrame:
    sub = sub.copy()
    sub["MAP"] = sub["MAP"].clip(20, 300)
    sub["HR"] = sub["HR"].clip(20, 250)
    sub["PP"] = sub["PP"].clip(5, 200)
    sub["MAP_cv_5min"] = sub["MAP_cv_5min"].clip(0, 5)
    sub[FEATS] = sub[FEATS].interpolate(method="linear", limit=5)
    return sub.dropna(subset=FEATS)


def load_base_data():
    feat_df = pd.read_parquet(WORK / "outputs" / "features" / "features_1min.parquet")
    clin = pd.read_csv(WORK / "outputs" / "metrics" / "eligible_cases_with_info.csv")
    with open(WORK / "outputs" / "metrics" / "train_test_split.json") as f:
        split = json.load(f)

    clin["icu_label"] = (clin["icu_days"].fillna(0) > 0).astype(int)
    clin["sex_male"] = (clin["sex"] == "M").astype(int)
    clin["asa_3plus"] = (pd.to_numeric(clin["asa"], errors="coerce").fillna(0) >= 3).astype(int)
    clin["emop"] = pd.to_numeric(clin["emop"], errors="coerce").fillna(0).astype(int)
    clin["age"] = pd.to_numeric(clin["age"], errors="coerce")
    clin["bmi"] = pd.to_numeric(clin["bmi"], errors="coerce")
    return feat_df, clin, split


def build_train_matrix(feat_df: pd.DataFrame, train_ids: set[int], log_cv: bool):
    seqs = []
    lengths = []
    valid_ids = []
    for cid in train_ids:
        sub = feat_df.loc[feat_df["caseid"] == cid, ["caseid", "time_min"] + FEATS].sort_values("time_min")
        sub = clean_signals(sub[FEATS])
        if len(sub) < 30:
            continue
        arr = sub.values.astype(np.float32)
        if log_cv:
            arr[:, 3] = np.log1p(arr[:, 3])
        seqs.append(arr)
        lengths.append(len(arr))
        valid_ids.append(int(cid))
    x = np.vstack(seqs)
    scaler = StandardScaler().fit(x)
    return scaler.transform(x), lengths, scaler, valid_ids


def fit_best_hmm(x_train: np.ndarray, lengths: list[int], k: int = 3, n_seeds: int = 3, n_iter: int = 100):
    best = None
    best_ll = -np.inf
    for seed in range(n_seeds):
        model = hmm.GaussianHMM(
            n_components=k,
            covariance_type="full",
            n_iter=n_iter,
            tol=1e-4,
            random_state=seed,
            init_params="stmc",
        )
        model.fit(x_train, lengths)
        ll = model.score(x_train, lengths)
        if ll > best_ll:
            best = model
            best_ll = ll
    return best, float(best_ll)


def decode_case_features(feat_df: pd.DataFrame, caseids: list[int], model, scaler, log_cv: bool):
    rows = []
    for cid in caseids:
        sub = feat_df.loc[feat_df["caseid"] == cid, ["caseid", "time_min"] + FEATS].sort_values("time_min")
        sub = clean_signals(sub[FEATS])
        if len(sub) < 10:
            continue
        arr = sub.values.astype(np.float32)
        if log_cv:
            arr[:, 3] = np.log1p(arr[:, 3])
        states = model.predict(scaler.transform(arr))
        means_scaled = scaler.inverse_transform(model.means_)
        means_orig = means_scaled.copy()
        if log_cv:
            means_orig[:, 3] = np.expm1(means_orig[:, 3])
        volatile_id = int(np.argmax(means_orig[:, 3]))
        low_id = int(np.argmin(means_orig[:, 0]))
        if low_id == volatile_id:
            ordered = np.argsort(means_orig[:, 0])
            low_id = int(ordered[1] if ordered[0] == volatile_id else ordered[0])

        n = len(states)
        early_end = max(1, int(n * 0.2))
        mid_end = max(early_end + 1, int(n * 0.8))
        mid_states = states[early_end:mid_end]
        rows.append(
            {
                "caseid": int(cid),
                "pct_volatile": float((states == volatile_id).mean() * 100.0),
                "transition_rate_hr": float((np.diff(states) != 0).sum() / (n / 60.0)),
                "v_mid": float((mid_states == volatile_id).mean() * 100.0),
                "h_mid": float((mid_states == low_id).mean() * 100.0),
            }
        )
    return pd.DataFrame(rows)


def ridge_or_bootstrap(train_df: pd.DataFrame, feat_name: str, n_boot: int = 200, c: float = 1.0):
    med = train_df[PRIMARY_MODEL_FEATS].median()
    x = train_df[PRIMARY_MODEL_FEATS].fillna(med).values
    y = train_df["icu_label"].values.astype(int)
    scaler = StandardScaler().fit(x)
    xs = scaler.transform(x)
    lr = LogisticRegression(max_iter=5000, solver="lbfgs", C=c)
    lr.fit(xs, y)
    j = PRIMARY_MODEL_FEATS.index(feat_name)
    coef = float(lr.coef_[0][j])
    rng = np.random.default_rng(42)
    boots = []
    for _ in range(n_boot):
        idx = rng.integers(0, len(y), len(y))
        if len(np.unique(y[idx])) < 2:
            continue
        xb = xs[idx]
        yb = y[idx]
        lrb = LogisticRegression(max_iter=5000, solver="lbfgs", C=c)
        lrb.fit(xb, yb)
        boots.append(float(lrb.coef_[0][j]))
    arr = np.array(boots, dtype=float)
    return {
        "OR": float(np.exp(coef)),
        "CI_lo": float(np.exp(np.percentile(arr, 2.5))),
        "CI_hi": float(np.exp(np.percentile(arr, 97.5))),
        "n_boot": int(len(arr)),
    }


def k6_summary(feat_df: pd.DataFrame, clin: pd.DataFrame, split: dict):
    scaler = joblib.load(MODELS_DIR / "scaler.pkl")
    model = joblib.load(MODELS_DIR / "hmm_K6.pkl")
    means = scaler.inverse_transform(model.means_)
    ordered = np.argsort(means[:, 3])[::-1]
    states = []
    for rank, idx in enumerate(ordered, start=1):
        states.append(
            {
                "rank_by_map_cv5": rank,
                "state_id": int(idx),
                "MAP": float(means[idx, 0]),
                "HR": float(means[idx, 1]),
                "PP": float(means[idx, 2]),
                "MAP_CV5": float(means[idx, 3]),
                "self_transition": float(model.transmat_[idx, idx]),
            }
        )

    feats_df = decode_case_features(feat_df, clin["caseid"].tolist(), model, scaler, log_cv=False)
    train_df = clin.merge(feats_df, on="caseid", how="inner")
    train_df = train_df[train_df["caseid"].isin(set(split["train_ids"]))].copy()
    assoc = ridge_or_bootstrap(train_df, "pct_volatile", n_boot=200, c=1.0)
    return {"states": states, "descriptive_assoc_highest_cv5_state": assoc}


def logcv5_sensitivity(feat_df: pd.DataFrame, clin: pd.DataFrame, split: dict):
    train_ids = set(split["train_ids"])
    x_train, lengths, scaler, _ = build_train_matrix(feat_df, train_ids, log_cv=True)
    model, best_ll = fit_best_hmm(x_train, lengths, k=3, n_seeds=3, n_iter=100)
    means = scaler.inverse_transform(model.means_)
    means_orig = means.copy()
    means_orig[:, 3] = np.expm1(means_orig[:, 3])

    feats_df = decode_case_features(feat_df, clin["caseid"].tolist(), model, scaler, log_cv=True)
    train_df = clin.merge(feats_df, on="caseid", how="inner")
    train_df = train_df[train_df["caseid"].isin(train_ids)].copy()
    assoc = ridge_or_bootstrap(train_df, "pct_volatile", n_boot=200, c=1.0)
    return {
        "best_loglik": best_ll,
        "state_means_original_scale": [
            {
                "state_id": int(i),
                "MAP": float(means_orig[i, 0]),
                "HR": float(means_orig[i, 1]),
                "PP": float(means_orig[i, 2]),
                "MAP_CV5": float(means_orig[i, 3]),
                "self_transition": float(model.transmat_[i, i]),
            }
            for i in range(model.n_components)
        ],
        "descriptive_assoc_pct_volatile": assoc,
    }


def main():
    log.info("Loading base data")
    feat_df, clin, split = load_base_data()

    log.info("Computing K=6 descriptive summary")
    k6 = k6_summary(feat_df, clin, split)
    log.info("Computing log-MAP-CV5 sensitivity")
    logcv = logcv5_sensitivity(feat_df, clin, split)

    out = {"k6_summary": k6, "log_mapcv5_sensitivity": logcv}
    out_path = OUT_DIR / "step27_logcv5_and_k6_sensitivity.json"
    with open(out_path, "w") as f:
        json.dump(out, f, indent=2)
    log.info("Saved %s", out_path)


if __name__ == "__main__":
    main()
