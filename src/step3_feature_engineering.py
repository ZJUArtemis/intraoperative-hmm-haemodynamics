#!/home/lxk/anaconda3/envs/ana/bin/python
# -*- coding: utf-8 -*-
"""
Script: step3_feature_engineering.py | Topic: 8 | Purpose: Compute hemodynamic & variability features for HMM input
"""
import os, sys, json, logging, gc
from datetime import datetime
from pathlib import Path
import numpy as np
import pandas as pd

# === PATH SAFETY ===
RAW_DATA = Path("/home/lxk/vitaldb/physionet.org")
WORK = Path("/home/lxk/vitaldb/analysis/topic8_frailty_state")

def safe_path(p):
    assert not str(Path(p).resolve()).startswith(str(RAW_DATA.resolve()))
    return Path(p)

# === LOGGING ===
def init_log(out_dir, name):
    ts = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    lf = Path(out_dir) / "logs" / f"{ts}_{name}.log"
    lf.parent.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
        handlers=[logging.FileHandler(lf), logging.StreamHandler()])
    return lf

def compute_features(df):
    """Given a dataframe for a single case (1‑min resolution), return a feature DataFrame.
    Expected columns: MAP, HR, SBP, DBP, SPO2, caseid, time_min
    """
    # Basic level features (already present)
    features = pd.DataFrame()
    features['MAP'] = df['MAP']
    features['HR'] = df['HR']
    features['PP'] = df['SBP'] - df['DBP']
    features['SI'] = df['HR'] / df['SBP']
    features['RPP'] = df['HR'] * df['SBP'] / 1000.0

    # 5‑minute rolling std and CV for MAP and HR
    window = 5
    for col in ['MAP', 'HR']:
        roll_std = df[col].rolling(window, min_periods=1).std()
        features[f'{col}_std_5min'] = roll_std
        roll_mean = df[col].rolling(window, min_periods=1).mean()
        features[f'{col}_cv_5min'] = roll_std / (roll_mean.replace(0, np.nan))

    # MAP trend (linear slope over 5‑min window)
    def rolling_slope(series, win):
        slopes = []
        x = np.arange(win)
        for i in range(len(series)):
            if i < win - 1:
                slopes.append(np.nan)
                continue
            y = series[i-win+1:i+1]
            if np.isnan(y).any():
                slopes.append(np.nan)
            else:
                # simple least squares slope
                a = np.polyfit(x, y, 1)[0]
                slopes.append(a)
        return pd.Series(slopes, index=series.index)

    features['MAP_trend_5min'] = rolling_slope(df['MAP'], window)

    # Delta features
    features['MAP_delta_1min'] = df['MAP'].diff()
    features['MAP_delta_5min'] = df['MAP'].diff(5)
    features['HR_delta_1min'] = df['HR'].diff()
    features['MAP_below_65_flag'] = (df['MAP'] < 65).astype(int)

    # Add caseid for later merging
    features['caseid'] = df['caseid']
    features['time_min'] = df['time_min']
    return features

def main():
    log_file = init_log(WORK / "outputs", "step3_feature_engineering")
    logging.info("Starting feature engineering for all eligible cases")

    # Load extracted raw vitals
    raw_path = WORK / "outputs" / "data" / "vital_signs_1min.parquet"
    if not raw_path.exists():
        logging.error(f"Raw data file not found: {raw_path}")
        sys.exit(1)
    raw_df = pd.read_parquet(raw_path)
    logging.info(f"Loaded raw data with {len(raw_df)} rows")

    # Process each case separately to keep memory low
    feature_list = []
    case_ids = raw_df['caseid'].unique()
    for idx, cid in enumerate(case_ids):
        if idx % 100 == 0:
            logging.info(f"Processing case {idx}/{len(case_ids)} (caseid={cid})")
            gc.collect()
        case_df = raw_df[raw_df['caseid'] == cid].sort_values('time_min')
        feats = compute_features(case_df)
        feature_list.append(feats)

    all_features = pd.concat(feature_list, ignore_index=True)
    out_dir = safe_path(WORK / "outputs" / "features")
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "features_1min.parquet"
    all_features.to_parquet(out_path, index=False)
    logging.info(f"Saved engineered features to {out_path} ({len(all_features)} rows)")
    logging.info("Feature engineering completed")

if __name__ == "__main__":
    main()
