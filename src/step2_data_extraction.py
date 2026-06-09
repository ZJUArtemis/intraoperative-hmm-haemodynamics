#!/home/lxk/anaconda3/envs/ana/bin/python
# -*- coding: utf-8 -*-
"""
Script: step2_data_extraction.py | Topic: 8 | Purpose: Extract time-series data for eligible cases
"""
import os, sys, json, logging, gc
from datetime import datetime
from pathlib import Path
import numpy as np
import pandas as pd
import vitaldb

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

def extract_case_data(caseid):
    """Extract 1-minute resolution vital signs for a single case"""
    try:
        vf = vitaldb.VitalFile(caseid)

        # Extract 1-minute resolution numeric data
        data = {}
        tracks = {
            'MAP': 'Solar8000/ART_MBP',
            'HR': 'Solar8000/HR',
            'SBP': 'Solar8000/ART_SBP',
            'DBP': 'Solar8000/ART_DBP',
            'SPO2': 'Solar8000/SPO2'
        }

        for name, track in tracks.items():
            vals = vf.get_samples(track, 1/60)  # 1-minute interval
            if vals is not None and len(vals) > 0:
                data[name] = vals

        if not data:
            return None

        # Align to same length
        min_len = min(len(v) for v in data.values())
        for k in data:
            data[k] = data[k][:min_len]

        df = pd.DataFrame(data)
        df['caseid'] = caseid
        df['time_min'] = np.arange(len(df))

        return df

    except Exception as e:
        logging.warning(f"Case {caseid} extraction failed: {e}")
        return None

def main():
    log_file = init_log(WORK / "outputs", "step2_data_extraction")
    logging.info("Starting data extraction for eligible cases")

    # Load eligible case IDs
    eligible_path = WORK / "outputs" / "metrics" / "eligible_caseids.csv"
    eligible_df = pd.read_csv(eligible_path)
    case_ids = eligible_df['caseid'].tolist()
    logging.info(f"Loaded {len(case_ids)} eligible case IDs")

    # Output directory
    output_dir = safe_path(WORK / "outputs" / "data")
    output_dir.mkdir(parents=True, exist_ok=True)

    # Extract data for each case
    all_data = []
    success_count = 0
    fail_count = 0

    for idx, caseid in enumerate(case_ids):
        if idx % 100 == 0:
            logging.info(f"Processing {idx}/{len(case_ids)} cases...")
            gc.collect()

        df = extract_case_data(caseid)
        if df is not None and len(df) >= 60:  # At least 60 minutes
            all_data.append(df)
            success_count += 1
        else:
            fail_count += 1

    logging.info(f"Extraction complete: {success_count} success, {fail_count} failed")

    # Save to parquet
    if all_data:
        combined = pd.concat(all_data, ignore_index=True)
        output_path = output_dir / "vital_signs_1min.parquet"
        combined.to_parquet(output_path, index=False)
        logging.info(f"Saved {len(combined)} rows to {output_path}")

    logging.info(f"Data extraction completed. Log: {log_file}")

if __name__ == "__main__":
    main()
