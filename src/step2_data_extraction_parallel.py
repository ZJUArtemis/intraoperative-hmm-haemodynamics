#!/home/lxk/anaconda3/envs/ana/bin/python
# -*- coding: utf-8 -*-
"""
Script: step2_data_extraction_parallel.py | Topic: 8 | Purpose: Parallel extraction of vital signs (4 workers)
"""
import os, sys, json, logging, gc
from datetime import datetime
from pathlib import Path
from multiprocessing import Pool, cpu_count
import numpy as np
import pandas as pd
import vitaldb

# === PATH SAFETY ===
RAW_DATA = Path("/home/lxk/vitaldb/physionet.org")
WORK = Path("/home/lxk/vitaldb/analysis/topic8_frailty_state")

def safe_path(p):
    assert not str(Path(p).resolve()).startswith(str(RAW_DATA.resolve()))
    return Path(p)

def init_log(out_dir, name):
    ts = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    lf = Path(out_dir) / "logs" / f"{ts}_{name}.log"
    lf.parent.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
        handlers=[logging.FileHandler(lf), logging.StreamHandler()])
    return lf

VITAL_DIR = Path("/home/lxk/vitaldb/physionet.org/files/vitaldb/1.0.0/vital_files")
TRACK_NAMES = ['Solar8000/ART_MBP', 'Solar8000/HR', 'Solar8000/ART_SBP',
               'Solar8000/ART_DBP', 'Solar8000/SPO2']

def extract_case(caseid):
    """Extract 1-minute resolution vital signs for a single case. Must be top-level for multiprocessing."""
    try:
        fpath = str(VITAL_DIR / f"{caseid:04d}.vital")
        vf = vitaldb.VitalFile(fpath, track_names=TRACK_NAMES)

        track_map = {
            'MAP': 'Solar8000/ART_MBP',
            'HR':  'Solar8000/HR',
            'SBP': 'Solar8000/ART_SBP',
            'DBP': 'Solar8000/ART_DBP',
            'SPO2': 'Solar8000/SPO2',
        }
        data = {}
        for name, track in track_map.items():
            if track not in vf.trks:
                continue
            # interval=60 means 1-minute resolution (seconds unit)
            result = vf.get_samples(track, 60)
            # get_samples returns (list_of_arrays, list_of_names)
            if result is not None and len(result[0]) > 0 and result[0][0] is not None:
                arr = result[0][0]
                if len(arr) > 0:
                    data[name] = arr

        if len(data) < 3:   # need at least MAP, HR, SBP
            return None

        min_len = min(len(v) for v in data.values())
        if min_len < 60:    # require >= 60 minutes
            return None

        for k in data:
            data[k] = data[k][:min_len]

        df = pd.DataFrame(data)
        df['caseid'] = caseid
        df['time_min'] = np.arange(len(df))
        return df

    except Exception:
        return None


def main():
    log_file = init_log(WORK / "outputs", "step2_data_extraction_parallel")
    logging.info("Starting PARALLEL data extraction")

    eligible_path = WORK / "outputs" / "metrics" / "eligible_caseids.csv"
    case_ids = pd.read_csv(eligible_path)['caseid'].tolist()
    logging.info(f"Total eligible cases: {len(case_ids)}")

    output_dir = safe_path(WORK / "outputs" / "data")
    output_dir.mkdir(parents=True, exist_ok=True)

    N_WORKERS = 6
    CHUNK = 100   # save incrementally every 100 cases

    logging.info(f"Using {N_WORKERS} workers, chunk size {CHUNK}")

    all_results = []
    success = 0
    fail = 0

    with Pool(processes=N_WORKERS) as pool:
        for chunk_start in range(0, len(case_ids), CHUNK):
            chunk = case_ids[chunk_start:chunk_start + CHUNK]
            logging.info(f"Processing cases {chunk_start}-{chunk_start+len(chunk)-1} / {len(case_ids)}...")

            results = pool.map(extract_case, chunk)

            chunk_dfs = [r for r in results if r is not None]
            success += len(chunk_dfs)
            fail += len(chunk) - len(chunk_dfs)

            if chunk_dfs:
                all_results.extend(chunk_dfs)

            # Incremental save every chunk
            if all_results:
                combined = pd.concat(all_results, ignore_index=True)
                combined.to_parquet(output_dir / "vital_signs_1min.parquet", index=False)
                logging.info(f"  Saved {len(combined)} rows so far (success={success}, fail={fail})")

            gc.collect()

    logging.info(f"\n=== EXTRACTION COMPLETE ===")
    logging.info(f"Success: {success}, Failed: {fail}, Total rows: {len(pd.concat(all_results)) if all_results else 0}")
    logging.info(f"Output: {output_dir / 'vital_signs_1min.parquet'}")

if __name__ == "__main__":
    main()
