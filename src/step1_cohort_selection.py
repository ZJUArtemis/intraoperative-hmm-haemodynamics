#!/home/lxk/anaconda3/envs/ana/bin/python
# -*- coding: utf-8 -*-
"""
Script: step1_cohort_selection.py | Topic: 8 | Purpose: Cohort selection for HMM frailty state analysis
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

# === MAIN ===
def main():
    log_file = init_log(WORK / "outputs", "step1_cohort_selection")
    logging.info("Starting cohort selection for Topic 8: Frailty State Identification")

    # Load all clinical data
    logging.info("Loading VitalDB clinical data...")
    # Load clinical data from local CSV (no login required)
    clinical_path = Path('/home/lxk/vitaldb/physionet.org/files/vitaldb/1.0.0/clinical_data.csv')
    cases = pd.read_csv(clinical_path)
    # Ensure numeric types
    for col in ['age', 'opstart', 'opend', 'icu_days']:
        cases[col] = pd.to_numeric(cases[col], errors='coerce')
    # Compute surgery duration in minutes
    cases['surgery_duration_min'] = (cases['opend'] - cases['opstart']) / 60.0
    logging.info(f"Total cases loaded from local CSV: {len(cases)}")

    exclusion_log = {}
    exclusion_log['total'] = len(cases)

    # Step 1: Age >= 18
    step1 = cases[cases['age'] >= 18].copy()
    exclusion_log['after_age_filter'] = len(step1)
    logging.info(f"After age >=18 filter: {len(step1)} cases")

    # Step 2: General anesthesia
    step2 = step1[step1['ane_type'].str.contains('General', na=False)].copy()
    exclusion_log['after_ga_filter'] = len(step2)
    logging.info(f"After general anesthesia filter: {len(step2)} cases")

    # Step 3: Exclude cardiac surgery
    step3 = step2[~step2['department'].str.contains('Cardiac|Thoracic', na=False, case=False)].copy()
    exclusion_log['after_cardiac_exclusion'] = len(step3)
    logging.info(f"After cardiac surgery exclusion: {len(step3)} cases")

    # Step 4: Surgery duration >= 60 min
    step4 = step3[step3['surgery_duration_min'] >= 60].copy()
    exclusion_log['after_duration_filter'] = len(step4)
    logging.info(f"After duration >=60min filter: {len(step4)} cases")

    # Step 5: Has outcome data (postop_icu or death_inhosp)
    step5 = step4[(step4['icu_days'].notna() & (step4['icu_days'] > 0)) | step4['death_inhosp'].notna()].copy()
    exclusion_log['after_outcome_filter'] = len(step5)
    logging.info(f"After outcome data filter: {len(step5)} cases")

    # Step 6: Check track availability using find_cases
    logging.info("Checking track availability (ABP, ECG, HR)...")

    # Find cases with required tracks
    abp_cases = set(vitaldb.find_cases(['Solar8000/ART_MBP']))
    ecg_cases = set(vitaldb.find_cases(['SNUADC/ECG_II']))
    hr_cases = set(vitaldb.find_cases(['Solar8000/HR']))

    # Cases with all three tracks
    cases_with_all_tracks = abp_cases & ecg_cases & hr_cases
    logging.info(f"Cases with ABP: {len(abp_cases)}")
    logging.info(f"Cases with ECG: {len(ecg_cases)}")
    logging.info(f"Cases with HR: {len(hr_cases)}")
    logging.info(f"Cases with all three: {len(cases_with_all_tracks)}")

    # Filter step5 to only include cases with all tracks
    eligible_ids = step5[step5['caseid'].isin(cases_with_all_tracks)]['caseid'].tolist()

    exclusion_log['after_track_check'] = len(eligible_ids)
    logging.info(f"Final eligible cases: {len(eligible_ids)}")

    # Save results
    output_dir = safe_path(WORK / "outputs" / "metrics")
    output_dir.mkdir(parents=True, exist_ok=True)

    # Save exclusion log
    with open(output_dir / "cohort_flowchart_numbers.json", 'w') as f:
        json.dump(exclusion_log, f, indent=2)
    logging.info(f"Saved exclusion log")

    # Save eligible case IDs with clinical info
    eligible_df = cases[cases['caseid'].isin(eligible_ids)].copy()
    eligible_df.to_csv(output_dir / "eligible_cases_with_info.csv", index=False)
    logging.info(f"Saved eligible cases with clinical info")

    # Also save just IDs
    pd.DataFrame({'caseid': eligible_ids}).to_csv(output_dir / "eligible_caseids.csv", index=False)

    # Print summary
    logging.info("\n=== COHORT SELECTION SUMMARY ===")
    logging.info(f"Total cases: {exclusion_log['total']}")
    logging.info(f"After age filter: {exclusion_log['after_age_filter']} "
                 f"(excluded: {exclusion_log['total'] - exclusion_log['after_age_filter']})")
    logging.info(f"After GA filter: {exclusion_log['after_ga_filter']} "
                 f"(excluded: {exclusion_log['after_age_filter'] - exclusion_log['after_ga_filter']})")
    logging.info(f"After cardiac exclusion: {exclusion_log['after_cardiac_exclusion']} "
                 f"(excluded: {exclusion_log['after_ga_filter'] - exclusion_log['after_cardiac_exclusion']})")
    logging.info(f"After duration filter: {exclusion_log['after_duration_filter']} "
                 f"(excluded: {exclusion_log['after_cardiac_exclusion'] - exclusion_log['after_duration_filter']})")
    logging.info(f"After outcome filter: {exclusion_log['after_outcome_filter']} "
                 f"(excluded: {exclusion_log['after_duration_filter'] - exclusion_log['after_outcome_filter']})")
    logging.info(f"Final eligible: {exclusion_log['after_track_check']} "
                 f"(excluded: {exclusion_log['after_outcome_filter'] - exclusion_log['after_track_check']})")
    logging.info("================================\n")

    logging.info(f"Cohort selection completed. Log saved to {log_file}")

if __name__ == "__main__":
    main()
