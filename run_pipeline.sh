#!/usr/bin/env bash
# End-to-end reproduction pipeline for the intraoperative HMM haemodynamic-state study.
# Runs the core steps in order on the VitalDB open dataset.
#
# Prerequisites:
#   1. pip install -r requirements.txt
#   2. Credentialed VitalDB access configured for the `vitaldb` API client
#      (https://physionet.org/content/vitaldb/1.0.0/).
#
# Usage:  bash run_pipeline.sh
set -euo pipefail

PY="${PYTHON:-python}"   # override with: PYTHON=/path/to/python bash run_pipeline.sh
cd "$(dirname "$0")/src"

echo "[1/7] Cohort selection";        "$PY" step1_cohort_selection.py
echo "[2/7] Data extraction";         "$PY" step2_data_extraction_parallel.py
echo "[3/7] Feature engineering";     "$PY" step3_feature_engineering.py
echo "[4/7] HMM fitting";             "$PY" step4_hmm_fitting.py
echo "[5/7] State decoding";          "$PY" step5_state_decoding.py
echo "[6/7] Clinical validation";     "$PY" step6_clinical_validation.py
echo "[7/7] Sensitivity analysis";    "$PY" step7_sensitivity_analysis.py

echo "Pipeline complete. See outputs/ for metrics and figures."
