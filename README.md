# Intraoperative HMM Haemodynamic States

Code accompanying the study:

> **A volatile intraoperative haemodynamic state identified by hidden Markov
> modelling is associated with postoperative ICU admission: an internal validation
> study.**

We fit three-state Gaussian hidden Markov models (HMMs) to one-minute-resolution
intraoperative mean arterial pressure, heart rate, pulse pressure, and short-window
MAP variability from non-cardiac surgeries in the [VitalDB](https://physionet.org/content/vitaldb/1.0.0/)
open dataset, and evaluate whether the proportion of operative time spent in a
"Volatile" latent state is associated with postoperative ICU admission.

## Data

This repository contains **code only**. No patient data are included. All analyses
use the publicly available VitalDB dataset, accessible to any credentialed user under
the PhysioNet Credentialed Health Data License:
<https://physionet.org/content/vitaldb/1.0.0/>. Access the data via the `vitaldb`
Python client (see `requirements.txt`).

The scripts resolve their own location (so they can be run from anywhere) and expect
any locally downloaded data under a relative `data/` directory at the repository root
(e.g. `data/physionet.org/...`). Adjust the `RAW_DATA` path near the top of a script
if your local layout differs. The `data/` directory is git-ignored and never
committed.

## Installation

```bash
python -m venv .venv && source .venv/bin/activate   # optional
pip install -r requirements.txt
```

Developed with Python 3.10 on an Anaconda environment; dependency versions are pinned
in `requirements.txt` to those used to produce the published results. Random seeds are
fixed throughout for reproducibility.

## Reproducing the main results

```bash
bash run_pipeline.sh
# or, to use a specific interpreter:
PYTHON=/path/to/python bash run_pipeline.sh
```

This runs the core pipeline end to end:

| Step | Script | Purpose |
|------|--------|---------|
| 1 | `src/step1_cohort_selection.py` | Apply inclusion/exclusion criteria; build the cohort |
| 2 | `src/step2_data_extraction_parallel.py` | Extract intraoperative waveforms/vitals from VitalDB |
| 3 | `src/step3_feature_engineering.py` | Compute MAP/HR/PP and MAP-CV5 features at 1-min resolution |
| 4 | `src/step4_hmm_fitting.py` | Fit the 3-state Gaussian HMM (Baum–Welch); K selection |
| 5 | `src/step5_state_decoding.py` | Viterbi decoding; per-case state-occupancy features |
| 6 | `src/step6_clinical_validation.py` | Associate Volatile-state time with ICU admission; modelling |
| 7 | `src/step7_sensitivity_analysis.py` | Primary sensitivity analyses |

## Repository layout

```
src/                 Analysis scripts (numbered by pipeline stage)
requirements.txt     Pinned Python dependencies
run_pipeline.sh      End-to-end reproduction driver (steps 1–7)
LICENSE              MIT
```

### Additional analysis scripts

The `src/` directory also contains the full set of scripts used during the study:
later-numbered `stepNN_*.py` files implement the extended sensitivity analyses,
bootstrap optimism correction, richer-baseline comparisons, and the
non-HMM comparator reported in the supporting information, and `regen_*.py` scripts
regenerate manuscript figures. Scripts referencing MIMIC-III/IV or INSPIRE
(`step23_*`–`step26_*`) are exploratory external/proxy analyses and are **not** part of
the internal-validation results in the main submission.

## Citation

If you use this code, please cite the associated publication (details to be added on
acceptance).

## License

Released under the [MIT License](LICENSE).
