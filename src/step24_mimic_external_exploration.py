#!/home/lxk/anaconda3/envs/ana/bin/python
# -*- coding: utf-8 -*-
"""
Script: step24_mimic_external_exploration.py
Purpose:
  Explore alternative MIMIC external-validation definitions on top of the cached
  step23 cohort. This script is intentionally diagnostic: it quantifies whether
  HMM-derived volatile burden can be strengthened by more focused cohort filters,
  and compares it directly against conventional MAP variability metrics.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

WORK = Path('/home/lxk/vitaldb/analysis/topic8_frailty_state')
MIMIC = Path('/home/lxk/vitaldb/mimic/data/physionet.org/files/mimiciv/3.1')

CARD_PAT = r'cabg|coronary artery bypass|valve|transplant|heart assist|aortic valve|mitral valve|tricuspid|pulmonary valve|cardiac pacemaker|defibrillator|endovascular replacement of aortic valve|open heart|extracorporeal circulation|coronary angioplasty|coronary stent'
COVARS = ['age', 'sex_male', 'emergency_adm', 'first_careunit_TSICU', 'first_careunit_MICU_SICU', 'first_careunit_Neuro_SICU']
OUTCOMES = ['hospital_mortality', 'icu_los_ge_2d']
EXPOSURES = ['pct_volatile', 'any_volatile', 'volatile_q4', 'mean_MAP_cv_5min', 'cv5_q4']


def fit_or(sub: pd.DataFrame, outcome: str, exposure: str):
    x = sub[COVARS + [exposure]].copy()
    y = sub[outcome].astype(int).values
    if len(sub) < 50 or len(np.unique(y)) < 2:
        return None
    x = x.fillna(x.median(numeric_only=True))
    for col in ['age'] + ([exposure] if x[exposure].nunique() > 2 else []):
        mu = x[col].mean()
        sd = x[col].std()
        x[col] = 0.0 if pd.isna(sd) or sd == 0 else (x[col] - mu) / sd
    lr = LogisticRegression(max_iter=3000, penalty='l2', C=1.0, solver='lbfgs').fit(x, y)
    coef = lr.coef_[0][list(x.columns).index(exposure)]
    return float(np.exp(coef))


def main():
    df = pd.read_csv(WORK / 'outputs' / 'metrics' / 'step23_mimic_external_validation_cohort.csv')

    proc = pd.read_csv(MIMIC / 'hosp' / 'procedures_icd.csv.gz', usecols=['hadm_id', 'icd_code', 'icd_version'])
    d_icd = pd.read_csv(MIMIC / 'hosp' / 'd_icd_procedures.csv.gz', usecols=['icd_code', 'icd_version', 'long_title'])
    proc = proc.merge(d_icd, on=['icd_code', 'icd_version'], how='left')
    cardiac_flag = (
        proc.assign(cardiacish=proc['long_title'].str.contains(CARD_PAT, case=False, na=False))
            .groupby('hadm_id', as_index=False)['cardiacish'].max()
    )
    df = df.merge(cardiac_flag, on='hadm_id', how='left')
    df['cardiacish'] = df['cardiacish'].fillna(False).astype(int)

    q75_vol = float(df['pct_volatile'].quantile(0.75))
    q75_cv5 = float(df['mean_MAP_cv_5min'].quantile(0.75))
    df['any_volatile'] = (df['pct_volatile'] > 0).astype(int)
    df['volatile_q4'] = (df['pct_volatile'] >= q75_vol).astype(int)
    df['cv5_q4'] = (df['mean_MAP_cv_5min'] >= q75_cv5).astype(int)
    df['same_day_admission'] = df['admission_type'].fillna('').str.contains('SAME DAY', case=False)

    filters = {
        'all_usable': np.ones(len(df), dtype=bool),
        'all_noncardiac': df['cardiacish'] == 0,
        'all_noncardiac_nonsameday': (df['cardiacish'] == 0) & (~df['same_day_admission']),
        'all_noncardiac_emergency': (df['cardiacish'] == 0) & (df['emergency_adm'] == 1),
        'all_noncardiac_highdens30': (df['cardiacish'] == 0) & (df['n_minutes_raw_complete'] >= 30),
        'all_noncardiac_nonsameday_highdens30': (df['cardiacish'] == 0) & (~df['same_day_admission']) & (df['n_minutes_raw_complete'] >= 30),
    }

    rows = []
    for filt_name, mask in filters.items():
        sub = df[mask].copy()
        for outcome in OUTCOMES:
            for exposure in EXPOSURES:
                rows.append({
                    'filter': filt_name,
                    'n': int(len(sub)),
                    'outcome': outcome,
                    'exposure': exposure,
                    'or': fit_or(sub, outcome, exposure),
                    'event_rate': float(sub[outcome].mean()) if len(sub) else np.nan,
                    'exposure_mean': float(sub[exposure].mean()) if len(sub) else np.nan,
                })

    res = pd.DataFrame(rows)
    out = {
        'description': 'MIMIC external-validation sweep across refined cohort definitions and exposure variants',
        'n_step23_usable': int(len(df)),
        'n_with_cardiacish_procedures': int(df['cardiacish'].sum()),
        'q75_pct_volatile': q75_vol,
        'q75_mean_map_cv5': q75_cv5,
        'filter_sizes': {k: int(v.sum()) if hasattr(v, 'sum') else int(np.sum(v)) for k, v in filters.items()},
        'results': rows,
    }

    out_dir = WORK / 'outputs' / 'metrics'
    res.to_csv(out_dir / 'step24_mimic_external_exploration.csv', index=False)
    with open(out_dir / 'step24_mimic_external_exploration.json', 'w') as f:
        json.dump(out, f, indent=2)
    print(json.dumps(out, indent=2))


if __name__ == '__main__':
    main()
