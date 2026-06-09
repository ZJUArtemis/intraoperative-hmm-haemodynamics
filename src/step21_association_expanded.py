#!/home/lxk/anaconda3/envs/ana/bin/python
# -*- coding: utf-8 -*-
"""
Expanded-adjustment and full-cohort descriptive association analyses for v15.

Parsimonious model:
  - exact replication of the manuscript's statsmodels full association model.
Expanded model:
  - ridge-stabilised logistic regression with bootstrap CIs, used because the
    richer covariate set introduces near-separation / Hessian singularity.
"""

import json
import logging
import sys
from datetime import datetime
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import statsmodels.api as sm
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler as SKScaler

WORK = Path('/home/lxk/vitaldb/analysis/topic8_frailty_state')
OUT_DIR = WORK / 'outputs' / 'metrics'
LOG_DIR = WORK / 'outputs' / 'logs'
LOG_DIR.mkdir(parents=True, exist_ok=True)

ts = datetime.now().strftime('%Y%m%d_%H%M%S')
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s [%(levelname)s] %(message)s',
    handlers=[
        logging.FileHandler(LOG_DIR / f'step21_{ts}.log'),
        logging.StreamHandler(sys.stdout),
    ],
)
log = logging.getLogger(__name__)


def extract_phase_features(feat_df, all_caseids, model, scaler_hmm, volatile_id, lowp_id):
    features = ['MAP', 'HR', 'PP', 'MAP_cv_5min']
    records = []
    for cid in all_caseids:
        sub = feat_df[feat_df['caseid'] == cid][features].copy()
        if len(sub) < 10:
            continue
        sub = sub.fillna(sub.mean()).fillna(0)
        x = scaler_hmm.transform(sub.values.astype(np.float32))
        states = model.predict(x)
        n = len(states)
        early_end = max(1, int(n * 0.2))
        mid_end = max(early_end + 1, int(n * 0.8))
        early_states = states[:early_end]
        mid_states = states[early_end:mid_end]
        late_states = states[mid_end:]

        def pct_state(arr, sid):
            return float((arr == sid).sum()) / len(arr) * 100.0 if len(arr) else 0.0

        v_early = pct_state(early_states, volatile_id)
        v_mid = pct_state(mid_states, volatile_id)
        v_late = pct_state(late_states, volatile_id)
        h_mid = pct_state(mid_states, lowp_id)
        records.append({
            'caseid': cid,
            'v_early': v_early,
            'v_mid': v_mid,
            'v_late': v_late,
            'v_trend': v_late - v_early,
            'h_mid': h_mid,
        })
    return pd.DataFrame(records)


def build_dataset():
    summ = pd.read_csv(WORK / 'outputs' / 'metrics' / 'state_summaries_K3_primary.csv')
    clin = pd.read_csv(WORK / 'outputs' / 'metrics' / 'eligible_cases_with_info.csv')
    feat_df = pd.read_parquet(WORK / 'outputs' / 'features' / 'features_1min.parquet')
    model_hmm = joblib.load(WORK / 'models' / 'hmm_K3.pkl')
    scaler_hmm = joblib.load(WORK / 'models' / 'scaler.pkl')

    means_orig = scaler_hmm.inverse_transform(model_hmm.means_)
    volatile_id = int(np.argmax(means_orig[:, 3]))
    lowp_id = int(np.argmin(means_orig[:, 0]))
    if lowp_id == volatile_id:
        s = np.argsort(means_orig[:, 0])
        lowp_id = int(s[1] if s[0] == volatile_id else s[0])

    clin['icu_label'] = (clin['icu_days'].fillna(0) > 0).astype(int)
    clin['sex_male'] = (clin['sex'] == 'M').astype(int)
    clin['asa_3plus'] = (pd.to_numeric(clin['asa'], errors='coerce').fillna(0) >= 3).astype(int)
    clin['emop'] = pd.to_numeric(clin['emop'], errors='coerce').fillna(0).astype(int)
    clin['bmi'] = pd.to_numeric(clin['bmi'], errors='coerce')
    clin['age'] = pd.to_numeric(clin['age'], errors='coerce')
    clin['preop_htn'] = clin['preop_htn'].fillna(0).astype(int)
    clin['preop_dm'] = clin['preop_dm'].fillna(0).astype(int)
    clin['dept_general'] = (clin['department'] == 'General surgery').astype(int)
    for c in ['preop_hb', 'preop_cr', 'preop_alb']:
        clin[c] = pd.to_numeric(clin[c], errors='coerce')

    summ['pct_volatile'] = summ['pct_frail']
    summ['transition_rate_hr'] = summ['n_transitions'] / (summ['n_timepoints'] / 60.0)
    summ['max_streak_pct'] = summ['max_frail_streak'] / summ['n_timepoints'] * 100.0
    summ['first_volatile_pct'] = summ['time_to_first_frail'] / summ['n_timepoints'] * 100.0
    summ['early_volatile'] = (summ['time_to_first_frail'] < summ['n_timepoints'] * 0.2).astype(int)

    phase_df = extract_phase_features(feat_df, summ['caseid'].tolist(), model_hmm, scaler_hmm, volatile_id, lowp_id)

    df = summ.merge(
        clin[['caseid', 'age', 'sex_male', 'bmi', 'asa_3plus', 'emop', 'icu_label',
              'preop_htn', 'preop_dm', 'dept_general', 'preop_hb', 'preop_cr', 'preop_alb']],
        on='caseid', how='inner'
    ).merge(phase_df, on='caseid', how='inner')
    return df


def fit_statsmodels_lr(df_, feats, y, medians):
    x_raw = df_[feats].copy()
    for f in feats:
        x_raw[f] = x_raw[f].fillna(medians[f])
    x_raw = x_raw.fillna(0)
    x_s = SKScaler().fit_transform(x_raw.values)
    x_sm = sm.add_constant(x_s)
    return sm.Logit(y, x_sm).fit(disp=0, maxiter=500, method='bfgs')


def extract_statsmodels_terms(result, feats, term_map):
    params = result.params
    pvals = result.pvalues
    ci = result.conf_int()
    out = {}
    for i, feat in enumerate(feats):
        if feat not in term_map:
            continue
        idx = i + 1
        out[feat] = {
            'label': term_map[feat],
            'OR': float(np.exp(params[idx])),
            'CI_lo': float(np.exp(ci[idx, 0])),
            'CI_hi': float(np.exp(ci[idx, 1])),
            'P': float(pvals[idx]),
            'method': 'statsmodels_logit',
        }
    return out


def ridge_bootstrap_terms(df_, feats, y, medians, term_map, n_boot=400, seed=42, c=1.0):
    x_raw = df_[feats].copy()
    for f in feats:
        x_raw[f] = x_raw[f].fillna(medians[f])
    x_raw = x_raw.fillna(0)
    x_s = SKScaler().fit_transform(x_raw.values)

    lr = LogisticRegression(max_iter=5000, solver='lbfgs', C=c)
    lr.fit(x_s, y)
    coef = lr.coef_[0]

    rng = np.random.default_rng(seed)
    boot = {feat: [] for feat in term_map}
    n = len(y)
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        if len(np.unique(y[idx])) < 2:
            continue
        lr_b = LogisticRegression(max_iter=5000, solver='lbfgs', C=c)
        lr_b.fit(x_s[idx], y[idx])
        for feat in term_map:
            j = feats.index(feat)
            boot[feat].append(float(lr_b.coef_[0][j]))

    out = {}
    for feat, label in term_map.items():
        j = feats.index(feat)
        coef_j = float(coef[j])
        arr = np.array(boot[feat], dtype=float)
        lo, hi = np.percentile(arr, [2.5, 97.5])
        p_two = 2 * min((arr <= 0).mean(), (arr >= 0).mean())
        out[feat] = {
            'label': label,
            'OR': float(np.exp(coef_j)),
            'CI_lo': float(np.exp(lo)),
            'CI_hi': float(np.exp(hi)),
            'P': float(p_two),
            'method': f'ridge_logit_bootstrap_C{c}',
            'n_boot': int(len(arr)),
        }
    return out


def main():
    with open(WORK / 'outputs' / 'metrics' / 'train_test_split.json') as f:
        split = json.load(f)
    train_ids = set(split['train_ids'])
    df = build_dataset()
    train_df = df[df['caseid'].isin(train_ids)].copy()
    full_df = df.copy()

    hmm_feats = ['pct_volatile', 'transition_rate_hr', 'max_streak_pct', 'first_volatile_pct',
                 'early_volatile', 'v_early', 'v_mid', 'v_late', 'v_trend', 'h_mid']
    preop_pars = ['age', 'sex_male', 'bmi', 'asa_3plus', 'emop']
    preop_exp = preop_pars + ['preop_htn', 'preop_dm', 'dept_general', 'preop_hb', 'preop_cr', 'preop_alb']
    pars_feats = preop_pars + hmm_feats
    exp_feats = preop_exp + hmm_feats

    term_map = {
        'pct_volatile': '% Time in Volatile state (per SD)',
        'transition_rate_hr': 'Transition rate per hour (per SD)',
        'v_mid': '% Volatile in mid-surgery (per SD)',
        'h_mid': '% Lower-pressure state in mid-surgery (per SD)',
        'max_streak_pct': 'Max Volatile streak % (per SD)',
    }

    train_medians_pars = {f: train_df[f].median() for f in pars_feats}
    train_medians_exp = {f: train_df[f].median() for f in exp_feats}
    full_medians_pars = {f: full_df[f].median() for f in pars_feats}
    full_medians_exp = {f: full_df[f].median() for f in exp_feats}

    out = {
        'run_timestamp': ts,
        'n_train': int(len(train_df)),
        'n_train_events': int(train_df['icu_label'].sum()),
        'n_full': int(len(full_df)),
        'n_full_events': int(full_df['icu_label'].sum()),
        'expanded_preoperative_terms': preop_exp,
    }

    out['training_parsimonious'] = extract_statsmodels_terms(
        fit_statsmodels_lr(train_df, pars_feats, train_df['icu_label'].values, train_medians_pars),
        pars_feats, term_map
    )
    out['fullcohort_parsimonious_descriptive'] = ridge_bootstrap_terms(
        full_df, pars_feats, full_df['icu_label'].values, full_medians_pars, term_map, n_boot=400, seed=44, c=1.0
    )
    out['training_expanded'] = ridge_bootstrap_terms(
        train_df, exp_feats, train_df['icu_label'].values, train_medians_exp, term_map, n_boot=400, seed=42, c=1.0
    )
    out['fullcohort_expanded_descriptive'] = ridge_bootstrap_terms(
        full_df, exp_feats, full_df['icu_label'].values, full_medians_exp, term_map, n_boot=400, seed=43, c=1.0
    )

    for block in ['training_parsimonious', 'training_expanded', 'fullcohort_parsimonious_descriptive', 'fullcohort_expanded_descriptive']:
        log.info('\n== %s ==', block)
        for feat in ['pct_volatile', 'transition_rate_hr', 'v_mid', 'h_mid']:
            r = out[block][feat]
            log.info('  %-42s OR %.3f (%.3f-%.3f), P=%.4g [%s]', r['label'], r['OR'], r['CI_lo'], r['CI_hi'], r['P'], r['method'])

    out_json = OUT_DIR / 'step21_association_expanded.json'
    out_csv = OUT_DIR / 'step21_association_expanded.csv'
    with open(out_json, 'w') as f:
        json.dump(out, f, indent=2)
    rows = []
    for block in ['training_parsimonious', 'training_expanded', 'fullcohort_parsimonious_descriptive', 'fullcohort_expanded_descriptive']:
        for feat, r in out[block].items():
            rows.append({'model': block, 'predictor': r['label'], 'OR': r['OR'], 'CI_lo': r['CI_lo'], 'CI_hi': r['CI_hi'], 'P': r['P'], 'method': r['method']})
    pd.DataFrame(rows).to_csv(out_csv, index=False)
    log.info('\nSaved -> %s', out_json)
    log.info('Saved -> %s', out_csv)


if __name__ == '__main__':
    main()
