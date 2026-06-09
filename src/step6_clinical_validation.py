#!/home/lxk/anaconda3/envs/ana/bin/python
# -*- coding: utf-8 -*-
"""
Script: step6_clinical_validation.py | Topic: 8 | Purpose: Validate HMM states against clinical outcomes
"""
import os, sys, json, logging
from datetime import datetime
from pathlib import Path
import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

RAW_DATA = Path("/home/lxk/vitaldb/physionet.org")
WORK     = Path("/home/lxk/vitaldb/analysis/topic8_frailty_state")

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

def bootstrap_auroc(y_true, y_score, n=1000, seed=42):
    rng = np.random.RandomState(seed)
    aucs = []
    for _ in range(n):
        idx = rng.choice(len(y_true), len(y_true), replace=True)
        if len(np.unique(y_true[idx])) < 2:
            continue
        aucs.append(roc_auc_score(y_true[idx], y_score[idx]))
    return np.median(aucs), np.percentile(aucs, 2.5), np.percentile(aucs, 97.5)

def main():
    log_file = init_log(WORK / "outputs", "step6_clinical_validation")
    logging.info("=== Phase 5: Clinical Validation ===")

    # ── Load data ──
    summ = pd.read_csv(WORK / "outputs" / "metrics" / "state_summaries.csv")
    clinical_path = Path('/home/lxk/vitaldb/physionet.org/files/vitaldb/1.0.0/clinical_data.csv')
    clin = pd.read_csv(clinical_path)

    for col in ['age', 'opstart', 'opend', 'icu_days']:
        clin[col] = pd.to_numeric(clin[col], errors='coerce')
    clin['surgery_duration_min'] = (clin['opend'] - clin['opstart']) / 60.0
    clin['icu_label']   = (clin['icu_days'].fillna(0) > 0).astype(int)
    clin['death_label'] = pd.to_numeric(clin['death_inhosp'], errors='coerce').fillna(0).astype(int)
    clin['sex_male']    = (clin['sex'] == 'M').astype(int)
    clin['asa_3plus']   = (pd.to_numeric(clin['asa'], errors='coerce').fillna(0) >= 3).astype(int)
    clin['emop']        = pd.to_numeric(clin['emop'], errors='coerce').fillna(0).astype(int)
    clin['bmi']         = pd.to_numeric(clin['bmi'], errors='coerce')
    clin['age']         = pd.to_numeric(clin['age'], errors='coerce')

    # Merge
    df = summ.merge(clin[['caseid','age','sex_male','bmi','asa_3plus','emop',
                            'surgery_duration_min','icu_label','death_label']], on='caseid', how='inner')
    logging.info(f"Merged dataset: {len(df)} cases")

    # Load train/test split
    split_path = WORK / "outputs" / "metrics" / "train_test_split.json"
    with open(split_path) as f:
        split = json.load(f)
    test_ids = set(split['test_ids'])
    test_df  = df[df['caseid'].isin(test_ids)].copy()
    train_df = df[~df['caseid'].isin(test_ids)].copy()
    logging.info(f"Train: {len(train_df)}, Test: {len(test_df)}")

    out_dir = safe_path(WORK / "outputs" / "metrics")

    # ══ Step 5.2: Univariate analysis ══
    logging.info("\n── Univariate Analysis ──")
    frail_group  = df[df['ever_frail'] == 1]
    stable_group = df[df['ever_frail'] == 0]
    icu_frail  = frail_group['icu_label'].mean()
    icu_stable = stable_group['icu_label'].mean()
    ct = pd.crosstab(df['ever_frail'], df['icu_label'])
    chi2, p_val = stats.chi2_contingency(ct)[:2]
    logging.info(f"ICU rate: Frail={icu_frail:.1%} vs No-Frail={icu_stable:.1%}, "
                 f"chi2={chi2:.2f}, P={p_val:.4f}")

    # Dose-response: frail quartiles vs ICU
    df['frail_q'] = pd.qcut(df['frail_duration_min'], q=4,
                             labels=['Q1(low)','Q2','Q3','Q4(high)'], duplicates='drop')
    icu_by_q = df.groupby('frail_q', observed=True)['icu_label'].agg(['mean','count'])
    logging.info(f"ICU rate by Frail-duration quartile:\n{icu_by_q}")

    # ══ Step 5.3: Multivariable logistic regression ══
    logging.info("\n── Multivariable Logistic Regression ──")

    y = train_df['icu_label'].values
    results_or = {}

    def fit_logit(y, X_df, label):
        X = sm.add_constant(X_df.astype(float))
        try:
            model = sm.Logit(y, X).fit(disp=0)
            coef  = 'frail_duration_min'
            or_v  = np.exp(model.params[coef])
            ci    = np.exp(model.conf_int().loc[coef])
            pv    = model.pvalues[coef]
            logging.info(f"  [{label}] OR={or_v:.3f} (95%CI {ci[0]:.3f}-{ci[1]:.3f}), P={pv:.4f}")
            return {'OR': or_v, 'CI_lo': ci[0], 'CI_hi': ci[1], 'P': pv}
        except Exception as e:
            logging.warning(f"  [{label}] failed: {e}")
            return None

    base_cols = ['frail_duration_min']
    demo_cols = base_cols + ['age','sex_male','bmi','asa_3plus']
    surg_cols = demo_cols + ['surgery_duration_min','emop']

    results_or['Model1_crude']    = fit_logit(y, train_df[base_cols], 'Crude')
    results_or['Model2_demo']     = fit_logit(y, train_df[demo_cols].dropna(axis=0), 'Demo-adjusted')
    results_or['Model3_surgical'] = fit_logit(y, train_df[surg_cols].dropna(axis=0), 'Fully-adjusted')

    or_path = out_path = safe_path(out_dir / "logistic_regression_OR.json")
    with open(or_path, 'w') as f:
        json.dump({k: v for k, v in results_or.items() if v}, f, indent=2)

    # ══ Step 5.4: AUROC comparison (Traditional vs HMM vs Combined) ══
    logging.info("\n── AUROC Comparison (test set) ──")
    test_y = test_df['icu_label'].values
    auroc_results = {}

    feature_sets = {
        'Traditional': ['age','asa_3plus','surgery_duration_min'],
        'HMM_only':    ['frail_duration_min','ever_frail','n_transitions'],
        'Combined':    ['age','asa_3plus','surgery_duration_min',
                        'frail_duration_min','ever_frail','n_transitions'],
    }
    for name, feats in feature_sets.items():
        avail = [f for f in feats if f in train_df.columns]
        tr = train_df[avail].fillna(train_df[avail].median())
        te = test_df[avail].fillna(train_df[avail].median())
        lr = LogisticRegression(max_iter=1000).fit(tr, train_df['icu_label'])
        prob = lr.predict_proba(te)[:,1]
        auc, lo, hi = bootstrap_auroc(test_y, prob)
        logging.info(f"  {name}: AUROC={auc:.3f} (95%CI {lo:.3f}-{hi:.3f})")
        auroc_results[name] = {'AUROC': auc, 'CI_lo': lo, 'CI_hi': hi}

    auroc_path = safe_path(out_dir / "auroc_comparison.json")
    with open(auroc_path, 'w') as f:
        json.dump(auroc_results, f, indent=2)

    # ── ROC curve plot ──
    fig, ax = plt.subplots(figsize=(6, 5))
    colors = {'Traditional':'#0072B2','HMM_only':'#D55E00','Combined':'#009E73'}
    for name, feats in feature_sets.items():
        avail = [f for f in feats if f in train_df.columns]
        tr = train_df[avail].fillna(train_df[avail].median())
        te = test_df[avail].fillna(train_df[avail].median())
        lr = LogisticRegression(max_iter=1000).fit(tr, train_df['icu_label'])
        prob = lr.predict_proba(te)[:,1]
        from sklearn.metrics import roc_curve
        fpr, tpr, _ = roc_curve(test_y, prob)
        auc = auroc_results[name]['AUROC']
        ax.plot(fpr, tpr, color=colors[name], linewidth=2,
                label=f"{name} (AUC={auc:.3f})")
    ax.plot([0,1],[0,1],'--', color='gray', linewidth=1)
    ax.set_xlabel('1 - Specificity', fontsize=12)
    ax.set_ylabel('Sensitivity', fontsize=12)
    ax.set_title('ROC: HMM vs Traditional vs Combined', fontsize=13)
    ax.legend(fontsize=10)
    ax.grid(alpha=0.3)
    plt.tight_layout()
    roc_path = safe_path(WORK / "outputs" / "figures" / "roc_comparison.png")
    plt.savefig(roc_path, dpi=300, bbox_inches='tight')
    plt.close()
    logging.info(f"ROC plot saved → {roc_path}")

    logging.info("\nPhase 5 clinical validation complete.")

if __name__ == "__main__":
    main()
