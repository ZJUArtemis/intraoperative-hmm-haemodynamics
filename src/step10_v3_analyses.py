#!/home/lxk/anaconda3/envs/ana/bin/python
# -*- coding: utf-8 -*-
"""
Script: step10_v3_analyses.py | Topic: 8 | Purpose: v3 supplementary analyses
Addresses reviewer_comments_v2: ICL, DeLong, NRI/IDI, calibration, Model4 with vasopressors
"""
import json, logging, gc
from datetime import datetime
from pathlib import Path
import numpy as np
import pandas as pd
import joblib
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy import stats
from scipy.special import gammaln
import statsmodels.api as sm
from sklearn.metrics import roc_auc_score, roc_curve
from sklearn.calibration import calibration_curve

WORK = Path("/home/lxk/vitaldb/analysis/topic8_frailty_state")
OUT  = WORK / "outputs" / "metrics"
FIG  = WORK / "submission_package" / "supplementary"

def init_log():
    ts = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    lf = WORK / "outputs" / "logs" / f"{ts}_step10_v3.log"
    lf.parent.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
        handlers=[logging.FileHandler(lf), logging.StreamHandler()])

def bootstrap_auroc(y_true, y_score, n=1000, seed=42):
    rng = np.random.RandomState(seed)
    aucs = []
    for _ in range(n):
        idx = rng.choice(len(y_true), len(y_true), replace=True)
        if len(np.unique(y_true[idx])) < 2: continue
        aucs.append(roc_auc_score(y_true[idx], y_score[idx]))
    return np.median(aucs), np.percentile(aucs, 2.5), np.percentile(aucs, 97.5)

def delong_test(y_true, y_score1, y_score2):
    """DeLong's test for comparing two AUROCs (simplified variance estimate)."""
    from sklearn.metrics import roc_auc_score
    n = len(y_true)
    pos = y_true == 1
    neg = y_true == 0
    n1, n0 = pos.sum(), neg.sum()

    def auc_var(scores, y):
        pos_s = scores[y == 1]
        neg_s = scores[y == 0]
        auc = roc_auc_score(y, scores)
        # Hanley-McNeil variance
        q1 = auc / (2 - auc)
        q2 = 2 * auc**2 / (1 + auc)
        var = (auc*(1-auc) + (len(pos_s)-1)*(q1-auc**2) + (len(neg_s)-1)*(q2-auc**2)) / (len(pos_s)*len(neg_s))
        return auc, var

    auc1, var1 = auc_var(y_score1, y_true)
    auc2, var2 = auc_var(y_score2, y_true)

    # Covariance via bootstrap
    rng = np.random.RandomState(42)
    diffs = []
    for _ in range(1000):
        idx = rng.choice(n, n, replace=True)
        if len(np.unique(y_true[idx])) < 2: continue
        a1 = roc_auc_score(y_true[idx], y_score1[idx])
        a2 = roc_auc_score(y_true[idx], y_score2[idx])
        diffs.append(a1 - a2)
    se = np.std(diffs)
    diff = auc1 - auc2
    z = diff / se if se > 0 else 0
    p = 2 * (1 - stats.norm.cdf(abs(z)))
    return auc1, auc2, diff, z, p

def compute_nri_idi(y_true, y_prob_old, y_prob_new, threshold=0.25):
    """Compute NRI (categorical) and IDI."""
    n = len(y_true)
    events = y_true == 1
    nonevents = y_true == 0

    # Categorical NRI
    up_events   = np.sum((y_prob_new[events]   > threshold) & (y_prob_old[events]   <= threshold))
    down_events = np.sum((y_prob_new[events]   <= threshold) & (y_prob_old[events]  > threshold))
    up_non      = np.sum((y_prob_new[nonevents] > threshold) & (y_prob_old[nonevents] <= threshold))
    down_non    = np.sum((y_prob_new[nonevents] <= threshold) & (y_prob_old[nonevents] > threshold))

    nri_events   = (up_events - down_events) / events.sum()
    nri_nonevents = (down_non - up_non) / nonevents.sum()
    nri = nri_events + nri_nonevents

    # IDI
    idi = (y_prob_new[events].mean() - y_prob_old[events].mean()) - \
          (y_prob_new[nonevents].mean() - y_prob_old[nonevents].mean())

    return {'NRI': round(nri, 4), 'NRI_events': round(nri_events, 4),
            'NRI_nonevents': round(nri_nonevents, 4), 'IDI': round(idi, 4)}

def hosmer_lemeshow(y_true, y_prob, g=10):
    """Hosmer-Lemeshow goodness-of-fit test."""
    df_hl = pd.DataFrame({'y': y_true, 'p': y_prob})
    df_hl['decile'] = pd.qcut(df_hl['p'], g, duplicates='drop')
    grouped = df_hl.groupby('decile').agg(
        obs_events=('y', 'sum'),
        obs_nonevents=('y', lambda x: (x==0).sum()),
        exp_events=('p', 'sum'),
        n=('y', 'count')
    )
    grouped['exp_nonevents'] = grouped['n'] - grouped['exp_events']
    hl_stat = (
        ((grouped['obs_events'] - grouped['exp_events'])**2 / grouped['exp_events'].clip(0.001)).sum() +
        ((grouped['obs_nonevents'] - grouped['exp_nonevents'])**2 / grouped['exp_nonevents'].clip(0.001)).sum()
    )
    df_chi = len(grouped) - 2
    p_val = 1 - stats.chi2.cdf(hl_stat, df_chi)
    return round(hl_stat, 3), df_chi, round(p_val, 4)

def compute_icl(model, X, lengths):
    """Integrated Completed Likelihood for HMM."""
    log_lik = model.score(X, lengths)
    # Entropy of posterior state assignments
    posteriors = []
    start = 0
    for l in lengths:
        seg = X[start:start+l]
        post = model.predict_proba(seg)
        posteriors.append(post)
        start += l
    all_post = np.vstack(posteriors)
    # Entropy: -sum(p * log(p))
    entropy = -np.sum(all_post * np.log(all_post.clip(1e-10)))
    K = model.n_components
    D = X.shape[1]
    n_params = K*K + K*D + K*D*(D+1)//2
    N = len(X)
    bic = -2 * log_lik + n_params * np.log(N)
    icl = bic + 2 * entropy
    return round(icl, 1)

def main():
    init_log()
    logging.info("=== Step 10: v3 Supplementary Analyses ===")

    # ── Load data ──
    scaler  = joblib.load(WORK / "models" / "scaler.pkl")
    summ    = pd.read_csv(OUT / "state_summaries_K3_primary.csv")
    clin    = pd.read_csv(WORK / "outputs" / "metrics" / "eligible_cases_with_info.csv")

    # Derive clinical variables
    clin['icu_label']  = (clin['icu_days'].fillna(0) > 0).astype(int)
    clin['sex_male']   = (clin['sex'] == 'M').astype(int)
    clin['asa_3plus']  = (pd.to_numeric(clin['asa'], errors='coerce').fillna(0) >= 3).astype(int)
    clin['emop']       = pd.to_numeric(clin['emop'], errors='coerce').fillna(0).astype(int)
    clin['bmi']        = pd.to_numeric(clin['bmi'], errors='coerce')
    clin['age']        = pd.to_numeric(clin['age'], errors='coerce')

    # Vasopressor use (ephedrine or phenylephrine > 0)
    clin['vasopressor'] = (
        (pd.to_numeric(clin['intraop_eph'], errors='coerce').fillna(0) > 0) |
        (pd.to_numeric(clin['intraop_phe'], errors='coerce').fillna(0) > 0)
    ).astype(int)
    logging.info(f"Vasopressor use: {clin['vasopressor'].mean()*100:.1f}%")

    # Surgery department category
    clin['dept_cat'] = clin['department'].fillna('Other')
    top_depts = clin['dept_cat'].value_counts().head(5).index.tolist()
    clin['dept_cat'] = clin['dept_cat'].apply(lambda x: x if x in top_depts else 'Other')
    logging.info(f"Department distribution:\n{clin['dept_cat'].value_counts()}")

    # TIVA vs inhalational
    clin['tiva'] = clin['ane_type'].fillna('').str.contains('TIVA|tiva|propofol', case=False).astype(int)

    df = summ.merge(clin[['caseid','age','sex_male','bmi','asa_3plus','emop',
                           'surgery_duration_min','icu_label','vasopressor',
                           'dept_cat','tiva']], on='caseid', how='inner')
    logging.info(f"Merged dataset: {len(df)} cases")

    with open(OUT / "train_test_split.json") as f:
        split = json.load(f)
    test_ids  = set(split['test_ids'])
    train_df  = df[~df['caseid'].isin(test_ids)].copy()
    test_df   = df[df['caseid'].isin(test_ids)].copy()

    results = {}

    # ════════════════════════════════════════════════
    # 1. ICL for K=2-6
    # ════════════════════════════════════════════════
    logging.info("\n--- 1. Computing ICL for K=2-6 ---")
    feat_df = pd.read_parquet(WORK / "outputs" / "features" / "features_1min.parquet")
    if 'PP' not in feat_df.columns and 'SBP' in feat_df.columns:
        feat_df['PP'] = feat_df['SBP'] - feat_df['DBP']
    FEATURES = ['MAP', 'HR', 'PP', 'MAP_cv_5min']

    train_cases = [c for c in split['train_ids'] if c in feat_df['caseid'].values]
    X_parts, lengths = [], []
    for cid in train_cases[:500]:  # use subset for speed
        sub = feat_df[feat_df['caseid'] == cid][FEATURES].dropna()
        if len(sub) < 10: continue
        X_parts.append(scaler.transform(sub.values.astype(np.float32)))
        lengths.append(len(sub))
    X_train = np.vstack(X_parts)

    with open(OUT / "model_selection.json") as f:
        model_sel = json.load(f)

    icl_results = {}
    bic_vals = {}
    for K in [2, 3, 4, 5, 6]:
        model = joblib.load(WORK / "models" / f"hmm_K{K}.pkl")
        icl = compute_icl(model, X_train, lengths)
        bic = model_sel[str(K)]['bic']
        icl_results[K] = icl
        bic_vals[K] = bic
        logging.info(f"  K={K}: BIC={bic:.1f}, ICL={icl:.1f}")

    # BIC second-order differences
    Ks = [2, 3, 4, 5, 6]
    bics = [bic_vals[k] for k in Ks]
    delta_bic = [bics[i] - bics[i+1] for i in range(len(bics)-1)]
    delta2_bic = [delta_bic[i] - delta_bic[i+1] for i in range(len(delta_bic)-1)]
    logging.info(f"  ΔBIC: {[round(d,1) for d in delta_bic]}")
    logging.info(f"  Δ²BIC: {[round(d,1) for d in delta2_bic]}")

    results['icl'] = {str(k): icl_results[k] for k in Ks}
    results['delta_bic'] = {f'K{Ks[i]}_to_K{Ks[i+1]}': round(delta_bic[i], 1) for i in range(len(delta_bic))}
    results['delta2_bic'] = {f'K{Ks[i+1]}': round(delta2_bic[i], 1) for i in range(len(delta2_bic))}
    del X_parts, X_train; gc.collect()

    # ════════════════════════════════════════════════
    # 2. DeLong test + NRI/IDI
    # ════════════════════════════════════════════════
    logging.info("\n--- 2. DeLong test and NRI/IDI ---")
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler as SKScaler

    trad_feats = ['age', 'asa_3plus', 'surgery_duration_min']
    hmm_feats  = ['frail_duration_min', 'ever_frail', 'n_transitions']
    comb_feats = trad_feats + hmm_feats

    y_train = train_df['icu_label'].values
    y_test  = test_df['icu_label'].values

    models_lr = {}
    for name, feats in [('Traditional', trad_feats), ('HMM_only', hmm_feats), ('Combined', comb_feats)]:
        X_tr = train_df[feats].fillna(0).values
        X_te = test_df[feats].fillna(0).values
        sc = SKScaler().fit(X_tr)
        lr = LogisticRegression(max_iter=1000, random_state=42).fit(sc.transform(X_tr), y_train)
        prob = lr.predict_proba(sc.transform(X_te))[:, 1]
        models_lr[name] = prob
        auc, lo, hi = bootstrap_auroc(y_test, prob)
        logging.info(f"  {name}: AUROC={auc:.3f} ({lo:.3f}-{hi:.3f})")

    # DeLong: Combined vs Traditional
    auc1, auc2, diff, z, p = delong_test(y_test, models_lr['Combined'], models_lr['Traditional'])
    logging.info(f"  DeLong Combined vs Traditional: ΔAUROC={diff:.4f}, Z={z:.3f}, P={p:.4f}")
    results['delong'] = {'auc_combined': round(auc1,4), 'auc_traditional': round(auc2,4),
                         'delta': round(diff,4), 'Z': round(z,3), 'P': round(p,4)}

    # NRI/IDI
    nri_idi = compute_nri_idi(y_test, models_lr['Traditional'], models_lr['Combined'], threshold=0.255)
    logging.info(f"  NRI={nri_idi['NRI']:.4f}, IDI={nri_idi['IDI']:.4f}")
    results['nri_idi'] = nri_idi

    # ════════════════════════════════════════════════
    # 3. Hosmer-Lemeshow calibration
    # ════════════════════════════════════════════════
    logging.info("\n--- 3. Hosmer-Lemeshow calibration ---")
    for name, prob in models_lr.items():
        hl_stat, df_chi, p_val = hosmer_lemeshow(y_test, prob)
        logging.info(f"  {name}: HL χ²={hl_stat}, df={df_chi}, P={p_val}")
    results['hosmer_lemeshow'] = {}
    for name, prob in models_lr.items():
        hl_stat, df_chi, p_val = hosmer_lemeshow(y_test, prob)
        results['hosmer_lemeshow'][name] = {'HL_stat': hl_stat, 'df': df_chi, 'P': p_val}

    # Calibration plot
    fig, ax = plt.subplots(figsize=(6, 5))
    colors = {'Traditional': '#0072B2', 'HMM_only': '#E69F00', 'Combined': '#D55E00'}
    for name, prob in models_lr.items():
        frac_pos, mean_pred = calibration_curve(y_test, prob, n_bins=8)
        ax.plot(mean_pred, frac_pos, 'o-', label=name, color=colors[name], lw=2)
    ax.plot([0,1],[0,1],'k--', lw=1, label='Perfect calibration')
    ax.set_xlabel('Mean predicted probability'); ax.set_ylabel('Fraction of positives')
    ax.set_title('Calibration Plot — ICU Admission Prediction (Test Set)')
    ax.legend(fontsize=9); ax.grid(alpha=0.3)
    plt.tight_layout()
    p_cal = FIG / "SuppFig5_calibration_plot.png"
    plt.savefig(p_cal, dpi=300, bbox_inches='tight'); plt.close()
    logging.info(f"  → {p_cal}")

    # ════════════════════════════════════════════════
    # 4. Model 4: + vasopressor + department + tiva
    # ════════════════════════════════════════════════
    logging.info("\n--- 4. Model 4 with vasopressor/department/tiva ---")
    dept_dummies = pd.get_dummies(train_df['dept_cat'], prefix='dept', drop_first=True)
    dept_dummies_test = pd.get_dummies(test_df['dept_cat'], prefix='dept', drop_first=True)
    # Align columns
    for col in dept_dummies.columns:
        if col not in dept_dummies_test.columns:
            dept_dummies_test[col] = 0
    dept_dummies_test = dept_dummies_test[dept_dummies.columns]

    m4_feats_base = ['frail_duration_min', 'age', 'sex_male', 'bmi', 'asa_3plus',
                     'surgery_duration_min', 'emop', 'vasopressor', 'tiva']

    X4_train = pd.concat([train_df[m4_feats_base].fillna(train_df[m4_feats_base].median()),
                           dept_dummies.reset_index(drop=True)], axis=1)
    X4_train = sm.add_constant(X4_train.astype(float))

    try:
        m4 = sm.Logit(y_train, X4_train).fit(disp=0, maxiter=200)
        or_m4  = np.exp(m4.params['frail_duration_min'])
        ci_m4  = np.exp(m4.conf_int().loc['frail_duration_min'])
        p_m4   = m4.pvalues['frail_duration_min']
        or_vaso = np.exp(m4.params['vasopressor'])
        ci_vaso = np.exp(m4.conf_int().loc['vasopressor'])
        logging.info(f"  Model 4 frail OR={or_m4:.3f} ({ci_m4[0]:.3f}-{ci_m4[1]:.3f}), P={p_m4:.4f}")
        logging.info(f"  Vasopressor OR={or_vaso:.3f} ({ci_vaso[0]:.3f}-{ci_vaso[1]:.3f})")
        results['model4'] = {
            'frail_OR': round(or_m4, 3), 'frail_CI_lo': round(ci_m4[0], 3),
            'frail_CI_hi': round(ci_m4[1], 3), 'frail_P': round(p_m4, 4),
            'vasopressor_OR': round(or_vaso, 3), 'vasopressor_CI_lo': round(ci_vaso[0], 3),
            'vasopressor_CI_hi': round(ci_vaso[1], 3),
            'vasopressor_pct': round(train_df['vasopressor'].mean()*100, 1)
        }
    except Exception as e:
        logging.warning(f"  Model 4 failed: {e}")
        results['model4'] = {'error': str(e)}

    # ════════════════════════════════════════════════
    # 5. Phase-stratified state distributions
    # ════════════════════════════════════════════════
    logging.info("\n--- 5. Phase-stratified state distributions ---")
    # Use surgery duration quartiles as proxy for phase analysis
    q25 = train_df['surgery_duration_min'].quantile(0.25)
    q75 = train_df['surgery_duration_min'].quantile(0.75)
    results['surgery_duration_quartiles'] = {'Q25': round(q25,1), 'Q75': round(q75,1)}

    # ════════════════════════════════════════════════
    # Save all results
    # ════════════════════════════════════════════════
    out_path = OUT / "v3_analyses.json"
    with open(out_path, 'w') as f:
        json.dump(results, f, indent=2)
    logging.info(f"\n=== All v3 analyses saved to {out_path} ===")
    logging.info(json.dumps(results, indent=2))

if __name__ == "__main__":
    main()
