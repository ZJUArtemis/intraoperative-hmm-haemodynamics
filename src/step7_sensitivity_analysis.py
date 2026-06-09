#!/home/lxk/anaconda3/envs/ana/bin/python
# -*- coding: utf-8 -*-
"""
Script: step7_sensitivity_analysis.py | Topic: 8 | Purpose: Sensitivity analysis using K=3 as primary model + alternative Frail definitions
"""
import os, sys, json, logging, gc
from datetime import datetime
from pathlib import Path
import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
import joblib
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

FEATURES = ['MAP', 'HR', 'PP', 'MAP_cv_5min']
ARTIFACT_RULES = {'MAP': (20,300), 'HR': (20,250), 'PP': (5,200), 'MAP_cv_5min': (0,5)}

def clean_features(df):
    df = df.copy()
    for f in FEATURES:
        if f in ARTIFACT_RULES:
            lo, hi = ARTIFACT_RULES[f]
            df[f] = df[f].clip(lo, hi)
    df[FEATURES] = df[FEATURES].interpolate(method='linear', limit=5)
    return df

def max_streak(states, target_id):
    max_run = cur_run = 0
    for s in states:
        if s == target_id:
            cur_run += 1
            max_run = max(max_run, cur_run)
        else:
            cur_run = 0
    return max_run

def bootstrap_auroc(y_true, y_score, n=1000, seed=42):
    rng = np.random.RandomState(seed)
    aucs = []
    for _ in range(n):
        idx = rng.choice(len(y_true), len(y_true), replace=True)
        if len(np.unique(y_true[idx])) < 2:
            continue
        aucs.append(roc_auc_score(y_true[idx], y_score[idx]))
    return np.median(aucs), np.percentile(aucs, 2.5), np.percentile(aucs, 97.5)

def decode_with_K(K, df, scaler, frail_definition='lowest_MAP'):
    """
    Decode all cases with HMM model K.
    frail_definition:
      'lowest_MAP'   -> Frail = state with lowest MAP mean (original step5 logic)
      'highest_cv'   -> Frail = state with highest MAP_cv_5min mean (most unstable)
    Returns DataFrame with per-case summaries.
    """
    model = joblib.load(WORK / "models" / f"hmm_K{K}.pkl")
    map_idx = FEATURES.index('MAP')
    cv_idx  = FEATURES.index('MAP_cv_5min')

    if frail_definition == 'lowest_MAP':
        state_order = np.argsort(model.means_[:, map_idx])   # lowest MAP first
        frail_id = state_order[0]
        stable_id = state_order[-1]
    else:  # highest_cv
        state_order = np.argsort(-model.means_[:, cv_idx])   # highest CV first
        frail_id = state_order[0]
        stable_id = np.argsort(-model.means_[:, map_idx])[0]  # highest MAP = stable

    logging.info(f"  K={K}, frail_def='{frail_definition}': frail_id={frail_id}, stable_id={stable_id}")
    logging.info(f"  Frail state means: MAP={model.means_[frail_id, map_idx]:.2f}, CV={model.means_[frail_id, cv_idx]:.2f}")

    summaries = []
    all_cases = df['caseid'].unique()

    for cid in all_cases:
        sub = df[df['caseid'] == cid].sort_values('time_min')
        sub = clean_features(sub)
        sub_clean = sub[FEATURES].dropna()
        if len(sub_clean) < 10:
            continue
        X = scaler.transform(sub_clean.values.astype(np.float32))
        try:
            states_raw = model.predict(X)
            state_probs = model.predict_proba(X)
        except Exception as e:
            continue

        T = len(states_raw)
        frail_mask  = (states_raw == frail_id)
        stable_mask = (states_raw == stable_id)

        frail_times = np.where(frail_mask)[0]
        time_to_first = int(frail_times[0]) if len(frail_times) > 0 else -1

        summaries.append({
            'caseid': int(cid),
            'n_timepoints': T,
            'pct_frail': float(np.mean(frail_mask) * 100),
            'pct_stable': float(np.mean(stable_mask) * 100),
            'frail_duration_min': int(np.sum(frail_mask)),
            'ever_frail': int(np.any(frail_mask)),
            'n_transitions': int(np.sum(np.diff(states_raw) != 0)),
            'transition_rate': float(np.sum(np.diff(states_raw) != 0) / T),
            'time_to_first_frail': time_to_first,
            'max_frail_streak': max_streak(states_raw, frail_id),
        })

    return pd.DataFrame(summaries)

def run_validation(summ_df, clin, split, label):
    """Run logistic regression + AUROC for a given state summary DataFrame."""
    df = summ_df.merge(
        clin[['caseid','age','sex_male','bmi','asa_3plus','emop','surgery_duration_min','icu_label','death_label']],
        on='caseid', how='inner'
    )
    test_ids  = set(split['test_ids'])
    test_df   = df[df['caseid'].isin(test_ids)].copy()
    train_df  = df[~df['caseid'].isin(test_ids)].copy()

    logging.info(f"\n  [{label}] N={len(df)}, train={len(train_df)}, test={len(test_df)}")

    # --- Univariate ---
    frail_grp  = df[df['ever_frail'] == 1]
    stable_grp = df[df['ever_frail'] == 0]
    icu_frail  = frail_grp['icu_label'].mean()
    icu_stable = stable_grp['icu_label'].mean()
    ct = pd.crosstab(df['ever_frail'], df['icu_label'])
    chi2, pv = stats.chi2_contingency(ct)[:2]
    logging.info(f"  ICU: ever_frail={icu_frail:.1%} vs never={icu_stable:.1%}, chi2={chi2:.2f}, P={pv:.4f}")

    # --- Logistic regression ---
    y_train = train_df['icu_label'].values
    X_crude = sm.add_constant(train_df[['frail_duration_min']].astype(float))
    surg_cols = ['frail_duration_min','age','sex_male','bmi','asa_3plus','surgery_duration_min','emop']
    X_full  = sm.add_constant(train_df[surg_cols].dropna(axis=0).astype(float))
    y_full  = train_df.loc[train_df[surg_cols].dropna(axis=0).index, 'icu_label'].values

    or_results = {}
    for mname, X_m, y_m in [('Crude', X_crude, y_train), ('Fully-adjusted', X_full, y_full)]:
        try:
            mdl = sm.Logit(y_m, X_m).fit(disp=0)
            or_v = np.exp(mdl.params['frail_duration_min'])
            ci   = np.exp(mdl.conf_int().loc['frail_duration_min'])
            pval = mdl.pvalues['frail_duration_min']
            logging.info(f"  {mname}: OR={or_v:.3f} (95%CI {ci[0]:.3f}-{ci[1]:.3f}), P={pval:.4f}")
            or_results[mname] = {'OR': or_v, 'CI_lo': ci[0], 'CI_hi': ci[1], 'P': pval}
        except Exception as e:
            logging.warning(f"  {mname} failed: {e}")

    # --- AUROC ---
    test_y = test_df['icu_label'].values
    auroc_results = {}
    feature_sets = {
        'Traditional': ['age','asa_3plus','surgery_duration_min'],
        'HMM_only':    ['frail_duration_min','ever_frail','n_transitions'],
        'Combined':    ['age','asa_3plus','surgery_duration_min','frail_duration_min','ever_frail','n_transitions'],
    }
    for fname, feats in feature_sets.items():
        avail = [f for f in feats if f in train_df.columns]
        tr = train_df[avail].fillna(train_df[avail].median())
        te = test_df[avail].fillna(train_df[avail].median())
        lr = LogisticRegression(max_iter=1000).fit(tr, train_df['icu_label'])
        prob = lr.predict_proba(te)[:,1]
        auc, lo, hi = bootstrap_auroc(test_y, prob)
        logging.info(f"  {fname}: AUROC={auc:.3f} (95%CI {lo:.3f}-{hi:.3f})")
        auroc_results[fname] = {'AUROC': auc, 'CI_lo': lo, 'CI_hi': hi}

    return {'label': label, 'or': or_results, 'auroc': auroc_results,
            'icu_frail': icu_frail, 'icu_stable': icu_stable,
            'chi2': chi2, 'pval': pv}

def main():
    log_file = init_log(WORK / "outputs", "step7_sensitivity_analysis")
    logging.info("=== Phase 6: Sensitivity Analysis ===")

    # Load features and clinical data
    df = pd.read_parquet(WORK / "outputs" / "features" / "features_1min.parquet")
    if 'PP' not in df.columns and 'SBP' in df.columns:
        df['PP'] = df['SBP'] - df['DBP']

    clinical_path = Path('/home/lxk/vitaldb/physionet.org/files/vitaldb/1.0.0/clinical_data.csv')
    clin = pd.read_csv(clinical_path)
    for col in ['age','opstart','opend','icu_days']:
        clin[col] = pd.to_numeric(clin[col], errors='coerce')
    clin['surgery_duration_min'] = (clin['opend'] - clin['opstart']) / 60.0
    clin['icu_label']   = (clin['icu_days'].fillna(0) > 0).astype(int)
    clin['death_label'] = pd.to_numeric(clin['death_inhosp'], errors='coerce').fillna(0).astype(int)
    clin['sex_male']    = (clin['sex'] == 'M').astype(int)
    clin['asa_3plus']   = (pd.to_numeric(clin['asa'], errors='coerce').fillna(0) >= 3).astype(int)
    clin['emop']        = pd.to_numeric(clin['emop'], errors='coerce').fillna(0).astype(int)
    clin['bmi']         = pd.to_numeric(clin['bmi'], errors='coerce')
    clin['age']         = pd.to_numeric(clin['age'], errors='coerce')

    scaler = joblib.load(WORK / "models" / "scaler.pkl")

    split_path = WORK / "outputs" / "metrics" / "train_test_split.json"
    with open(split_path) as f:
        split = json.load(f)

    out_dir = safe_path(WORK / "outputs" / "metrics")
    all_results = {}

    # ══ Analysis 1: K=3, Frail = highest MAP_cv (most unstable) — PRIMARY ══
    logging.info("\n\n══ PRIMARY: K=3, Frail = highest MAP_cv (most hemodynamically unstable) ══")
    summ3_cv = decode_with_K(3, df, scaler, frail_definition='highest_cv')
    res3_cv  = run_validation(summ3_cv, clin, split, "K3_highest_cv")
    all_results['K3_primary_highest_cv'] = res3_cv
    gc.collect()

    # ══ Analysis 2: K=3, Frail = lowest MAP ══
    logging.info("\n\n── K=3, Frail = lowest MAP ──")
    summ3_map = decode_with_K(3, df, scaler, frail_definition='lowest_MAP')
    res3_map  = run_validation(summ3_map, clin, split, "K3_lowest_MAP")
    all_results['K3_lowest_MAP'] = res3_map
    gc.collect()

    # ══ Analysis 3: K=4, Frail = highest MAP_cv ══
    logging.info("\n\n── K=4, Frail = highest MAP_cv ──")
    summ4_cv = decode_with_K(4, df, scaler, frail_definition='highest_cv')
    res4_cv  = run_validation(summ4_cv, clin, split, "K4_highest_cv")
    all_results['K4_highest_cv'] = res4_cv
    gc.collect()

    # ══ Analysis 4: K=4, Frail = lowest MAP ══
    logging.info("\n\n── K=4, Frail = lowest MAP ──")
    summ4_map = decode_with_K(4, df, scaler, frail_definition='lowest_MAP')
    res4_map  = run_validation(summ4_map, clin, split, "K4_lowest_MAP")
    all_results['K4_lowest_MAP'] = res4_map
    gc.collect()

    # ══ Save summary ══
    sens_path = safe_path(out_dir / "sensitivity_analysis.json")
    # Convert numpy types for JSON
    def to_py(obj):
        if isinstance(obj, (np.floating, float)): return float(obj)
        if isinstance(obj, (np.integer, int)):    return int(obj)
        if isinstance(obj, dict): return {k: to_py(v) for k, v in obj.items()}
        return obj
    with open(sens_path, 'w') as f:
        json.dump(to_py(all_results), f, indent=2)
    logging.info(f"\nSensitivity results saved → {sens_path}")

    # ══ Summary comparison table ══
    logging.info("\n\n══ SUMMARY TABLE ══")
    logging.info(f"{'Analysis':<30} {'OR(crude)':<12} {'P(crude)':<10} {'AUROC_Combined':<16} {'ICU_frail%':<12} {'ICU_stable%'}")
    for k, r in all_results.items():
        or_c  = r['or'].get('Crude', {})
        auc_c = r['auroc'].get('Combined', {})
        logging.info(f"  {k:<28} {or_c.get('OR', np.nan):<12.3f} {or_c.get('P', np.nan):<10.4f} "
                     f"{auc_c.get('AUROC', np.nan):<16.3f} {r['icu_frail']:<12.1%} {r['icu_stable']:.1%}")

    # ══ Save K=3 highest_cv summaries as new primary state_summaries ══
    primary_path = safe_path(out_dir / "state_summaries_K3_primary.csv")
    summ3_cv.to_csv(primary_path, index=False)
    logging.info(f"\nK=3 primary summaries saved → {primary_path}")

    # ══ Generate AUROC comparison figure (K=3 primary) ══
    logging.info("\nGenerating AUROC comparison figure for K=3 primary...")
    test_ids = set(split['test_ids'])
    df3 = summ3_cv.merge(clin[['caseid','age','sex_male','bmi','asa_3plus','emop','surgery_duration_min','icu_label']], on='caseid', how='inner')
    test_df3 = df3[df3['caseid'].isin(test_ids)].copy()
    train_df3 = df3[~df3['caseid'].isin(test_ids)].copy()
    test_y3  = test_df3['icu_label'].values

    fig, ax = plt.subplots(figsize=(6, 5))
    colors = {'Traditional':'#0072B2','HMM_only':'#D55E00','Combined':'#009E73'}
    feature_sets = {
        'Traditional': ['age','asa_3plus','surgery_duration_min'],
        'HMM_only':    ['frail_duration_min','ever_frail','n_transitions'],
        'Combined':    ['age','asa_3plus','surgery_duration_min','frail_duration_min','ever_frail','n_transitions'],
    }
    from sklearn.metrics import roc_curve
    for fname, feats in feature_sets.items():
        avail = [f for f in feats if f in train_df3.columns]
        tr = train_df3[avail].fillna(train_df3[avail].median())
        te = test_df3[avail].fillna(train_df3[avail].median())
        lr = LogisticRegression(max_iter=1000).fit(tr, train_df3['icu_label'])
        prob = lr.predict_proba(te)[:,1]
        fpr, tpr, _ = roc_curve(test_y3, prob)
        auc, lo, hi = bootstrap_auroc(test_y3, prob)
        ax.plot(fpr, tpr, color=colors[fname], linewidth=2,
                label=f"{fname} (AUC={auc:.3f}, 95%CI {lo:.3f}-{hi:.3f})")

    ax.plot([0,1],[0,1],'--', color='gray', linewidth=1)
    ax.set_xlabel('1 - Specificity', fontsize=12)
    ax.set_ylabel('Sensitivity', fontsize=12)
    ax.set_title('ROC Curves: K=3 HMM (primary analysis)', fontsize=13)
    ax.legend(fontsize=9)
    ax.grid(alpha=0.3)
    plt.tight_layout()
    roc_path = safe_path(WORK / "outputs" / "figures" / "roc_comparison_K3_primary.png")
    plt.savefig(roc_path, dpi=300, bbox_inches='tight')
    plt.close()
    logging.info(f"ROC plot saved → {roc_path}")

    logging.info("\nPhase 6 sensitivity analysis complete.")

if __name__ == "__main__":
    main()
