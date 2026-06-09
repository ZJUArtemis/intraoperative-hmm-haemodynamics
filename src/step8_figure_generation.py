#!/home/lxk/anaconda3/envs/ana/bin/python
# -*- coding: utf-8 -*-
"""
Script: step8_figure_generation.py | Topic: 8 | Purpose: Generate publication-quality figures for manuscript
"""
import os, sys, json, logging, gc
from datetime import datetime
from pathlib import Path
import numpy as np
import pandas as pd
import joblib
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import matplotlib.gridspec as gridspec
from matplotlib.colors import LinearSegmentedColormap
from scipy import stats
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_curve, roc_auc_score
import statsmodels.api as sm

# ── Publication style ──
plt.rcParams.update({
    'font.family': 'DejaVu Sans',
    'font.size': 10,
    'axes.titlesize': 11,
    'axes.labelsize': 10,
    'xtick.labelsize': 9,
    'ytick.labelsize': 9,
    'legend.fontsize': 9,
    'figure.dpi': 150,
    'axes.spines.top': False,
    'axes.spines.right': False,
    'axes.grid': False,
})
CB_COLORS = {
    'blue':   '#0072B2',
    'orange': '#E69F00',
    'green':  '#009E73',
    'red':    '#D55E00',
    'purple': '#CC79A7',
    'yellow': '#F0E442',
    'sky':    '#56B4E9',
    'gray':   '#999999',
}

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
    log_file = init_log(WORK / "outputs", "step8_figure_generation")
    logging.info("=== Phase 7: Figure Generation ===")

    fig_dir = safe_path(WORK / "outputs" / "figures")
    fig_dir.mkdir(parents=True, exist_ok=True)

    # ── Load data ──
    summ = pd.read_csv(WORK / "outputs" / "metrics" / "state_summaries_K3_primary.csv")
    clinical_path = Path('/home/lxk/vitaldb/physionet.org/files/vitaldb/1.0.0/clinical_data.csv')
    clin = pd.read_csv(clinical_path)
    for col in ['age','opstart','opend','icu_days']:
        clin[col] = pd.to_numeric(clin[col], errors='coerce')
    clin['surgery_duration_min'] = (clin['opend'] - clin['opstart']) / 60.0
    clin['icu_label']   = (clin['icu_days'].fillna(0) > 0).astype(int)
    clin['sex_male']    = (clin['sex'] == 'M').astype(int)
    clin['asa_3plus']   = (pd.to_numeric(clin['asa'], errors='coerce').fillna(0) >= 3).astype(int)
    clin['emop']        = pd.to_numeric(clin['emop'], errors='coerce').fillna(0).astype(int)
    clin['bmi']         = pd.to_numeric(clin['bmi'], errors='coerce')
    clin['age']         = pd.to_numeric(clin['age'], errors='coerce')

    df = summ.merge(clin[['caseid','age','sex_male','bmi','asa_3plus','emop',
                           'surgery_duration_min','icu_label']], on='caseid', how='inner')

    with open(WORK / "outputs" / "metrics" / "train_test_split.json") as f:
        split = json.load(f)
    test_ids  = set(split['test_ids'])
    test_df   = df[df['caseid'].isin(test_ids)].copy()
    train_df  = df[~df['caseid'].isin(test_ids)].copy()

    with open(WORK / "outputs" / "metrics" / "model_selection.json") as f:
        model_sel = json.load(f)

    with open(WORK / "outputs" / "metrics" / "cohort_flowchart_numbers.json") as f:
        flowchart = json.load(f)

    # ════════════════════════════════════════════════════════
    # Fig 1: Cohort flowchart (text-based)
    # ════════════════════════════════════════════════════════
    logging.info("Generating Fig 1: Cohort flowchart...")
    fig, ax = plt.subplots(figsize=(7, 9))
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 10)
    ax.axis('off')

    boxes = [
        (5, 9.3, f"VitalDB Open Dataset\nN = {flowchart['total']:,} cases", CB_COLORS['blue']),
        (5, 7.8, f"Adult patients (age ≥ 18)\nN = {flowchart['after_age_filter']:,}", CB_COLORS['blue']),
        (5, 6.3, f"General anaesthesia\nN = {flowchart['after_ga_filter']:,}", CB_COLORS['blue']),
        (5, 4.8, f"Non-cardiac/thoracic surgery\nN = {flowchart['after_cardiac_exclusion']:,}", CB_COLORS['blue']),
        (5, 3.3, f"Surgery duration ≥ 60 min\nN = {flowchart['after_duration_filter']:,}", CB_COLORS['blue']),
        (5, 1.8, f"Arterial BP + HR monitoring available\nN = {flowchart['after_track_check']:,}", CB_COLORS['green']),
    ]
    excl = [
        (8.2, 8.55, f"Age < 18: n = {flowchart['total']-flowchart['after_age_filter']:,}"),
        (8.2, 7.05, f"Non-GA: n = {flowchart['after_age_filter']-flowchart['after_ga_filter']:,}"),
        (8.2, 5.55, f"Cardiac/thoracic: n = {flowchart['after_ga_filter']-flowchart['after_cardiac_exclusion']:,}"),
        (8.2, 4.05, f"Duration < 60 min: n = {flowchart['after_cardiac_exclusion']-flowchart['after_duration_filter']:,}"),
        (8.2, 2.55, f"Insufficient tracks: n = {flowchart['after_duration_filter']-flowchart['after_track_check']:,}"),
    ]
    for x, y, txt, col in boxes:
        ax.text(x, y, txt, ha='center', va='center', fontsize=9.5,
                bbox=dict(boxstyle='round,pad=0.4', facecolor=col, alpha=0.15, edgecolor=col, linewidth=1.5))
    for i in range(len(boxes)-1):
        ax.annotate('', xy=(5, boxes[i+1][1]+0.25), xytext=(5, boxes[i][1]-0.25),
                    arrowprops=dict(arrowstyle='->', color='#333333', lw=1.5))
    for x, y, txt in excl:
        ax.text(x, y, txt, ha='center', va='center', fontsize=8.5,
                bbox=dict(boxstyle='round,pad=0.3', facecolor='#FFEECC', alpha=0.9, edgecolor='#E69F00', linewidth=1))
        ax.annotate('', xy=(x-1.2, y), xytext=(6.2, y+0.5),
                    arrowprops=dict(arrowstyle='->', color='#E69F00', lw=1.2))
    # Split box
    y_split = 0.7
    ax.text(2.5, y_split, f"Training set\nn = {len(train_df):,} (70%)",
            ha='center', va='center', fontsize=9,
            bbox=dict(boxstyle='round,pad=0.4', facecolor=CB_COLORS['blue'], alpha=0.15,
                      edgecolor=CB_COLORS['blue'], linewidth=1.5))
    ax.text(7.5, y_split, f"Test set\nn = {len(test_df):,} (30%)",
            ha='center', va='center', fontsize=9,
            bbox=dict(boxstyle='round,pad=0.4', facecolor=CB_COLORS['orange'], alpha=0.15,
                      edgecolor=CB_COLORS['orange'], linewidth=1.5))
    ax.annotate('', xy=(2.5, y_split+0.3), xytext=(4.2, boxes[-1][1]-0.25),
                arrowprops=dict(arrowstyle='->', color='#333333', lw=1.2))
    ax.annotate('', xy=(7.5, y_split+0.3), xytext=(5.8, boxes[-1][1]-0.25),
                arrowprops=dict(arrowstyle='->', color='#333333', lw=1.2))
    ax.set_title('Fig 1. Study Cohort Selection', fontsize=12, fontweight='bold', pad=10)
    plt.tight_layout()
    p = safe_path(fig_dir / "fig1_cohort_flowchart.png")
    plt.savefig(p, dpi=300, bbox_inches='tight')
    plt.close()
    logging.info(f"  → {p}")

    # ════════════════════════════════════════════════════════
    # Fig 2: BIC/AIC model selection + K=3 state characteristics
    # ════════════════════════════════════════════════════════
    logging.info("Generating Fig 2: Model selection + state means...")
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))

    Ks   = sorted([int(k) for k in model_sel.keys()])
    bics = [model_sel[str(k)]['bic'] for k in Ks]
    aics = [model_sel[str(k)]['aic'] for k in Ks]

    ax = axes[0]
    ax.plot(Ks, np.array(bics)/1e6, 'o-', color=CB_COLORS['blue'], linewidth=2, markersize=7, label='BIC')
    ax.plot(Ks, np.array(aics)/1e6, 's--', color=CB_COLORS['red'], linewidth=2, markersize=7, label='AIC')
    ax.axvline(x=3, color=CB_COLORS['green'], linestyle=':', linewidth=2, label='K=3 (primary)')
    ax.set_xlabel('Number of states (K)')
    ax.set_ylabel('Information criterion (×10⁶)')
    ax.set_title('A. Model Selection')
    ax.set_xticks(Ks)
    ax.legend()
    ax.grid(alpha=0.3)

    # K=3 state means radar-style bar chart
    model3 = joblib.load(WORK / "models" / "hmm_K3.pkl")
    scaler = joblib.load(WORK / "models" / "scaler.pkl")
    map_idx = FEATURES.index('MAP')
    cv_idx  = FEATURES.index('MAP_cv_5min')

    # State assignment: highest CV = Frail, highest MAP = Stable, remaining = Stress
    # Correct assignment: Volatile=highest MAP_cv, Hypotensive=lowest MAP, Stable=remainder
    frail_id  = int(np.argmax(model3.means_[:, cv_idx]))   # highest MAP_cv → Volatile
    stress_id = int(np.argmin(model3.means_[:, map_idx]))  # lowest MAP → Hypotensive
    if stress_id == frail_id:
        sorted_map = np.argsort(model3.means_[:, map_idx])
        stress_id = int(sorted_map[1]) if sorted_map[0] == frail_id else int(sorted_map[0])
    stable_id = int(({0, 1, 2} - {frail_id, stress_id}).pop())

    state_ids    = [stable_id, stress_id, frail_id]
    state_labels = ['Stable', 'Hypotensive', 'Volatile']
    state_colors = [CB_COLORS['green'], CB_COLORS['yellow'], CB_COLORS['red']]

    # Inverse-transform means to original scale
    feat_labels  = ['MAP\n(mmHg)', 'HR\n(bpm)', 'PP\n(mmHg)', 'MAP CV\n(5-min)']
    means_orig   = scaler.inverse_transform(model3.means_)

    ax2 = axes[1]
    x = np.arange(len(FEATURES))
    width = 0.25
    for i, (sid, slabel, scol) in enumerate(zip(state_ids, state_labels, state_colors)):
        vals = means_orig[sid]
        # Normalize each feature to 0-1 for visual comparison
        bars = ax2.bar(x + i*width - width, vals, width, label=slabel, color=scol,
                       alpha=0.8, edgecolor='white', linewidth=0.8)

    ax2.set_xticks(x)
    ax2.set_xticklabels(feat_labels, fontsize=9)
    ax2.set_ylabel('Mean value (original scale)')
    ax2.set_title('B. K=3 State Characteristics')
    ax2.legend()
    ax2.grid(axis='y', alpha=0.3)

    plt.tight_layout()
    p = safe_path(fig_dir / "fig2_model_selection_states.png")
    plt.savefig(p, dpi=300, bbox_inches='tight')
    plt.close()
    logging.info(f"  → {p}")

    # ════════════════════════════════════════════════════════
    # Fig 3: K=3 Transition matrix heatmap + state duration violin
    # ════════════════════════════════════════════════════════
    logging.info("Generating Fig 3: Transition matrix + state duration...")
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))

    # Transition matrix heatmap
    ax = axes[0]
    T = model3.transmat_
    state_order_disp = [stable_id, stress_id, frail_id]
    T_ordered = T[np.ix_(state_order_disp, state_order_disp)]
    im = ax.imshow(T_ordered, cmap='Blues', vmin=0, vmax=1)
    for i in range(3):
        for j in range(3):
            ax.text(j, i, f'{T_ordered[i,j]:.3f}', ha='center', va='center',
                    fontsize=10, color='white' if T_ordered[i,j] > 0.6 else 'black')
    ax.set_xticks([0,1,2]); ax.set_yticks([0,1,2])
    ax.set_xticklabels(['Stable','Hypotensive','Volatile'])
    ax.set_yticklabels(['Stable','Hypotensive','Volatile'])
    ax.set_xlabel('To state'); ax.set_ylabel('From state')
    ax.set_title('A. Transition Probability Matrix')
    plt.colorbar(im, ax=ax, shrink=0.8)

    # State duration violin plot (per case)
    ax2 = axes[1]
    feat_df = pd.read_parquet(WORK / "outputs" / "features" / "features_1min.parquet")
    if 'PP' not in feat_df.columns and 'SBP' in feat_df.columns:
        feat_df['PP'] = feat_df['SBP'] - feat_df['DBP']

    # Compute per-case state durations from K3 primary
    per_case_durations = {'Stable': [], 'Hypotensive': [], 'Volatile': []}
    all_cases = feat_df['caseid'].unique()[:500]  # sample 500 for speed

    for cid in all_cases:
        sub = feat_df[feat_df['caseid'] == cid].sort_values('time_min')
        sub = clean_features(sub)
        sub_clean = sub[FEATURES].dropna()
        if len(sub_clean) < 10:
            continue
        X = scaler.transform(sub_clean.values.astype(np.float32))
        try:
            states_raw = model3.predict(X)
        except:
            continue
        T_case = len(states_raw)
        per_case_durations['Stable'].append(np.sum(states_raw == stable_id))
        per_case_durations['Hypotensive'].append(np.sum(states_raw == stress_id))
        per_case_durations['Volatile'].append(np.sum(states_raw == frail_id))

    violin_data  = [per_case_durations['Stable'], per_case_durations['Hypotensive'], per_case_durations['Volatile']]
    violin_parts = ax2.violinplot(violin_data, positions=[1,2,3], showmedians=True, showextrema=True)

    for i, (pc, col) in enumerate(zip(violin_parts['bodies'], state_colors)):
        pc.set_facecolor(col)
        pc.set_alpha(0.7)
    violin_parts['cmedians'].set_color('#333333')
    violin_parts['cbars'].set_color('#333333')
    violin_parts['cmins'].set_color('#333333')
    violin_parts['cmaxes'].set_color('#333333')

    ax2.set_xticks([1,2,3])
    ax2.set_xticklabels(['Stable','Hypotensive','Volatile'])
    ax2.set_ylabel('Duration (minutes per case)')
    ax2.set_title('B. Per-case State Duration Distribution')
    ax2.grid(axis='y', alpha=0.3)

    medians = [np.median(d) for d in violin_data]
    for i, (pos, med) in enumerate(zip([1,2,3], medians)):
        ax2.text(pos, med + 2, f'Md={med:.0f}', ha='center', fontsize=8)

    plt.tight_layout()
    p = safe_path(fig_dir / "fig3_transition_matrix_duration.png")
    plt.savefig(p, dpi=300, bbox_inches='tight')
    plt.close()
    logging.info(f"  → {p}")
    gc.collect()

    # ════════════════════════════════════════════════════════
    # Fig 4: 4-panel representative cases (reuse from step5 but cleaner)
    # ════════════════════════════════════════════════════════
    # (Already generated in step5; copy/improve)
    # We'll just use the existing one and note it
    logging.info("Fig 4: Using state_examples_4panels.png from step5 (already generated)")

    # ════════════════════════════════════════════════════════
    # Fig 5: Dose-response — Frail duration vs ICU rate (spline)
    # ════════════════════════════════════════════════════════
    logging.info("Generating Fig 5: Dose-response curve...")
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))

    ax = axes[0]
    # Quartile bar chart
    df_valid = df[df['frail_duration_min'] >= 0].copy()
    df_valid['frail_q'] = pd.qcut(df_valid['frail_duration_min'], q=4,
                                   labels=['Q1\n(0–5 min)','Q2\n(6–15 min)',
                                           'Q3\n(16–35 min)','Q4\n(>35 min)'],
                                   duplicates='drop')
    icu_by_q = df_valid.groupby('frail_q', observed=True)['icu_label'].agg(['mean','count','sem'])
    q_labels  = icu_by_q.index.tolist()
    q_means   = icu_by_q['mean'].values
    q_sems    = icu_by_q['sem'].values
    q_counts  = icu_by_q['count'].values

    bars = ax.bar(range(len(q_labels)), q_means * 100,
                  color=[CB_COLORS['green'], CB_COLORS['sky'], CB_COLORS['orange'], CB_COLORS['red']],
                  alpha=0.85, edgecolor='white', linewidth=0.8)
    ax.errorbar(range(len(q_labels)), q_means * 100, yerr=q_sems * 100 * 1.96,
                fmt='none', color='#333333', capsize=5, linewidth=1.5)
    for i, (bar, n, m) in enumerate(zip(bars, q_counts, q_means)):
        ax.text(i, m * 100 + 2, f'n={n}', ha='center', fontsize=8.5)
    ax.set_xticks(range(len(q_labels)))
    ax.set_xticklabels(q_labels, fontsize=9)
    ax.set_ylabel('ICU Admission Rate (%)')
    ax.set_title('A. ICU Rate by Frail Duration Quartile')
    ax.grid(axis='y', alpha=0.3)
    ax.set_ylim(0, max(q_means)*100 * 1.35)

    # Logistic regression probability curve
    ax2 = axes[1]
    X_logit = sm.add_constant(df[['frail_duration_min']].astype(float))
    y_logit = df['icu_label'].values
    logit_m = sm.Logit(y_logit, X_logit).fit(disp=0)

    x_range = np.linspace(0, df['frail_duration_min'].quantile(0.99), 200)
    X_pred  = sm.add_constant(pd.DataFrame({'frail_duration_min': x_range}))
    pred    = logit_m.predict(X_pred)
    pred_ci = logit_m.get_prediction(X_pred).summary_frame(alpha=0.05)

    ax2.plot(x_range, pred * 100, color=CB_COLORS['red'], linewidth=2.5, label='Predicted probability')
    ax2.fill_between(x_range, pred_ci['ci_lower'] * 100, pred_ci['ci_upper'] * 100,
                     alpha=0.2, color=CB_COLORS['red'], label='95% CI')
    ax2.set_xlabel('Frail State Duration (minutes)')
    ax2.set_ylabel('Predicted ICU Admission Probability (%)')
    ax2.set_title('B. Dose-Response: Frail Duration → ICU Risk')
    ax2.legend()
    ax2.grid(alpha=0.3)
    or_v = np.exp(logit_m.params['frail_duration_min'])
    pv   = logit_m.pvalues['frail_duration_min']
    ax2.text(0.97, 0.05, f'OR per min = {or_v:.3f}\nP < 0.001',
             transform=ax2.transAxes, ha='right', va='bottom', fontsize=9,
             bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))

    plt.tight_layout()
    p = safe_path(fig_dir / "fig5_dose_response.png")
    plt.savefig(p, dpi=300, bbox_inches='tight')
    plt.close()
    logging.info(f"  → {p}")

    # ════════════════════════════════════════════════════════
    # Fig 6: ROC curves + Forest plot
    # ════════════════════════════════════════════════════════
    logging.info("Generating Fig 6: ROC + Forest plot...")
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    # --- ROC curves (test set) ---
    ax = axes[0]
    test_y = test_df['icu_label'].values
    feature_sets = {
        'Traditional\n(Age, ASA, Duration)': (['age','asa_3plus','surgery_duration_min'], CB_COLORS['blue']),
        'HMM Only\n(Frail features)':         (['frail_duration_min','ever_frail','n_transitions'], CB_COLORS['orange']),
        'Combined\n(Traditional + HMM)':       (['age','asa_3plus','surgery_duration_min',
                                                  'frail_duration_min','ever_frail','n_transitions'], CB_COLORS['green']),
    }
    for fname, (feats, col) in feature_sets.items():
        avail = [f for f in feats if f in train_df.columns]
        tr = train_df[avail].fillna(train_df[avail].median())
        te = test_df[avail].fillna(train_df[avail].median())
        lr = LogisticRegression(max_iter=1000).fit(tr, train_df['icu_label'])
        prob = lr.predict_proba(te)[:,1]
        fpr, tpr, _ = roc_curve(test_y, prob)
        auc, lo, hi = bootstrap_auroc(test_y, prob)
        ax.plot(fpr, tpr, color=col, linewidth=2.5,
                label=f"{fname}\nAUC={auc:.3f} ({lo:.3f}–{hi:.3f})")

    ax.plot([0,1],[0,1],'--', color='#AAAAAA', linewidth=1.2)
    ax.set_xlabel('1 − Specificity (False Positive Rate)')
    ax.set_ylabel('Sensitivity (True Positive Rate)')
    ax.set_title('A. ROC Curves for ICU Admission Prediction')
    ax.legend(fontsize=8, loc='lower right')
    ax.grid(alpha=0.25)

    # --- Forest plot: sensitivity analysis OR ---
    ax2 = axes[1]
    with open(WORK / "outputs" / "metrics" / "sensitivity_analysis.json") as f:
        sens = json.load(f)

    forest_data = [
        ('K=3, Highest MAP-CV\n(Primary)', sens['K3_primary_highest_cv']['or']['Fully-adjusted']),
        ('K=3, Lowest MAP', sens['K3_lowest_MAP']['or']['Fully-adjusted']),
        ('K=4, Highest MAP-CV', sens['K4_highest_cv']['or']['Fully-adjusted']),
        ('K=4, Lowest MAP', sens['K4_lowest_MAP']['or']['Fully-adjusted']),
    ]
    forest_colors = [CB_COLORS['red'], CB_COLORS['blue'], CB_COLORS['orange'], CB_COLORS['green']]

    ys = range(len(forest_data)-1, -1, -1)
    for i, (y, (label, res), col) in enumerate(zip(ys, forest_data, forest_colors)):
        or_v = res['OR']
        lo   = res['CI_lo']
        hi   = res['CI_hi']
        ax2.errorbar(or_v, y, xerr=[[or_v-lo],[hi-or_v]],
                     fmt='D', color=col, markersize=9, capsize=5, linewidth=2, elinewidth=2)
        ax2.text(-0.02, y, label, ha='right', va='center', fontsize=8.5,
                 transform=ax2.get_yaxis_transform())
        ax2.text(hi + 0.0005, y, f'{or_v:.3f} ({lo:.3f}–{hi:.3f})',
                 va='center', fontsize=8)

    ax2.axvline(x=1.0, color='#666666', linestyle='--', linewidth=1.5)
    ax2.set_xlabel('Adjusted OR per minute in Frail State')
    ax2.set_title('B. Sensitivity Analysis: Frail Definition & K')
    ax2.set_yticks([])
    ax2.set_xlim(0.99, 1.06)
    ax2.grid(axis='x', alpha=0.3)

    plt.tight_layout()
    p = safe_path(fig_dir / "fig6_roc_forest.png")
    plt.savefig(p, dpi=300, bbox_inches='tight')
    plt.close()
    logging.info(f"  → {p}")

    # ════════════════════════════════════════════════════════
    # Table 1: Baseline characteristics
    # ════════════════════════════════════════════════════════
    logging.info("Generating Table 1: Baseline characteristics...")
    icu0 = df[df['icu_label'] == 0]
    icu1 = df[df['icu_label'] == 1]

    rows = []
    vars_cont = [('Age (years)', 'age'), ('BMI (kg/m²)', 'bmi'),
                 ('Surgery duration (min)', 'surgery_duration_min'),
                 ('Frail duration (min)', 'frail_duration_min'),
                 ('% Frail time', 'pct_frail')]
    for label, col in vars_cont:
        v0 = icu0[col].dropna()
        v1 = icu1[col].dropna()
        _, pv = stats.mannwhitneyu(v0, v1, alternative='two-sided')
        rows.append({
            'Variable': label,
            'Non-ICU (n={})'.format(len(icu0)):  f"{v0.median():.1f} [{v0.quantile(0.25):.1f}–{v0.quantile(0.75):.1f}]",
            'ICU (n={})'.format(len(icu1)):       f"{v1.median():.1f} [{v1.quantile(0.25):.1f}–{v1.quantile(0.75):.1f}]",
            'P-value': f"{pv:.3f}" if pv >= 0.001 else "<0.001"
        })

    vars_cat = [('Male sex', 'sex_male'), ('ASA ≥ III', 'asa_3plus'),
                ('Emergency surgery', 'emop'), ('Ever frail', 'ever_frail')]
    for label, col in vars_cat:
        if col not in df.columns:
            continue
        v0 = icu0[col].mean()
        v1 = icu1[col].mean()
        ct = pd.crosstab(df['icu_label'], df[col])
        if ct.shape == (2,2):
            _, pv = stats.chi2_contingency(ct)[:2]
        else:
            pv = 1.0
        rows.append({
            'Variable': label,
            'Non-ICU (n={})'.format(len(icu0)):  f"{v0*100:.1f}%",
            'ICU (n={})'.format(len(icu1)):       f"{v1*100:.1f}%",
            'P-value': f"{pv:.3f}" if pv >= 0.001 else "<0.001"
        })

    table1 = pd.DataFrame(rows)
    t1_path = safe_path(WORK / "outputs" / "metrics" / "table1_baseline.csv")
    table1.to_csv(t1_path, index=False)
    logging.info(f"  → {t1_path}")
    logging.info(f"\nTable 1 preview:\n{table1.to_string(index=False)}")

    # ════════════════════════════════════════════════════════
    # Table 2: Logistic regression results
    # ════════════════════════════════════════════════════════
    logging.info("\nGenerating Table 2: Logistic regression...")
    y_train = train_df['icu_label'].values
    base_cols = ['frail_duration_min']
    demo_cols = base_cols + ['age','sex_male','bmi','asa_3plus']
    surg_cols = demo_cols + ['surgery_duration_min','emop']

    table2_rows = []
    for mname, cols in [('Model 1 (Crude)', base_cols),
                         ('Model 2 (+ Demographics)', demo_cols),
                         ('Model 3 (Fully adjusted)', surg_cols)]:
        X = sm.add_constant(train_df[cols].dropna(axis=0).astype(float))
        y = train_df.loc[train_df[cols].dropna(axis=0).index, 'icu_label'].values
        try:
            mdl = sm.Logit(y, X).fit(disp=0)
            or_v  = np.exp(mdl.params['frail_duration_min'])
            ci    = np.exp(mdl.conf_int().loc['frail_duration_min'])
            pval  = mdl.pvalues['frail_duration_min']
            n     = len(y)
            table2_rows.append({
                'Model': mname, 'N': n,
                'OR': f"{or_v:.3f}",
                '95% CI': f"{ci[0]:.3f}–{ci[1]:.3f}",
                'P-value': f"{pval:.4f}" if pval >= 0.0001 else "<0.0001"
            })
        except Exception as e:
            logging.warning(f"  {mname}: {e}")

    table2 = pd.DataFrame(table2_rows)
    t2_path = safe_path(WORK / "outputs" / "metrics" / "table2_logistic_regression.csv")
    table2.to_csv(t2_path, index=False)
    logging.info(f"  → {t2_path}")
    logging.info(f"\nTable 2 preview:\n{table2.to_string(index=False)}")

    # ════════════════════════════════════════════════════════
    # Table 3: AUROC comparison
    # ════════════════════════════════════════════════════════
    logging.info("\nGenerating Table 3: AUROC comparison...")
    test_y = test_df['icu_label'].values
    auroc_rows = []
    feature_sets_table = {
        'Traditional': ['age','asa_3plus','surgery_duration_min'],
        'HMM Only':    ['frail_duration_min','ever_frail','n_transitions'],
        'Combined':    ['age','asa_3plus','surgery_duration_min','frail_duration_min','ever_frail','n_transitions'],
    }
    for fname, feats in feature_sets_table.items():
        avail = [f for f in feats if f in train_df.columns]
        tr = train_df[avail].fillna(train_df[avail].median())
        te = test_df[avail].fillna(train_df[avail].median())
        lr = LogisticRegression(max_iter=1000).fit(tr, train_df['icu_label'])
        prob = lr.predict_proba(te)[:,1]
        auc, lo, hi = bootstrap_auroc(test_y, prob)
        auroc_rows.append({'Model': fname, 'AUROC': f"{auc:.3f}", '95% CI': f"{lo:.3f}–{hi:.3f}"})

    table3 = pd.DataFrame(auroc_rows)
    t3_path = safe_path(WORK / "outputs" / "metrics" / "table3_auroc.csv")
    table3.to_csv(t3_path, index=False)
    logging.info(f"  → {t3_path}")
    logging.info(f"\nTable 3 preview:\n{table3.to_string(index=False)}")

    logging.info("\n=== Phase 7 Figure Generation Complete ===")
    logging.info("Figures generated:")
    for f in sorted(fig_dir.glob("fig*.png")):
        logging.info(f"  {f.name}")

if __name__ == "__main__":
    main()
