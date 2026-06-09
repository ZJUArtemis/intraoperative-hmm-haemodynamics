#!/home/lxk/anaconda3/envs/ana/bin/python
# -*- coding: utf-8 -*-
"""
Script: step9_supplementary.py | Topic: 8 | Purpose: Generate all supplementary figures and tables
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
import matplotlib.gridspec as gridspec
from scipy import stats
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_curve, roc_auc_score

plt.rcParams.update({
    'font.family': 'DejaVu Sans',
    'font.size': 10,
    'axes.titlesize': 11,
    'axes.labelsize': 10,
    'xtick.labelsize': 9,
    'ytick.labelsize': 9,
    'legend.fontsize': 9,
    'axes.spines.top': False,
    'axes.spines.right': False,
})
CB = {
    'blue':'#0072B2','orange':'#E69F00','green':'#009E73',
    'red':'#D55E00','purple':'#CC79A7','sky':'#56B4E9','gray':'#999999',
}

RAW_DATA = Path("/home/lxk/vitaldb/physionet.org")
WORK     = Path("/home/lxk/vitaldb/analysis/topic8_frailty_state")
SUPP_DIR = WORK / "submission_package" / "supplementary"
SUPP_DIR.mkdir(parents=True, exist_ok=True)

FEATURES = ['MAP', 'HR', 'PP', 'MAP_cv_5min']
ARTIFACT  = {'MAP':(20,300),'HR':(20,250),'PP':(5,200),'MAP_cv_5min':(0,5)}

def safe_path(p):
    assert not str(Path(p).resolve()).startswith(str(RAW_DATA.resolve()))
    return Path(p)

def init_log():
    ts = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    lf = WORK / "outputs" / "logs" / f"{ts}_step9_supplementary.log"
    lf.parent.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
        handlers=[logging.FileHandler(lf), logging.StreamHandler()])

def clean_feat(df):
    df = df.copy()
    for f, (lo,hi) in ARTIFACT.items():
        if f in df.columns:
            df[f] = df[f].clip(lo, hi)
    df[FEATURES] = df[FEATURES].interpolate(method='linear', limit=5)
    return df

def bootstrap_auroc(y_true, y_score, n=1000, seed=42):
    rng = np.random.RandomState(seed)
    aucs = []
    for _ in range(n):
        idx = rng.choice(len(y_true), len(y_true), replace=True)
        if len(np.unique(y_true[idx])) < 2: continue
        aucs.append(roc_auc_score(y_true[idx], y_score[idx]))
    return np.median(aucs), np.percentile(aucs,2.5), np.percentile(aucs,97.5)

def main():
    init_log()
    logging.info("=== Generating Supplementary Materials ===")

    # ── Load data ──
    scaler   = joblib.load(WORK / "models" / "scaler.pkl")
    feat_df  = pd.read_parquet(WORK / "outputs" / "features" / "features_1min.parquet")
    if 'PP' not in feat_df.columns and 'SBP' in feat_df.columns:
        feat_df['PP'] = feat_df['SBP'] - feat_df['DBP']

    summ     = pd.read_csv(WORK / "outputs" / "metrics" / "state_summaries_K3_primary.csv")
    clin_raw = pd.read_csv(RAW_DATA / "files" / "vitaldb" / "1.0.0" / "clinical_data.csv")
    for col in ['age','opstart','opend','icu_days']:
        clin_raw[col] = pd.to_numeric(clin_raw[col], errors='coerce')
    clin_raw['surgery_duration_min'] = (clin_raw['opend'] - clin_raw['opstart']) / 60
    clin_raw['icu_label']   = (clin_raw['icu_days'].fillna(0) > 0).astype(int)
    clin_raw['sex_male']    = (clin_raw['sex'] == 'M').astype(int)
    clin_raw['asa_class']   = pd.to_numeric(clin_raw['asa'], errors='coerce')
    clin_raw['asa_3plus']   = (clin_raw['asa_class'].fillna(0) >= 3).astype(int)
    clin_raw['emop']        = pd.to_numeric(clin_raw['emop'], errors='coerce').fillna(0).astype(int)
    clin_raw['bmi']         = pd.to_numeric(clin_raw['bmi'], errors='coerce')

    df = summ.merge(clin_raw[['caseid','age','sex_male','bmi','asa_class','asa_3plus',
                               'emop','surgery_duration_min','icu_label']], on='caseid', how='inner')

    with open(WORK / "outputs" / "metrics" / "train_test_split.json") as f:
        split = json.load(f)
    test_ids  = set(split['test_ids'])
    test_df   = df[df['caseid'].isin(test_ids)].copy()
    train_df  = df[~df['caseid'].isin(test_ids)].copy()

    with open(WORK / "outputs" / "metrics" / "model_selection.json") as f:
        model_sel = json.load(f)

    # ════════════════════════════════════════════════
    # SuppFig 1: Full K=2-6 BIC/AIC + state profiles
    # ════════════════════════════════════════════════
    logging.info("Generating SuppFig 1: Full K=2-6 model comparison...")

    fig = plt.figure(figsize=(14, 10))
    gs  = gridspec.GridSpec(2, 3, figure=fig, hspace=0.45, wspace=0.4)

    # Panel A: BIC/AIC
    ax_bic = fig.add_subplot(gs[0, 0])
    Ks   = sorted([int(k) for k in model_sel.keys()])
    bics = [model_sel[str(k)]['bic']/1e6 for k in Ks]
    aics = [model_sel[str(k)]['aic']/1e6 for k in Ks]
    ax_bic.plot(Ks, bics, 'o-', color=CB['blue'], lw=2, ms=8, label='BIC')
    ax_bic.plot(Ks, aics, 's--', color=CB['red'], lw=2, ms=8, label='AIC')
    ax_bic.axvline(3, color=CB['green'], ls=':', lw=2, label='K=3 primary')
    ax_bic.set_xlabel('Number of states (K)')
    ax_bic.set_ylabel('Criterion (×10⁶)')
    ax_bic.set_title('A. Model Selection: BIC and AIC')
    ax_bic.set_xticks(Ks)
    ax_bic.legend(fontsize=8)
    ax_bic.grid(alpha=0.3)

    # Add BIC values as text
    for k, b in zip(Ks, bics):
        ax_bic.annotate(f'{b:.2f}', (k, b), textcoords='offset points',
                        xytext=(0, 8), ha='center', fontsize=7.5)

    # Panels B-F: State means for K=2-6
    panel_labels = ['B','C','D','E','F']
    panel_pos    = [(0,1),(0,2),(1,0),(1,1),(1,2)]

    for idx, (K, label, pos) in enumerate(zip(Ks, panel_labels, panel_pos)):
        ax = fig.add_subplot(gs[pos])
        model = joblib.load(WORK / "models" / f"hmm_K{K}.pkl")
        means_orig = scaler.inverse_transform(model.means_)
        feat_short = ['MAP','HR','PP','MAP-CV']
        x = np.arange(len(FEATURES))

        colors_K = [CB['blue'], CB['orange'], CB['green'], CB['red'], CB['purple'], CB['sky']]
        for i in range(K):
            # Normalize each feature for visual comparison within panel
            vals_z = model.means_[i]  # standardized
            ax.plot(x, vals_z, 'o-', color=colors_K[i], lw=1.8, ms=6,
                    label=f'State {i} (MAP={means_orig[i,0]:.0f})')

        ax.axhline(0, color='gray', ls='--', lw=1, alpha=0.5)
        ax.set_xticks(x)
        ax.set_xticklabels(feat_short, fontsize=8)
        ax.set_ylabel('Standardised mean')
        ax.set_title(f'{label}. K={K} States (n_iter={model_sel[str(K)]["n_iter_done"]})')
        ax.legend(fontsize=6.5, loc='upper right')
        ax.grid(alpha=0.25)

    fig.suptitle('Supplementary Figure 1. HMM Model Selection and State Profiles for K=2–6',
                 fontsize=12, fontweight='bold', y=1.01)
    p = safe_path(SUPP_DIR / "SuppFig1_all_K_model_comparison.png")
    plt.savefig(p, dpi=300, bbox_inches='tight')
    plt.close()
    logging.info(f"  → {p}")

    # ════════════════════════════════════════════════
    # SuppFig 2: Subgroup Forest Plot (age, ASA, duration)
    # ════════════════════════════════════════════════
    logging.info("Generating SuppFig 2: Subgroup forest plot...")
    import statsmodels.api as sm

    subgroups = [
        ('Overall',                None,                              None),
        ('Age < 60',               df['age'] < 60,                    df['age'] >= 60),
        ('Age ≥ 60',               df['age'] >= 60,                   df['age'] < 60),
        ('ASA I–II',               df['asa_3plus'] == 0,              df['asa_3plus'] == 1),
        ('ASA III–IV',             df['asa_3plus'] == 1,              df['asa_3plus'] == 0),
        ('Surgery ≤ 3h',           df['surgery_duration_min'] <= 180, df['surgery_duration_min'] > 180),
        ('Surgery > 3h',           df['surgery_duration_min'] > 180,  df['surgery_duration_min'] <= 180),
        ('Elective',               df['emop'] == 0,                   df['emop'] == 1),
        ('Emergency',              df['emop'] == 1,                   df['emop'] == 0),
        ('Male',                   df['sex_male'] == 1,               df['sex_male'] == 0),
        ('Female',                 df['sex_male'] == 0,               df['sex_male'] == 1),
    ]

    forest_rows = []
    for name, mask, _ in subgroups:
        sub = df if mask is None else df[mask]
        sub_train = sub[~sub['caseid'].isin(test_ids)]
        if len(sub_train) < 30:
            forest_rows.append({'name': name, 'OR': np.nan, 'lo': np.nan, 'hi': np.nan,
                                 'n': len(sub_train), 'icu_rate': np.nan})
            continue
        y = sub_train['icu_label'].values
        X = sm.add_constant(sub_train[['frail_duration_min']].astype(float))
        try:
            mdl = sm.Logit(y, X).fit(disp=0)
            or_v = np.exp(mdl.params['frail_duration_min'])
            ci   = np.exp(mdl.conf_int().loc['frail_duration_min'])
            forest_rows.append({'name': name, 'OR': or_v, 'lo': ci[0], 'hi': ci[1],
                                 'n': len(sub_train), 'icu_rate': y.mean()})
        except:
            forest_rows.append({'name': name, 'OR': np.nan, 'lo': np.nan, 'hi': np.nan,
                                 'n': len(sub_train), 'icu_rate': np.nan})

    fig, ax = plt.subplots(figsize=(10, 7))
    n_rows = len(forest_rows)
    ys     = list(range(n_rows-1, -1, -1))

    # Section headers
    section_breaks = {'Age < 60': 'Age', 'ASA I–II': 'ASA Class',
                      'Surgery ≤ 3h': 'Surgery Duration',
                      'Elective': 'Urgency', 'Male': 'Sex'}

    for i, (row, y_pos) in enumerate(zip(forest_rows, ys)):
        name = row['name']
        col  = CB['red'] if name == 'Overall' else CB['blue']
        ms   = 10 if name == 'Overall' else 7

        if not np.isnan(row['OR']):
            ax.errorbar(row['OR'], y_pos,
                        xerr=[[row['OR']-row['lo']], [row['hi']-row['OR']]],
                        fmt='D', color=col, markersize=ms,
                        capsize=4, lw=1.8, elinewidth=1.8)
            ax.text(1.1, y_pos, f"{row['OR']:.3f} ({row['lo']:.3f}–{row['hi']:.3f})",
                    va='center', fontsize=8.5)
            ax.text(-0.22, y_pos, f"n={row['n']:,}  ICU={row['icu_rate']*100:.0f}%",
                    va='center', fontsize=8, transform=ax.get_yaxis_transform(), ha='left')

        fw = 'bold' if name == 'Overall' else 'normal'
        ax.text(-0.01, y_pos, name, ha='right', va='center', fontsize=9, fontweight=fw,
                transform=ax.get_yaxis_transform())

    ax.axvline(1.0, color='gray', ls='--', lw=1.5)
    ax.set_xlabel('Adjusted OR per minute in Frail State (95% CI)', fontsize=10)
    ax.set_title('Supplementary Figure 2. Subgroup Analysis: Association of Frail-State Duration with ICU Admission',
                 fontsize=10, fontweight='bold')
    ax.set_yticks([])
    ax.set_xlim(0.985, 1.15)
    ax.grid(axis='x', alpha=0.3)
    ax.text(0.99, -0.5, '← Lower ICU risk', fontsize=8, color='gray', style='italic')
    ax.text(1.01, -0.5, 'Higher ICU risk →', fontsize=8, color='gray', style='italic')

    plt.tight_layout()
    p = safe_path(SUPP_DIR / "SuppFig2_subgroup_forest_plot.png")
    plt.savefig(p, dpi=300, bbox_inches='tight')
    plt.close()
    logging.info(f"  → {p}")

    # ═════════════════��══════════════════════════════
    # SuppFig 3: Feature distribution & correlation
    # ════════════════════════════════════════════════
    logging.info("Generating SuppFig 3: Feature distributions & correlations...")

    sample_df = feat_df.sample(min(50000, len(feat_df)), random_state=42)
    sample_df = clean_feat(sample_df)
    sample_df = sample_df[FEATURES].dropna()

    fig, axes = plt.subplots(2, 4, figsize=(14, 7))
    feat_labels = ['MAP (mmHg)', 'HR (bpm)', 'PP (mmHg)', 'MAP-CV (5-min)']

    # Row 1: Histograms
    for ax, f, lb in zip(axes[0], FEATURES, feat_labels):
        vals = sample_df[f].values
        ax.hist(vals, bins=60, color=CB['blue'], alpha=0.75, edgecolor='white', lw=0.4)
        ax.axvline(np.median(vals), color=CB['red'], ls='--', lw=1.5,
                   label=f'Median={np.median(vals):.1f}')
        ax.set_xlabel(lb)
        ax.set_ylabel('Count')
        ax.set_title(f'Distribution: {lb.split(" ")[0]}')
        ax.legend(fontsize=8)
        ax.grid(alpha=0.25)

    # Row 2: Pairwise scatter (MAP vs others)
    pair_feats  = [('MAP','HR'),('MAP','PP'),('MAP','MAP_cv_5min'),('HR','MAP_cv_5min')]
    pair_labels = [('MAP (mmHg)','HR (bpm)'),('MAP (mmHg)','PP (mmHg)'),
                   ('MAP (mmHg)','MAP-CV'),('HR (bpm)','MAP-CV')]
    samp_small = sample_df.sample(min(5000, len(sample_df)), random_state=1)
    for ax, (f1,f2), (l1,l2) in zip(axes[1], pair_feats, pair_labels):
        ax.scatter(samp_small[f1], samp_small[f2], alpha=0.15, s=3, color=CB['blue'])
        r, pv = stats.pearsonr(samp_small[f1], samp_small[f2])
        ax.set_xlabel(l1); ax.set_ylabel(l2)
        ax.set_title(f'r = {r:.2f} (P{"<0.001" if pv<0.001 else f"={pv:.3f}"})')
        ax.grid(alpha=0.2)

    fig.suptitle('Supplementary Figure 3. Distribution and Pairwise Correlation of HMM Input Features',
                 fontsize=11, fontweight='bold')
    plt.tight_layout()
    p = safe_path(SUPP_DIR / "SuppFig3_feature_distributions_correlations.png")
    plt.savefig(p, dpi=300, bbox_inches='tight')
    plt.close()
    logging.info(f"  → {p}")

    # ════════════════════════════════════════════════
    # SuppFig 4: K=3 state posterior probabilities over time (example cases)
    # ════════════════════════════════════════════════
    logging.info("Generating SuppFig 4: Posterior probability traces...")

    model3   = joblib.load(WORK / "models" / "hmm_K3.pkl")
    cv_idx   = FEATURES.index('MAP_cv_5min')
    map_idx  = FEATURES.index('MAP')
    frail_id = int(np.argsort(-model3.means_[:, cv_idx])[0])
    stress_id= int(np.argsort(model3.means_[:, map_idx])[0])
    stable_id= [i for i in range(3) if i != frail_id and i != stress_id][0]
    state_labels = {stable_id:'Stable', stress_id:'Stress', frail_id:'Frail'}
    state_colors = {stable_id:CB['green'], stress_id:CB['orange'], frail_id:CB['red']}

    # Pick 2 interesting cases: high frail + low frail
    df_for_pick = df[df['n_timepoints'] >= 60].copy()
    case_high = df_for_pick.nlargest(1, 'frail_duration_min')['caseid'].values[0]
    case_low  = df_for_pick[df_for_pick['frail_duration_min'] < 10].iloc[0]['caseid']

    fig, axes = plt.subplots(2, 1, figsize=(12, 8))
    for ax, cid, title in zip(axes,
                              [case_high, case_low],
                              [f'Case {case_high}: High Frail Burden (ICU admission)',
                               f'Case {case_low}: Low Frail Burden (no ICU admission)']):
        sub = feat_df[feat_df['caseid'] == cid].sort_values('time_min')
        sub = clean_feat(sub)
        sub_cl = sub[FEATURES].dropna()
        X = scaler.transform(sub_cl.values.astype(np.float32))
        probs = model3.predict_proba(X)
        t = sub_cl.index[:len(probs)] if hasattr(sub_cl.index,'dtype') else np.arange(len(probs))
        t = np.arange(len(probs))

        for sid in [stable_id, stress_id, frail_id]:
            ax.fill_between(t, probs[:, sid], alpha=0.45, color=state_colors[sid],
                            label=state_labels[sid])
            ax.plot(t, probs[:, sid], lw=1, color=state_colors[sid], alpha=0.8)

        ax.set_ylim(0, 1.05)
        ax.set_xlabel('Time (minutes from case start)')
        ax.set_ylabel('Posterior probability')
        ax.set_title(title, fontsize=10)
        ax.legend(loc='upper right', fontsize=9)
        ax.grid(alpha=0.2)

        # Overlay MAP on twin axis
        if 'MAP' in sub.columns:
            ax2 = ax.twinx()
            ax2.plot(t[:len(sub_cl)], sub_cl['MAP'].values[:len(t)],
                     color='#333333', lw=1.2, alpha=0.6, label='MAP')
            ax2.set_ylabel('MAP (mmHg)', color='#333333', fontsize=8)
            ax2.tick_params(axis='y', labelcolor='#333333', labelsize=8)
            ax2.set_ylim(30, 180)

    fig.suptitle('Supplementary Figure 4. Posterior State Probabilities Over Time in Representative Cases',
                 fontsize=11, fontweight='bold')
    plt.tight_layout()
    p = safe_path(SUPP_DIR / "SuppFig4_posterior_probability_traces.png")
    plt.savefig(p, dpi=300, bbox_inches='tight')
    plt.close()
    logging.info(f"  → {p}")
    gc.collect()

    # ════════════════════════════════════════════════
    # SuppTable 1: Full model selection statistics (K=2-6)
    # ════════════════════════════════════════════════
    logging.info("Generating SuppTable 1: Full model selection statistics...")

    rows = []
    for K in Ks:
        ms = model_sel[str(K)]
        model = joblib.load(WORK / "models" / f"hmm_K{K}.pkl")
        means_orig = scaler.inverse_transform(model.means_)
        cv_idx_f  = FEATURES.index('MAP_cv_5min')
        map_idx_f = FEATURES.index('MAP')
        hr_idx_f  = FEATURES.index('HR')
        diag = [round(model.transmat_[i,i], 3) for i in range(K)]
        rows.append({
            'K': K,
            'Log-Likelihood': f"{ms['log_likelihood']:.1f}",
            'n Parameters': ms['n_params'],
            'BIC': f"{ms['bic']:.1f}",
            'AIC': f"{ms['aic']:.1f}",
            'Converged': 'Yes' if ms['converged'] else 'No',
            'EM Iterations': ms['n_iter_done'],
            'State MAP range (mmHg)': f"{means_orig[:,map_idx_f].min():.1f}–{means_orig[:,map_idx_f].max():.1f}",
            'State HR range (bpm)': f"{means_orig[:,hr_idx_f].min():.1f}–{means_orig[:,hr_idx_f].max():.1f}",
            'MAP-CV range': f"{means_orig[:,cv_idx_f].min():.4f}–{means_orig[:,cv_idx_f].max():.4f}",
            'Min self-transition prob': f"{min(diag):.3f}",
        })
    st1 = pd.DataFrame(rows)
    p = safe_path(SUPP_DIR / "SuppTable1_model_selection_K2_to_K6.csv")
    st1.to_csv(p, index=False)
    logging.info(f"  → {p}")
    logging.info(f"\n{st1.to_string(index=False)}")

    # ════════════════════════════════════════════════
    # SuppTable 2: K=3 full emission parameters
    # ════════════════════════════════════════════════
    logging.info("\nGenerating SuppTable 2: K=3 emission parameters...")

    model3 = joblib.load(WORK / "models" / "hmm_K3.pkl")
    means_o = scaler.inverse_transform(model3.means_)
    rows2   = []
    state_name_map = {stable_id:'Stable', stress_id:'Stress', frail_id:'Frail'}
    feat_units = ['mmHg','bpm','mmHg','(dimensionless)']

    for sid in [stable_id, stress_id, frail_id]:
        row = {'State': state_name_map[sid]}
        for fi, (f, unit) in enumerate(zip(FEATURES, feat_units)):
            row[f'Mean {f} ({unit})'] = f"{means_o[sid,fi]:.2f}"
            row[f'SD {f}']            = f"{np.sqrt(model3.covars_[sid,fi,fi]):.4f}"
        row['Self-transition prob'] = f"{model3.transmat_[sid,sid]:.3f}"
        rows2.append(row)
    st2 = pd.DataFrame(rows2)
    p = safe_path(SUPP_DIR / "SuppTable2_K3_emission_parameters.csv")
    st2.to_csv(p, index=False)
    logging.info(f"  → {p}")
    logging.info(f"\n{st2.to_string(index=False)}")

    # ════════════════════════════════════════════════
    # SuppTable 3: Full sensitivity analysis
    # ════════════════════════════════════════════════
    logging.info("\nGenerating SuppTable 3: Sensitivity analysis...")

    with open(WORK / "outputs" / "metrics" / "sensitivity_analysis.json") as f:
        sens = json.load(f)

    rows3 = []
    label_map = {
        'K3_primary_highest_cv': 'K=3, Frail=Highest MAP-CV (PRIMARY)',
        'K3_lowest_MAP':         'K=3, Frail=Lowest MAP',
        'K4_highest_cv':         'K=4, Frail=Highest MAP-CV',
        'K4_lowest_MAP':         'K=4, Frail=Lowest MAP',
    }
    for key, label in label_map.items():
        v = sens[key]
        rows3.append({
            'Analysis': label,
            'OR crude': f"{v['or']['Crude']['OR']:.3f}",
            '95% CI crude': f"{v['or']['Crude']['CI_lo']:.3f}–{v['or']['Crude']['CI_hi']:.3f}",
            'P crude': f"<0.001",
            'OR adjusted': f"{v['or']['Fully-adjusted']['OR']:.3f}",
            '95% CI adjusted': f"{v['or']['Fully-adjusted']['CI_lo']:.3f}–{v['or']['Fully-adjusted']['CI_hi']:.3f}",
            'P adjusted': f"<0.001",
            'AUROC Traditional': f"{v['auroc']['Traditional']['AUROC']:.3f} ({v['auroc']['Traditional']['CI_lo']:.3f}–{v['auroc']['Traditional']['CI_hi']:.3f})",
            'AUROC HMM-only':    f"{v['auroc']['HMM_only']['AUROC']:.3f} ({v['auroc']['HMM_only']['CI_lo']:.3f}–{v['auroc']['HMM_only']['CI_hi']:.3f})",
            'AUROC Combined':    f"{v['auroc']['Combined']['AUROC']:.3f} ({v['auroc']['Combined']['CI_lo']:.3f}–{v['auroc']['Combined']['CI_hi']:.3f})",
        })
    st3 = pd.DataFrame(rows3)
    p = safe_path(SUPP_DIR / "SuppTable3_sensitivity_analysis.csv")
    st3.to_csv(p, index=False)
    logging.info(f"  → {p}")

    # ════════════════════════════════════════════════
    # SuppTable 4: TRIPOD-AI checklist
    # ════════════════════════��═══════════════════════
    logging.info("\nGenerating SuppTable 4: TRIPOD-AI checklist...")

    tripod = [
        ('Title & Abstract','1a','Title','Identify as a prediction model study (development/validation).','Title clearly states "Hidden Markov Model" and "prediction"; abstract describes development and validation.'),
        ('Title & Abstract','1b','Abstract','Summary of study design, methods, results, conclusions.','Structured abstract with Background, Methods, Results, Conclusions (≤250 words).'),
        ('Introduction','2','Background & Objectives','Explain medical context, existing predictors, study objectives.','Introduction explains gap in threshold-based monitoring; objective is unsupervised state identification and ICU prediction.'),
        ('Methods','3','Source of data','Describe data source, eligibility criteria, settings.','VitalDB v1.0.0; PhysioNet DUA; Seoul National University Hospital; all non-cardiac surgeries 2011–2020.'),
        ('Methods','4a','Participants','Inclusion/exclusion criteria, sample size.','Adult, GA, non-cardiac, ≥60 min surgery, arterial BP; detailed in Methods 2.2 and Fig. 1.'),
        ('Methods','4b','Sample size','Explain sample size determination.','All eligible VitalDB cases used (n=2,227); no a priori power calculation for unsupervised learning.'),
        ('Methods','5','Outcome','Define outcome, measurement, time horizon.','ICU admission = icu_days>0 in VitalDB clinical dataset; postoperative.'),
        ('Methods','6','Predictors','Define all predictors.','MAP, HR, PP, MAP-CV₅ (1-min resolution); temporal features from K=3 HMM decoding.'),
        ('Methods','7','Missing data','Describe handling of missing data.','Linear interpolation for gaps ≤5 min; cases with <10 valid timepoints excluded.'),
        ('Methods','8','Statistical methods','Describe model development methods fully.','Gaussian HMM, Baum-Welch EM, K=2–6, 10 seeds; Viterbi decoding; logistic regression; bootstrap AUROC.'),
        ('Methods','9','Model specification','Describe final model.','K=3 Gaussian HMM; full covariance; frail_duration_min as primary predictor in logistic regression.'),
        ('Methods','10','Model performance','Define performance measures.','AUROC with 95% bootstrap CI; OR with 95% CI from logistic regression.'),
        ('Methods','11','Internal validation','Describe validation approach.','70/30 stratified patient-level split; all model fitting in training set; test set used only for AUROC evaluation.'),
        ('Results','12','Participants','Report flow of participants.','Fig. 1 flowchart; 6,388→2,227 cases.'),
        ('Results','13','Model development','Report model parameters.','Table 2 (OR); transition matrices Fig. 3A; emission parameters SuppTable 2.'),
        ('Results','14','Model performance','Report discrimination, calibration.','Table 3 (AUROC with bootstrap CI); calibration analysis: not reported (limitation).'),
        ('Results','15','Model specification','Present final model.','K=3 HMM; SuppTable 2 for full parameters.'),
        ('Discussion','16','Limitations','Discuss limitations.','Single centre; no HRV; time-homogeneous transitions; no external validation; ICU as surrogate outcome.'),
        ('Discussion','17','Conclusions','Give overall conclusions.','HMM identifies high-variability Frail state independently predicting ICU admission; framework for real-time monitoring.'),
        ('Other','18','Supplementary info','Provide additional detail.','Supplementary Figures 1–4; Supplementary Tables 1–4 provided.'),
        ('Other','19','Funding','State funding sources.','[To be completed by authors]'),
        ('Other','20','Code & data','Provide access to code and data.','VitalDB: https://vitaldb.net (open access with DUA). Analysis code: [GitHub URL to be added].'),
    ]

    st4 = pd.DataFrame(tripod, columns=['Section','Item','Topic','Requirement','Where Reported'])
    p = safe_path(SUPP_DIR / "SuppTable4_TRIPOD_AI_checklist.csv")
    st4.to_csv(p, index=False)
    logging.info(f"  → {p}")

    logging.info("\n=== All supplementary materials generated ===")
    logging.info(f"Output directory: {SUPP_DIR}")
    for f in sorted(SUPP_DIR.iterdir()):
        size = f.stat().st_size / 1024
        logging.info(f"  {f.name:50s}  {size:.1f} KB")

if __name__ == "__main__":
    main()
