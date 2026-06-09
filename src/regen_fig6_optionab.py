#!/home/lxk/anaconda3/envs/ana/bin/python
# -*- coding: utf-8 -*-
"""
Script: regen_fig6_optionab.py | Topic: 8 | Purpose: Regenerate Fig 6 for Option A+B
  - ROC curves: preop-only, HMM-only, combined
  - Forest plot: OR per HMM feature from Model 3
  - 300 DPI, publication quality
"""
import json, logging, gc
from pathlib import Path
import numpy as np
import pandas as pd
import joblib
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from sklearn.metrics import roc_auc_score, roc_curve
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler as SKScaler
import statsmodels.api as sm
from scipy import stats

# === PATH SAFETY ===
RAW_DATA = Path("/home/lxk/vitaldb/physionet.org")
WORK = Path("/home/lxk/vitaldb/analysis/topic8_frailty_state")
OUT = WORK / "outputs" / "metrics"
FIG = WORK / "outputs" / "figures"

def safe_path(p):
    assert not str(Path(p).resolve()).startswith(str(RAW_DATA.resolve())), \
        f"FATAL: Attempted write to RAW_DATA_PATH! {p}"
    return Path(p)

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")

# ─── Load results ─────────────────────────────────────────────────────────────
logging.info("Loading option_ab_results.json...")
with open(OUT / "option_ab_results.json") as f:
    res = json.load(f)

# ─── Reload data and refit models ─────────────────────────────────────────────
logging.info("Loading data and refitting models for ROC curves...")

summ = pd.read_csv(WORK / "outputs" / "metrics" / "state_summaries_K3_primary.csv")
clin = pd.read_csv(WORK / "outputs" / "metrics" / "eligible_cases_with_info.csv")
feat_df = pd.read_parquet(WORK / "outputs" / "features" / "features_1min.parquet")
model_hmm = joblib.load(WORK / "models" / "hmm_K3.pkl")
scaler_hmm = joblib.load(WORK / "models" / "scaler.pkl")

with open(WORK / "outputs" / "metrics" / "train_test_split.json") as f:
    split = json.load(f)

# Prepare clinical variables
clin['icu_label'] = (clin['icu_days'].fillna(0) > 0).astype(int)
clin['sex_male']  = (clin['sex'] == 'M').astype(int)
clin['asa_3plus'] = (pd.to_numeric(clin['asa'], errors='coerce').fillna(0) >= 3).astype(int)
clin['emop']      = pd.to_numeric(clin['emop'], errors='coerce').fillna(0).astype(int)
clin['bmi']       = pd.to_numeric(clin['bmi'], errors='coerce')
clin['age']       = pd.to_numeric(clin['age'], errors='coerce')

# HMM state IDs
means_orig = scaler_hmm.inverse_transform(model_hmm.means_)
frail_id  = int(np.argmax(means_orig[:, 3]))
stress_id = int(np.argmin(means_orig[:, 0]))
if stress_id == frail_id:
    sorted_map = np.argsort(means_orig[:, 0])
    stress_id = int(sorted_map[1]) if sorted_map[0] == frail_id else int(sorted_map[0])
stable_id = int(({0, 1, 2} - {frail_id, stress_id}).pop())
logging.info(f"State IDs: Stable={stable_id}, Hypotensive={stress_id}, Volatile={frail_id}")

# Rate-normalized HMM features
summ['pct_volatile'] = summ['pct_frail']
summ['transition_rate_hr'] = summ['n_transitions'] / (summ['n_timepoints'] / 60.0)
summ['max_streak_pct']     = summ['max_frail_streak'] / summ['n_timepoints'] * 100.0
summ['first_volatile_pct'] = summ['time_to_first_frail'] / summ['n_timepoints'] * 100.0
summ['early_volatile']     = (summ['time_to_first_frail'] < summ['n_timepoints'] * 0.2).astype(int)

# Phase features
FEATURES = ['MAP', 'HR', 'PP', 'MAP_cv_5min']
logging.info("Computing phase features...")
phase_records = []
for cid in summ['caseid'].unique():
    try:
        sub = feat_df[feat_df['caseid'] == cid][FEATURES].copy()
        if len(sub) < 10:
            continue
        sub = sub.fillna(sub.mean()).fillna(0)
        X = scaler_hmm.transform(sub.values.astype(np.float32))
        states = model_hmm.predict(X)
        n = len(states)
        early_end = max(1, int(n * 0.2))
        mid_end   = max(early_end + 1, int(n * 0.8))
        def pct_s(arr, sid):
            return float((arr == sid).sum()) / max(len(arr), 1) * 100.0
        v_early = pct_s(states[:early_end], frail_id)
        v_mid   = pct_s(states[early_end:mid_end], frail_id)
        v_late  = pct_s(states[mid_end:], frail_id)
        h_mid   = pct_s(states[early_end:mid_end], stress_id)
        phase_records.append({'caseid': cid, 'v_early': v_early, 'v_mid': v_mid,
                               'v_late': v_late, 'v_trend': v_late - v_early, 'h_mid': h_mid})
    except Exception as e:
        continue

phase_df = pd.DataFrame(phase_records)
logging.info(f"Phase features: {len(phase_df)} cases")

# Merge
df = summ.merge(clin[['caseid', 'age', 'sex_male', 'bmi', 'asa_3plus',
                       'emop', 'surgery_duration_min', 'icu_label']], on='caseid', how='inner')
df = df.merge(phase_df, on='caseid', how='inner')

train_ids = set(split['train_ids'])
test_ids  = set(split['test_ids'])
train_df  = df[df['caseid'].isin(train_ids)].copy()
test_df   = df[df['caseid'].isin(test_ids)].copy()

preop_feats    = ['age', 'sex_male', 'bmi', 'asa_3plus', 'emop']
hmm_rate_feats = ['pct_volatile', 'transition_rate_hr', 'max_streak_pct', 'first_volatile_pct', 'early_volatile']
hmm_phase_feats = ['v_early', 'v_mid', 'v_late', 'v_trend', 'h_mid']
hmm_all_feats  = hmm_rate_feats + hmm_phase_feats
combined_feats = preop_feats + hmm_all_feats

y_train = train_df['icu_label'].values
y_test  = test_df['icu_label'].values

train_medians = {f: train_df[f].median() for f in combined_feats if f in train_df.columns}

def impute_with_train(df_, feats):
    X = df_[feats].copy()
    for f in feats:
        if f in train_medians:
            X[f] = X[f].fillna(train_medians[f])
    return X.fillna(0).values

def fit_lr(X_train, y_train, X_test):
    sc = SKScaler()
    X_tr_s = sc.fit_transform(X_train)
    X_te_s = sc.transform(X_test)
    lr = LogisticRegression(max_iter=1000, random_state=42, solver='lbfgs')
    lr.fit(X_tr_s, y_train)
    return lr.predict_proba(X_te_s)[:, 1], sc, lr

prob_preop, sc_pre, lr_pre = fit_lr(impute_with_train(train_df, preop_feats), y_train,
                                     impute_with_train(test_df, preop_feats))
prob_hmm, sc_hmm_lr, lr_hmm = fit_lr(impute_with_train(train_df, hmm_all_feats), y_train,
                                       impute_with_train(test_df, hmm_all_feats))
prob_comb, sc_comb, lr_comb = fit_lr(impute_with_train(train_df, combined_feats), y_train,
                                      impute_with_train(test_df, combined_feats))

# AUROCs from results file
auc_preop = res['auroc']['preop']['median']
auc_hmm   = res['auroc']['hmm_only']['median']
auc_comb  = res['auroc']['combined']['median']
delong_p  = res['delong']['combined_vs_preop']['p']

logging.info(f"AUROC: preop={auc_preop:.4f}, hmm={auc_hmm:.4f}, combined={auc_comb:.4f}")

# ROC curves
fpr_pre, tpr_pre, _ = roc_curve(y_test, prob_preop)
fpr_hmm, tpr_hmm, _ = roc_curve(y_test, prob_hmm)
fpr_comb, tpr_comb, _ = roc_curve(y_test, prob_comb)

# ─── Forest plot data from Model 3 ORs ────────────────────────────────────────
logging.info("Preparing forest plot data from Model 3...")
model3_ors = res['regression']['model3_full']['hmm_feature_ORs']

# Only features with non-trivial CIs for the forest plot
forest_features = [
    ('pct_volatile',       'Volatile % (overall)'),
    ('transition_rate_hr', 'Transition rate (per hr)'),
    ('max_streak_pct',     'Max volatile streak (%)'),
    ('first_volatile_pct', 'Time to 1st volatile (%)'),
    ('early_volatile',     'Early onset volatile (binary)'),
    ('v_mid',              'Volatile % (mid-surgery)'),
    ('h_mid',              'Hypotensive % (mid-surgery)'),
]

forest_data = []
for feat_key, feat_label in forest_features:
    if feat_key in model3_ors:
        o = model3_ors[feat_key]
        ci_lo = o['CI_lo']
        ci_hi = o['CI_hi']
        p_val = o['P']
        # Skip those with infinite CI
        if ci_lo is None or ci_hi is None or ci_hi > 20:
            continue
        forest_data.append({
            'label': feat_label,
            'OR': o['OR'],
            'CI_lo': ci_lo,
            'CI_hi': ci_hi,
            'P': p_val
        })

logging.info(f"Forest plot features (valid CI): {len(forest_data)}")

# ─── Figure ───────────────────────────────────────────────────────────────────
logging.info("Generating figure...")

# Colorblind-friendly palette
C_PREOP = '#1f78b4'   # blue
C_HMM   = '#33a02c'   # green
C_COMB  = '#e31a1c'   # red
C_DIAG  = '#999999'

fig = plt.figure(figsize=(16, 7))
gs = gridspec.GridSpec(1, 2, width_ratios=[1.1, 1], wspace=0.35)
ax_roc    = fig.add_subplot(gs[0])
ax_forest = fig.add_subplot(gs[1])

# ─── ROC plot ─────────────────────────────────────────────────────────────────
ax_roc.plot(fpr_pre, tpr_pre, color=C_PREOP, lw=2,
            label=f'Pre-operative baseline (AUROC = {auc_preop:.3f})')
ax_roc.plot(fpr_hmm, tpr_hmm, color=C_HMM, lw=2, linestyle='--',
            label=f'HMM-only (AUROC = {auc_hmm:.3f})')
ax_roc.plot(fpr_comb, tpr_comb, color=C_COMB, lw=2.5,
            label=f'Combined (AUROC = {auc_comb:.3f},\nDeLong vs baseline P = {delong_p:.4f})')
ax_roc.plot([0, 1], [0, 1], color=C_DIAG, lw=1, linestyle=':')

# Confidence band for combined (shaded)
ax_roc.fill_between(fpr_comb, tpr_comb, alpha=0.05, color=C_COMB)

ax_roc.set_xlabel('1 – Specificity (FPR)', fontsize=13, fontfamily='Arial')
ax_roc.set_ylabel('Sensitivity (TPR)', fontsize=13, fontfamily='Arial')
ax_roc.set_title('A   ROC Curves for ICU Admission Prediction\n(test set, n = {})'.format(len(y_test)),
                  fontsize=13, fontfamily='Arial', pad=8, loc='left', fontweight='bold')
ax_roc.legend(loc='lower right', fontsize=10, framealpha=0.9,
              prop={'family': 'Arial', 'size': 10})
ax_roc.set_xlim(-0.01, 1.01)
ax_roc.set_ylim(-0.01, 1.01)
ax_roc.spines['top'].set_visible(False)
ax_roc.spines['right'].set_visible(False)
ax_roc.tick_params(labelsize=11)

# ─── Forest plot ──────────────────────────────────────────────────────────────
n_feat = len(forest_data)
y_positions = list(range(n_feat, 0, -1))

for i, (y_pos, fd) in enumerate(zip(y_positions, forest_data)):
    or_val = fd['OR']
    ci_lo  = fd['CI_lo']
    ci_hi  = fd['CI_hi']
    p_val  = fd['P']

    # Color by significance
    color = '#e31a1c' if p_val < 0.05 else '#666666'
    marker = 'D' if p_val < 0.05 else 'o'

    ax_forest.errorbar(or_val, y_pos,
                       xerr=[[or_val - ci_lo], [ci_hi - or_val]],
                       fmt=marker, color=color, markersize=8 if p_val < 0.05 else 6,
                       elinewidth=1.5, capsize=4, capthick=1.5)

    # P-value annotation
    p_str = f'P={p_val:.3f}' if p_val >= 0.001 else 'P<0.001'
    ax_forest.text(max(ci_hi, 2.5) + 0.1, y_pos, p_str,
                   va='center', ha='left', fontsize=9, fontfamily='Arial',
                   color=color)

ax_forest.axvline(1.0, color='black', lw=1, linestyle='--', alpha=0.6)
ax_forest.set_yticks(y_positions)
ax_forest.set_yticklabels([fd['label'] for fd in forest_data],
                           fontsize=10, fontfamily='Arial')
ax_forest.set_xlabel('Odds Ratio (per SD, 95% CI)', fontsize=12, fontfamily='Arial')
ax_forest.set_title('B   HMM Feature ORs (Combined Model)\n(training set, multivariable LR)',
                    fontsize=13, fontfamily='Arial', pad=8, loc='left', fontweight='bold')
ax_forest.set_xlim(0.2, 4.5)
ax_forest.spines['top'].set_visible(False)
ax_forest.spines['right'].set_visible(False)
ax_forest.tick_params(axis='y', length=0)
ax_forest.tick_params(axis='x', labelsize=11)

# Add shaded area for reference < 1 / > 1
ax_forest.axvspan(0.2, 1.0, alpha=0.04, color='blue')
ax_forest.axvspan(1.0, 4.5, alpha=0.04, color='red')
ax_forest.text(0.6, 0.03, 'Protective', transform=ax_forest.transAxes,
               fontsize=8, color='#3366cc', va='bottom', ha='center', style='italic')
ax_forest.text(0.85, 0.03, 'Risk', transform=ax_forest.transAxes,
               fontsize=8, color='#cc3333', va='bottom', ha='center', style='italic')

plt.suptitle('Figure 6. HMM Frailty States Improve ICU Risk Prediction\nBeyond Pre-operative Variables Alone',
             fontsize=14, fontfamily='Arial', y=1.01, fontweight='bold')

plt.tight_layout()

out_path = safe_path(FIG / "fig6_roc_optionab.png")
plt.savefig(out_path, dpi=300, bbox_inches='tight', facecolor='white')
plt.close()
logging.info(f"✓ Fig 6 saved → {out_path}")

# Also save to submission_package
sub_fig_dir = WORK / "submission_package" / "main_text"
sub_fig_dir.mkdir(parents=True, exist_ok=True)
sub_out = safe_path(sub_fig_dir / "fig6_roc_optionab.png")
import shutil
shutil.copy(out_path, sub_out)
logging.info(f"✓ Fig 6 (submission copy) → {sub_out}")

gc.collect()
print(f"\n✓ Done. Figure saved to: {out_path}")
print(f"\nKey numbers for annotation:")
print(f"  Preop baseline AUROC: {auc_preop:.3f}")
print(f"  HMM-only AUROC:       {auc_hmm:.3f}")
print(f"  Combined AUROC:       {auc_comb:.3f}")
print(f"  DeLong P (combined vs baseline): {delong_p:.4f}")
