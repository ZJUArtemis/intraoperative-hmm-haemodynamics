#!/home/lxk/anaconda3/envs/ana/bin/python
# -*- coding: utf-8 -*-
"""Regenerate Fig 3 combined (3A transition matrix + 3B violin) with v3 state labels."""
import logging, joblib, gc, json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors

RAW_DATA = Path("/home/lxk/vitaldb/physionet.org")
WORK = Path("/home/lxk/vitaldb/analysis/topic8_frailty_state")
FIG  = WORK / "outputs" / "figures"

def safe_path(p):
    assert not str(Path(p).resolve()).startswith(str(RAW_DATA.resolve()))
    return Path(p)

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")

# ── Load model and scaler ──────────────────────────────────────────────────────
model3  = joblib.load(WORK / "models" / "hmm_K3.pkl")
scaler  = joblib.load(WORK / "models" / "scaler.pkl")
FEATURES = ['MAP', 'HR', 'PP', 'MAP_cv_5min']

means_orig = scaler.inverse_transform(model3.means_)
frail_id   = int(np.argmax(means_orig[:, 3]))          # highest MAP_cv → Volatile
stress_id  = int(np.argmin(means_orig[:, 0]))          # lowest MAP → Hypotensive
if stress_id == frail_id:
    smap = np.argsort(means_orig[:, 0])
    stress_id = int(smap[1]) if smap[0] == frail_id else int(smap[0])
stable_id  = int(({0, 1, 2} - {frail_id, stress_id}).pop())
state_order = [stable_id, stress_id, frail_id]
state_names = ['Stable', 'Hypotensive', 'Volatile']
logging.info(f"States: Stable={stable_id}, Hypotensive={stress_id}, Volatile={frail_id}")

CB = {'stable': '#009E73', 'hypo': '#E69F00', 'volatile': '#D55E00'}
state_colors = [CB['stable'], CB['hypo'], CB['volatile']]

# ── Load feature data and compute per-case durations ──────────────────────────
feat_df = pd.read_parquet(WORK / "outputs" / "features" / "features_1min.parquet")
if 'PP' not in feat_df.columns and 'SBP' in feat_df.columns:
    feat_df['PP'] = feat_df['SBP'] - feat_df['DBP']

# Load ICU info for stratification
summ = pd.read_csv(WORK / "outputs" / "metrics" / "state_summaries_K3_primary.csv")
clin = pd.read_csv(WORK / "outputs" / "metrics" / "eligible_cases_with_info.csv")
clin['icu'] = (clin['icu_days'].fillna(0) > 0).astype(int)
case_icu = dict(zip(clin['caseid'], clin['icu']))

per_case = {n: {'non_icu': [], 'icu': []} for n in state_names}
all_cases = feat_df['caseid'].unique()

logging.info(f"Processing {len(all_cases)} cases for violin plot...")
for cid in all_cases:
    sub = feat_df[feat_df['caseid'] == cid]
    sub_clean = sub[FEATURES].copy()
    for f in FEATURES:
        sub_clean[f] = sub_clean[f].clip(
            {'MAP': 20, 'HR': 20, 'PP': 5, 'MAP_cv_5min': 0}[f],
            {'MAP': 300, 'HR': 250, 'PP': 200, 'MAP_cv_5min': 5}[f])
    sub_clean = sub_clean.dropna()
    if len(sub_clean) < 10: continue
    try:
        X = scaler.transform(sub_clean.values.astype(np.float32))
        states_raw = model3.predict(X)
    except: continue
    icu_grp = 'icu' if case_icu.get(cid, 0) == 1 else 'non_icu'
    per_case['Stable'][icu_grp].append(np.sum(states_raw == stable_id))
    per_case['Hypotensive'][icu_grp].append(np.sum(states_raw == stress_id))
    per_case['Volatile'][icu_grp].append(np.sum(states_raw == frail_id))

gc.collect()

# ── Plot combined Fig 3 ────────────────────────────────────────────────────────
plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 10})
fig, axes = plt.subplots(1, 2, figsize=(12, 5))

# ── Panel A: Transition matrix ────────────────────────────────────────────────
ax = axes[0]
T_full = model3.transmat_
T = T_full[np.ix_(state_order, state_order)]
# Verify
for i in range(3):
    assert abs(T[i].sum() - 1.0) < 1e-4, f"Row {i} sum error"

norm = mcolors.Normalize(vmin=0, vmax=1)
im = ax.imshow(T, cmap='Blues', norm=norm)
for i in range(3):
    for j in range(3):
        v = T[i, j]
        ax.text(j, i, f'{v:.3f}', ha='center', va='center',
                fontsize=11, color='white' if v > 0.55 else 'black',
                fontweight='bold' if i == j else 'normal')
ax.set_xticks([0,1,2]); ax.set_yticks([0,1,2])
ax.set_xticklabels(state_names, fontsize=10)
ax.set_yticklabels(state_names, fontsize=10)
ax.set_xlabel('To state', fontsize=11); ax.set_ylabel('From state', fontsize=11)
ax.set_title('A. Transition Probability Matrix', fontsize=11, pad=8)
plt.colorbar(im, ax=ax, shrink=0.8, label='Transition probability')
ax.text(0.5, -0.12, 'Row sums = 1.000 (verified)', ha='center',
        transform=ax.transAxes, fontsize=8, color='#666666', style='italic')

# ── Panel B: Violin plot (stratified by ICU) ──────────────────────────────────
ax2 = axes[1]
positions_offset = [-0.18, 0.18]
labels_icu = ['Non-ICU', 'ICU']
icu_colors = ['#0072B2', '#D55E00']

for idx, (state_name, color) in enumerate(zip(state_names, state_colors)):
    x_base = idx + 1
    for j, grp in enumerate(['non_icu', 'icu']):
        data = per_case[state_name][grp]
        if not data: continue
        xpos = x_base + positions_offset[j]
        parts = ax2.violinplot([data], positions=[xpos], widths=0.3,
                               showmedians=True, showextrema=True)
        for pc in parts['bodies']:
            pc.set_facecolor(icu_colors[j]); pc.set_alpha(0.6)
        for part in ['cmedians', 'cbars', 'cmins', 'cmaxes']:
            if part in parts: parts[part].set_color('#333333')
        med = np.median(data)
        ax2.text(xpos, med + 3, f'{med:.0f}', ha='center', fontsize=7.5, color='#222222')

ax2.set_xticks([1, 2, 3])
ax2.set_xticklabels(state_names, fontsize=10)
ax2.set_ylabel('Duration (minutes per case)', fontsize=11)
ax2.set_title('B. Per-case State Duration by ICU Admission', fontsize=11, pad=8)
ax2.grid(axis='y', alpha=0.3, linestyle='--')
ax2.set_xlim(0.4, 3.6)

# Legend
from matplotlib.patches import Patch
legend_els = [Patch(facecolor=icu_colors[0], alpha=0.7, label='Non-ICU'),
              Patch(facecolor=icu_colors[1], alpha=0.7, label='ICU admitted')]
ax2.legend(handles=legend_els, fontsize=9, loc='upper right')

plt.tight_layout(pad=2.0)
p = safe_path(FIG / "fig3_combined_v3.png")
plt.savefig(p, dpi=300, bbox_inches='tight')
plt.close()
logging.info(f"✓ Saved → {p}")
