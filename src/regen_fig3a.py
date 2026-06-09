#!/home/lxk/anaconda3/envs/ana/bin/python
# -*- coding: utf-8 -*-
"""
Script: regen_fig3a.py | Topic: 8 | Purpose: Regenerate Fig 3A (transition matrix) with
  - Correct state labels: Stable / Hypotensive / Volatile
  - Verified row-sum = 1.0 for each row
  - Publication-quality 300 DPI
"""
import logging, joblib, gc
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors

RAW_DATA = Path("/home/lxk/vitaldb/physionet.org")
WORK = Path("/home/lxk/vitaldb/analysis/topic8_frailty_state")

def safe_path(p):
    assert not str(Path(p).resolve()).startswith(str(RAW_DATA.resolve())), \
        f"FATAL: Attempted write to RAW_DATA_PATH! {p}"
    return Path(p)

logging.basicConfig(level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s")

# ── Load K=3 model and state mapping ──────────────────────────────────────────
model3 = joblib.load(WORK / "models" / "hmm_K3.pkl")
with open(WORK / "outputs" / "metrics" / "model_selection.json") as f:
    import json; sel = json.load(f)

# Load state summaries to derive state IDs from emission means
summ = pd.read_csv(WORK / "outputs" / "metrics" / "state_summaries_K3_primary.csv")
scaler = joblib.load(WORK / "models" / "scaler.pkl")

# State ID mapping: stable=highest MAP, stress=lowest MAP, frail=highest MAP_cv
means_raw = model3.means_  # shape (K, D) in standardised space
# Recover approximate original-scale MAP (feature 0)
means_orig = scaler.inverse_transform(means_raw)  # columns: MAP, HR, PP, MAP_cv_5min
logging.info("K=3 emission means (original scale):")
for k in range(3):
    logging.info(f"  State {k}: MAP={means_orig[k,0]:.1f}, HR={means_orig[k,1]:.1f}, "
                 f"PP={means_orig[k,2]:.1f}, MAP_cv={means_orig[k,3]:.3f}")

# Correct assignment: Volatile = highest MAP_cv (most unstable)
#                    Hypotensive = lowest MAP
#                    Stable = remainder
frail_id  = int(np.argmax(means_orig[:, 3]))           # highest MAP_cv → Volatile
stress_id = int(np.argmin(means_orig[:, 0]))           # lowest MAP → Hypotensive
# If both resolve to same state, fall back to second-lowest MAP for stress
if stress_id == frail_id:
    sorted_map = np.argsort(means_orig[:, 0])          # ascending MAP
    stress_id = int(sorted_map[1]) if sorted_map[0] == frail_id else int(sorted_map[0])
stable_id = int(({0, 1, 2} - {frail_id, stress_id}).pop())

logging.info(f"State assignment: Stable={stable_id} (MAP={means_orig[stable_id,0]:.1f}), "
             f"Hypotensive={stress_id} (MAP={means_orig[stress_id,0]:.1f}), "
             f"Volatile={frail_id} (MAP_cv={means_orig[frail_id,3]:.3f})")

# ── Extract and validate transition matrix ────────────────────────────────────
state_order = [stable_id, stress_id, frail_id]
T_full = model3.transmat_
T = T_full[np.ix_(state_order, state_order)]

logging.info("\nTransition matrix (Stable / Hypotensive / Volatile):")
state_names = ['Stable', 'Hypotensive', 'Volatile']
for i, row_name in enumerate(state_names):
    row_str = "  ".join(f"{T[i,j]:.4f}" for j in range(3))
    row_sum = T[i].sum()
    logging.info(f"  {row_name:12s}: [{row_str}]  sum={row_sum:.6f}")
    assert abs(row_sum - 1.0) < 1e-4, f"Row {i} sum={row_sum:.6f} ≠ 1.0 — ERROR"

logging.info("✓ All row sums verified = 1.0")

# ── Generate Fig 3A ──────────────────────────────────────────────────────────
fig, ax = plt.subplots(figsize=(5.5, 4.5))

# Colormap: white→blue, with clear diagonal dominance
cmap = plt.cm.Blues
norm = mcolors.Normalize(vmin=0, vmax=1)
im = ax.imshow(T, cmap=cmap, norm=norm)

# Annotate each cell
for i in range(3):
    for j in range(3):
        val = T[i, j]
        txt_color = 'white' if val > 0.55 else 'black'
        weight = 'bold' if i == j else 'normal'
        ax.text(j, i, f'{val:.3f}',
                ha='center', va='center',
                fontsize=11, color=txt_color, fontweight=weight,
                fontfamily='Arial')

ax.set_xticks([0, 1, 2])
ax.set_yticks([0, 1, 2])
ax.set_xticklabels(state_names, fontsize=11, fontfamily='Arial')
ax.set_yticklabels(state_names, fontsize=11, fontfamily='Arial')
ax.set_xlabel('To state', fontsize=12, fontfamily='Arial')
ax.set_ylabel('From state', fontsize=12, fontfamily='Arial')
ax.set_title('Transition Probability Matrix (K=3 HMM)', fontsize=12, fontfamily='Arial', pad=10)

cbar = plt.colorbar(im, ax=ax, shrink=0.85, pad=0.02)
cbar.set_label('Transition probability', fontsize=10, fontfamily='Arial')
cbar.ax.tick_params(labelsize=9)

# Add row-sum annotation for verification (small, bottom)
ax.text(0.5, -0.14,
        'Row sums = 1.000 (verified)',
        ha='center', va='top', transform=ax.transAxes,
        fontsize=8, color='#555555', style='italic')

plt.tight_layout()

out_path = safe_path(WORK / "outputs" / "figures" / "fig3a_transition_matrix_v3.png")
plt.savefig(out_path, dpi=300, bbox_inches='tight')
plt.close()
logging.info(f"\n✓ Fig 3A saved → {out_path}")

# Also save to submission package
sub_path = safe_path(WORK / "submission_package" / "main_text" / "fig3a_transition_matrix_v3.png")
sub_path.parent.mkdir(parents=True, exist_ok=True)
fig2, ax2 = plt.subplots(figsize=(5.5, 4.5))
im2 = ax2.imshow(T, cmap=cmap, norm=norm)
for i in range(3):
    for j in range(3):
        val = T[i, j]
        ax2.text(j, i, f'{val:.3f}', ha='center', va='center',
                 fontsize=11, color='white' if val > 0.55 else 'black',
                 fontweight='bold' if i==j else 'normal', fontfamily='Arial')
ax2.set_xticks([0,1,2]); ax2.set_yticks([0,1,2])
ax2.set_xticklabels(state_names, fontsize=11); ax2.set_yticklabels(state_names, fontsize=11)
ax2.set_xlabel('To state', fontsize=12); ax2.set_ylabel('From state', fontsize=12)
ax2.set_title('Transition Probability Matrix (K=3 HMM)', fontsize=12, pad=10)
plt.colorbar(im2, ax=ax2, shrink=0.85).set_label('Transition probability', fontsize=10)
plt.tight_layout()
plt.savefig(sub_path, dpi=300, bbox_inches='tight')
plt.close()
logging.info(f"✓ Fig 3A (submission copy) saved → {sub_path}")

gc.collect()
print("\nDone. Transition matrix values for manuscript:")
print(f"  Stable→Stable={T[0,0]:.3f}, Stable→Hypotensive={T[0,1]:.3f}, Stable→Volatile={T[0,2]:.3f}")
print(f"  Hypotensive→Stable={T[1,0]:.3f}, Hypotensive→Hypotensive={T[1,1]:.3f}, Hypotensive→Volatile={T[1,2]:.3f}")
print(f"  Volatile→Stable={T[2,0]:.3f}, Volatile→Hypotensive={T[2,1]:.3f}, Volatile→Volatile={T[2,2]:.3f}")
