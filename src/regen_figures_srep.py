#!/home/lxk/anaconda3/envs/ana/bin/python
# -*- coding: utf-8 -*-
"""
Script: regen_figures_srep.py | Topic: 8 | Purpose: Regenerate all figures per Scientific Reports specifications
  - Font: Nimbus Sans (Arial-equivalent), axis labels 6pt, panel labels 8pt bold
  - DPI: 1000 (line art / graphs)
  - Max width: 7.2in (double-column) or 3.5in (single-column)
  - Color mode: RGB (facecolor='white', no alpha)
  - State names: Stable / Lower-pressure / Volatile
  - Colorblind-friendly Wong palette
"""
import json, gc, logging, os
from pathlib import Path
import numpy as np
import pandas as pd
import joblib
import matplotlib
matplotlib.use('Agg')
import matplotlib.font_manager as fm
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import matplotlib.gridspec as gridspec
from matplotlib.lines import Line2D
from scipy import stats
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_curve, roc_auc_score, precision_recall_curve, average_precision_score
import statsmodels.api as sm
import warnings
warnings.filterwarnings('ignore')

# ── Register Nimbus Sans (Arial-metric-compatible) ──
for _p in [
    '/usr/share/fonts/opentype/urw-base35/NimbusSans-Regular.otf',
    '/usr/share/fonts/opentype/urw-base35/NimbusSans-Bold.otf',
    '/usr/share/fonts/opentype/urw-base35/NimbusSans-Italic.otf',
    '/usr/share/fonts/opentype/urw-base35/NimbusSans-BoldItalic.otf',
]:
    if os.path.exists(_p):
        fm.fontManager.addfont(_p)

# ── Scientific Reports figure style ──
plt.rcParams.update({
    'font.family':       'Nimbus Sans',
    'font.size':          6,
    'axes.titlesize':     7,
    'axes.labelsize':     6,
    'xtick.labelsize':    6,
    'ytick.labelsize':    6,
    'legend.fontsize':    6,
    'figure.dpi':         100,      # screen preview; save at 1000
    'axes.spines.top':    False,
    'axes.spines.right':  False,
    'axes.grid':          False,
    'axes.linewidth':     0.6,
    'xtick.major.width':  0.6,
    'ytick.major.width':  0.6,
    'xtick.major.size':   3,
    'ytick.major.size':   3,
    'lines.linewidth':    1.2,
    'patch.linewidth':    0.6,
})

PANEL_KW = dict(fontsize=8, fontweight='bold', ha='left', va='top')

# ── Wong colorblind-friendly palette ──
C = {
    'blue':   '#0173B2',
    'orange': '#DE8F05',
    'green':  '#029E73',
    'red':    '#D55E00',
    'pink':   '#CC79A7',
    'sky':    '#56B4E9',
    'yellow': '#ECE133',
    'gray':   '#949494',
}
STATE_COLORS = {'Stable': C['green'], 'Lower-pressure': C['blue'], 'Volatile': C['red']}

# ── Paths ──
RAW_DATA = Path("/home/lxk/vitaldb/physionet.org")
WORK     = Path("/home/lxk/vitaldb/analysis/topic8_frailty_state")
MET      = WORK / "outputs" / "metrics"
FIG_DIR      = WORK / "submission_package" / "figures"
SREP_FIG_DIR = WORK / "srep_submission" / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)
SREP_FIG_DIR.mkdir(parents=True, exist_ok=True)

SAVE_KW = dict(dpi=1000, bbox_inches='tight', facecolor='white', transparent=False)

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")

# ════════════════════════════════════════════════════════════════════
# Helpers
# ════════════════════════════════════════════════════════════════════
def safe_save(fig, name):
    from PIL import Image as PILImage
    import io
    buf = io.BytesIO()
    fig.savefig(buf, format='png', **SAVE_KW)
    plt.close(fig)
    buf.seek(0)
    img = PILImage.open(buf)
    if img.mode == 'RGBA':
        bg = PILImage.new('RGB', img.size, (255, 255, 255))
        bg.paste(img, mask=img.split()[3])
        img = bg
    else:
        img = img.convert('RGB')
    # Save to both output directories
    for dest_dir in [FIG_DIR, SREP_FIG_DIR]:
        p = dest_dir / name
        assert not str(p.resolve()).startswith(str(RAW_DATA.resolve()))
        img.save(p, dpi=(1000, 1000))
        logging.info("  Saved -> {}  ({} KB)".format(p, p.stat().st_size // 1024))
    return FIG_DIR / name


def load_json(name):
    with open(MET / name) as f:
        return json.load(f)


def bootstrap_auroc(y, score, n=1000, seed=42):
    rng = np.random.default_rng(seed)
    aucs = []
    for _ in range(n):
        idx = rng.integers(0, len(y), len(y))
        if len(np.unique(y[idx])) < 2:
            continue
        aucs.append(roc_auc_score(y[idx], score[idx]))
    aucs = np.array(aucs)
    return float(np.median(aucs)), float(np.percentile(aucs, 2.5)), float(np.percentile(aucs, 97.5))


def add_panel_label(ax, label, x=-0.12, y=1.05):
    ax.text(x, y, label, transform=ax.transAxes, **PANEL_KW)


# ════════════════════════════════════════════════════════════════════
# Load shared data
# ════════════════════════════════════════════════════════════════════
def load_shared():
    cf  = load_json("cohort_flowchart_numbers.json")
    ms  = load_json("model_selection.json")    # BIC for K 2-6
    v3  = load_json("v3_analyses.json")        # ICL for K 2-6
    ab  = load_json("option_ab_results.json")
    s12 = load_json("step12_supplementary.json")
    s13 = load_json("step13_v4_results.json")
    s14 = load_json("step14_v6_sensitivity_ors.json")

    # Clinical + state summaries
    clin  = pd.read_csv(MET / "eligible_cases_with_info.csv")
    clin['icu_label'] = (clin['icu_days'] > 0).astype(int)
    summ  = pd.read_csv(MET / "state_summaries_K3_primary.csv")
    df    = summ.merge(
        clin[['caseid','age','sex','bmi','asa','emop','surgery_duration_min','icu_label']],
        on='caseid', how='inner'
    )
    df['sex_male']   = (df['sex'] == 'M').astype(int)
    df['asa_3plus']  = (df['asa'] >= 3).astype(int)

    # Train/test split
    split = load_json("train_test_split.json")
    test_ids  = set(split['test_ids'])
    test_df   = df[df['caseid'].isin(test_ids)].copy()
    train_df  = df[~df['caseid'].isin(test_ids)].copy()

    # HMM model
    hmm    = joblib.load(WORK / "models" / "hmm_K3.pkl")
    scaler = joblib.load(WORK / "models" / "scaler.pkl")

    return dict(cf=cf, ms=ms, v3=v3, ab=ab, s12=s12, s13=s13, s14=s14,
                df=df, test_df=test_df, train_df=train_df, hmm=hmm, scaler=scaler)


# ════════════════════════════════════════════════════════════════════
# Fig 1: Cohort flowchart  (3.5 in wide, single-column)
# ════════════════════════════════════════════════════════════════════
def make_fig1(d):
    logging.info("Generating Fig 1: Cohort flowchart...")
    cf = d['cf']

    # Numbers
    n_total   = cf['total']                    # 6388
    n_age     = cf['after_age_filter']         # 6323  (excl. age<18)
    n_ga      = cf['after_ga_filter']          # 5982  (excl. non-GA)
    n_card    = cf['after_cardiac_exclusion']  # 4895  (excl. cardiac surgery)
    n_dur     = cf['after_duration_filter']    # 3825  (excl. dur<60min)
    n_track   = cf['after_track_check']        # 2340
    n_elig    = 2227                           # final after data quality

    excl = [
        (n_total - n_age,  "Age < 18 years"),
        (n_age   - n_ga,   "Non-general anaesthesia"),
        (n_ga    - n_card, "Cardiac / transplant surgery"),
        (n_card  - n_dur,  "Surgery duration < 60 min"),
        (n_dur   - n_track,"Missing haemodynamic tracks"),
        (n_track - n_elig, "Failed one-minute extraction / insufficient valid one-minute data"),
    ]
    boxes = [
        ("VitalDB (2006–2022)", f"n = {n_total:,}", True),
        None,
        ("After age filter",    f"n = {n_age:,}",   False),
        None,
        ("General anaesthesia", f"n = {n_ga:,}",    False),
        None,
        ("Non-cardiac surgery", f"n = {n_card:,}",  False),
        None,
        ("Surgery ≥ 60 min",    f"n = {n_dur:,}",   False),
        None,
        ("Haemodynamic tracks available", f"n = {n_track:,}", False),
        None,
        ("Eligible study cohort",         f"n = {n_elig:,}",  True),
    ]

    fig_h = 9.0  # inches — within 9.7in limit
    fig, ax = plt.subplots(figsize=(3.5, fig_h))
    ax.set_xlim(-0.2, 10)
    ax.set_ylim(0, 10)
    ax.axis('off')

    n_main   = 7   # number of main boxes (incl. final)
    box_h    = 0.40
    gap      = 0.45
    box_w    = 5.0
    box_x    = 2.8
    excl_x   = 8.0

    box_positions = []
    y = 10.0 - gap - box_h / 2
    step_i = 0
    for item in boxes:
        if item is None:
            y -= gap
            continue
        label, count, is_start = item
        is_final = (label == "Eligible study cohort")
        fc  = '#D4E6F1' if is_start else ('#D5F5E3' if is_final else 'white')
        ec  = C['blue'] if is_start else (C['green'] if is_final else '#666666')
        lw  = 1.2 if (is_start or is_final) else 0.8
        rect = mpatches.FancyBboxPatch(
            (box_x - box_w/2, y - box_h/2), box_w, box_h,
            boxstyle="round,pad=0.05", linewidth=lw,
            edgecolor=ec, facecolor=fc, zorder=3
        )
        ax.add_patch(rect)
        ax.text(box_x, y + 0.02, label, ha='center', va='center',
                fontsize=6, fontweight='bold' if (is_start or is_final) else 'normal')
        ax.text(box_x, y - 0.13, count, ha='center', va='center',
                fontsize=6.5, color='#333333')
        box_positions.append(y)

        # Exclusion annotation (right side) — for non-start non-final steps
        if not is_start and not is_final and step_i - 1 < len(excl):
            exc_n, exc_label = excl[step_i - 1]
            mid_y = (box_positions[-2] + y) / 2 if len(box_positions) >= 2 else y + gap/2
            ax.annotate(
                f"Excluded: {exc_n:,}\n({exc_label})",
                xy=(box_x, mid_y),
                xytext=(excl_x, mid_y),
                fontsize=5.0, color='#555555',
                arrowprops=dict(arrowstyle='->', color='#888888', lw=0.6),
                ha='left', va='center',
                bbox=dict(boxstyle='round,pad=0.15', fc='#FFF9C4', ec='#CCCC00', lw=0.5)
            )

        y -= box_h + gap
        step_i += 1

    # Arrows between main boxes
    for i in range(len(box_positions) - 1):
        y1 = box_positions[i]   - box_h/2
        y2 = box_positions[i+1] + box_h/2
        ax.annotate('', xy=(box_x, y2), xytext=(box_x, y1),
                    arrowprops=dict(arrowstyle='->', color='#555555', lw=0.7))

    # Train/test split annotation at bottom
    train_n = 1558
    test_n  = 669
    split_y = box_positions[-1] - box_h/2 - 0.25
    ax.text(box_x, split_y, f"70/30 stratified split → Train: {train_n:,} | Test: {test_n:,}",
            ha='center', va='top', fontsize=5.5, color='#444444',
            style='italic')

    plt.tight_layout(pad=0.1)
    safe_save(fig, "Fig1_cohort_flowchart.png")


# ════════════════════════════════════════════════════════════════════
# Fig 2: Model selection + State characteristics  (7.2 in wide)
# ════════════════════════════════════════════════════════════════════
def make_fig2(d):
    logging.info("Generating Fig 2: Model selection + State characteristics...")
    ms = d['ms']
    v3 = d['v3']

    ks   = [2, 3, 4, 5, 6]
    bics = [ms[str(k)]['bic'] / 1e6 for k in ks]
    icls = [v3['icl'][str(k)] / 1e6 for k in ks]

    # State means — un-standardised labels from HMM (z-scored space shown)
    hmm   = d['hmm']
    means = hmm.means_   # shape (3, 4) — [MAP, HR, PP, MAP_cv_5min]
    # State ordering by assignment in step5
    FEATURES = ['MAP', 'HR', 'PP', 'MAP-CV']
    map_idx, cv_idx = 0, 3
    frail_id  = int(np.argmax(means[:, cv_idx]))
    stress_id = int(np.argmin(means[:, map_idx]))
    stable_id = int(({0,1,2} - {frail_id, stress_id}).pop())
    state_order = [stable_id, stress_id, frail_id]   # Stable, Lower-pressure, Volatile
    state_names = ['Stable', 'Lower-pressure', 'Volatile']
    colors_states = [STATE_COLORS[n] for n in state_names]

    fig = plt.figure(figsize=(7.2, 3.2))
    gs  = gridspec.GridSpec(1, 2, figure=fig, wspace=0.35)
    ax1 = fig.add_subplot(gs[0])
    ax2 = fig.add_subplot(gs[1])

    # --- (a) BIC + ICL ---
    x = np.arange(len(ks))
    lw = 1.4
    mk = 5
    l1, = ax1.plot(x, bics, '-o', color=C['blue'], markersize=mk, lw=lw, label='BIC')
    l2, = ax1.plot(x, icls, '-s', color=C['orange'], markersize=mk, lw=lw, label='ICL')

    # Highlight K=3
    ax1.axvline(x=1, color='#999999', linestyle='--', linewidth=0.8, zorder=0)
    ax1.text(1.07, 0.97, 'K = 3\n(selected)', transform=ax1.get_xaxis_transform(),
             fontsize=5.5, color='#555555', va='top')

    ax1.set_xticks(x)
    ax1.set_xticklabels([str(k) for k in ks])
    ax1.set_xlabel('Number of states (K)')
    ax1.set_ylabel('Criterion (×10⁶)')
    ax1.legend(loc='upper right', frameon=False)
    add_panel_label(ax1, '(a)')

    # --- (b) Standardised means per state, grouped bar ---
    n_feat = 4
    bar_w  = 0.22
    x_feat = np.arange(n_feat)
    for si, (sid, sname, col) in enumerate(zip(state_order, state_names, colors_states)):
        vals = means[sid]
        ax2.bar(x_feat + si * bar_w, vals, bar_w, label=sname, color=col,
                alpha=0.88, edgecolor='white', linewidth=0.4)

    ax2.axhline(0, color='#888888', linewidth=0.6, linestyle='-')
    ax2.set_xticks(x_feat + bar_w)
    ax2.set_xticklabels(FEATURES)
    ax2.set_ylabel('Standardised mean (z-score)')
    ax2.legend(loc='upper right', frameon=False)
    add_panel_label(ax2, '(b)')

    plt.tight_layout(pad=0.5)
    safe_save(fig, "Fig2_model_selection_and_state_characteristics.png")


# ════════════════════════════════════════════════════════════════════
# Fig 3: Transition matrix + Duration violin  (7.2 in wide)
# ════════════════════════════════════════════════════════════════════
def make_fig3(d):
    logging.info("Generating Fig 3: Transition matrix + Duration violin...")
    hmm = d['hmm']

    map_idx, cv_idx = 0, 3
    means     = hmm.means_
    frail_id  = int(np.argmax(means[:, cv_idx]))
    stress_id = int(np.argmin(means[:, map_idx]))
    stable_id = int(({0,1,2} - {frail_id, stress_id}).pop())
    state_order = [stable_id, stress_id, frail_id]
    state_names = ['Stable', 'Lower-pressure', 'Volatile']

    # Reorder transition matrix rows/cols → Stable, Lower-pressure, Volatile
    T_mat = hmm.transmat_[np.ix_(state_order, state_order)]

    df = d['df']

    fig = plt.figure(figsize=(7.2, 3.0))
    gs  = gridspec.GridSpec(1, 2, figure=fig, wspace=0.38)
    ax1 = fig.add_subplot(gs[0])
    ax2 = fig.add_subplot(gs[1])

    # --- (a) Transition matrix heatmap ---
    import matplotlib.colors as mcolors
    cmap = plt.cm.Blues
    im = ax1.imshow(T_mat, cmap=cmap, vmin=0, vmax=1, aspect='auto')
    for i in range(3):
        for j in range(3):
            val = T_mat[i, j]
            txt_col = 'white' if val > 0.6 else 'black'
            ax1.text(j, i, f'{val:.3f}', ha='center', va='center',
                     fontsize=6.5, color=txt_col, fontweight='bold')

    ax1.set_xticks(range(3))
    ax1.set_yticks(range(3))
    ax1.set_xticklabels(state_names, rotation=0)
    ax1.set_yticklabels(state_names)
    ax1.set_xlabel('To state')
    ax1.set_ylabel('From state')
    cbar = plt.colorbar(im, ax=ax1, shrink=0.85, pad=0.03)
    cbar.set_label('Transition probability', fontsize=5.5)
    cbar.ax.tick_params(labelsize=5.5)
    add_panel_label(ax1, '(a)')

    # --- (b) Volatile-duration violin by ICU status ---
    icu0 = df[df['icu_label'] == 0]['frail_duration_min'].values
    icu1 = df[df['icu_label'] == 1]['frail_duration_min'].values

    positions = [0, 1]
    parts = ax2.violinplot([icu0, icu1], positions=positions, showmedians=True,
                           showextrema=False, widths=0.7)

    for pc, col in zip(parts['bodies'], [C['blue'], C['red']]):
        pc.set_facecolor(col)
        pc.set_alpha(0.55)
        pc.set_edgecolor(col)
        pc.set_linewidth(0.8)
    parts['cmedians'].set_color(['#1a1a1a'])
    parts['cmedians'].set_linewidth(1.5)

    # Overlay box stats
    for pos, vals, col in zip(positions, [icu0, icu1], [C['blue'], C['red']]):
        q25, q50, q75 = np.percentile(vals, [25, 50, 75])
        ax2.plot([pos], [q50], 'o', color='white', markersize=4, zorder=5)
        ax2.vlines(pos, q25, q75, color=col, linewidth=3, alpha=0.7)
        n_val = len(vals)
        ax2.text(pos, ax2.get_ylim()[1] if ax2.get_ylim()[1] > 0 else 350, f'n={n_val:,}',
                 ha='center', va='bottom', fontsize=5.5)

    # Mann-Whitney U
    from scipy.stats import mannwhitneyu
    stat, pval = mannwhitneyu(icu0, icu1, alternative='less')
    pstr = 'P < 0.001' if pval < 0.001 else f'P = {pval:.3f}'
    ax2.set_title(pstr, fontsize=6, pad=2)

    ax2.set_xticks(positions)
    ax2.set_xticklabels(['No ICU admission', 'ICU admission'])
    ax2.set_ylabel('Volatile-state duration (min)')
    add_panel_label(ax2, '(b)')
    ax2.set_ylim(bottom=0)

    plt.tight_layout(pad=0.5)
    safe_save(fig, "Fig3_transition_matrix_and_duration.png")


# ════════════════════════════════════════════════════════════════════
# Fig 4: ICU rate by quartile + Logistic dose-response  (7.2 in wide)
# ════════════════════════════════════════════════════════════════════
def make_fig4(d):
    logging.info("Generating Fig 4: Dose-response (quartile + spline)...")
    s12 = d['s12']
    df  = d['df']

    quartiles = s12['quartile_volatile_dur']
    q_labels  = ['Q1\n(0–15 min)', 'Q2\n(16–22 min)', 'Q3\n(23–33 min)', 'Q4\n(≥34 min)']
    q_rates   = [q['icu_rate'] * 100 for q in quartiles]
    q_counts  = [q['count'] for q in quartiles]
    # Binomial SE for 95% CI
    q_se      = [np.sqrt(q['icu_rate'] * (1 - q['icu_rate']) / q['count']) * 1.96 * 100
                 for q in quartiles]

    bar_colors = [C['green'], C['sky'], C['orange'], C['red']]

    fig = plt.figure(figsize=(7.2, 3.2))
    gs  = gridspec.GridSpec(1, 2, figure=fig, wspace=0.38)
    ax1 = fig.add_subplot(gs[0])
    ax2 = fig.add_subplot(gs[1])

    # --- (a) Quartile bar chart ---
    bars = ax1.bar(range(4), q_rates, color=bar_colors, alpha=0.85,
                   edgecolor='white', linewidth=0.6, width=0.6)
    ax1.errorbar(range(4), q_rates, yerr=q_se, fmt='none',
                 color='#333333', capsize=3, linewidth=1.0)
    for i, (n, r) in enumerate(zip(q_counts, q_rates)):
        ax1.text(i, r + q_se[i] + 1.5, f'n={n}', ha='center', fontsize=5.5)

    ax1.set_xticks(range(4))
    ax1.set_xticklabels(q_labels)
    ax1.set_ylabel('ICU admission rate (%)')
    ax1.set_ylim(0, max(q_rates) + max(q_se) + 12)
    ax1.spines['left'].set_linewidth(0.6)
    ax1.spines['bottom'].set_linewidth(0.6)
    add_panel_label(ax1, '(a)')

    # --- (b) Logistic regression probability curve ---
    X_logit = sm.add_constant(df[['frail_duration_min']].astype(float))
    y_logit = df['icu_label'].values
    logit_m = sm.Logit(y_logit, X_logit).fit(disp=0)

    x_max   = float(df['frail_duration_min'].quantile(0.99))
    x_range = np.linspace(0, x_max, 200)
    X_pred  = sm.add_constant(pd.DataFrame({'frail_duration_min': x_range}))
    pred_frame = logit_m.get_prediction(X_pred).summary_frame(alpha=0.05)

    ax2.plot(x_range, pred_frame['predicted'] * 100, color=C['red'], linewidth=1.5,
             label='Predicted probability')
    ax2.fill_between(x_range, pred_frame['ci_lower'] * 100, pred_frame['ci_upper'] * 100,
                     alpha=0.18, color=C['red'], label='95% CI')

    # Rug plot (sample)
    rng = np.random.default_rng(42)
    idx_sample = rng.choice(len(df), size=min(300, len(df)), replace=False)
    jitter = rng.uniform(-0.5, 0.5, len(idx_sample))
    ax2.scatter(df['frail_duration_min'].values[idx_sample],
                (df['icu_label'].values[idx_sample] * 2 - 1) * 2 + jitter,
                alpha=0.10, s=4, color='#444444', zorder=1)

    or_per_min = float(np.exp(logit_m.params['frail_duration_min']))
    pv = float(logit_m.pvalues['frail_duration_min'])
    pstr = 'P < 0.001' if pv < 0.001 else f'P = {pv:.3f}'
    ax2.text(0.97, 0.05,
             f'OR per 10 min = {np.exp(logit_m.params["frail_duration_min"]*10):.2f}\n{pstr}',
             transform=ax2.transAxes, ha='right', va='bottom', fontsize=5.5,
             bbox=dict(boxstyle='round,pad=0.25', facecolor='white', edgecolor='#CCCCCC', lw=0.6))

    ax2.set_xlabel('Volatile-state duration (min)')
    ax2.set_ylabel('Predicted ICU admission probability (%)')
    ax2.set_ylim(-3, 102)
    ax2.legend(frameon=False, loc='upper left')
    add_panel_label(ax2, '(b)')

    plt.tight_layout(pad=0.5)
    safe_save(fig, "Fig4_dose_response_volatile_duration_ICU.png")


# ════════════════════════════════════════════════════════════════════
# Fig 5: ROC / PR-curve / Calibration / DCA / Forest  (7.2 in, 5 panels)
# ════════════════════════════════════════════════════════════════════
def make_fig5(d):
    logging.info("Generating Fig 5: ROC + PR + Calibration + DCA + Forest...")
    s12      = d['s12']
    s13      = d['s13']
    s14      = d['s14']
    train_df = d['train_df']
    test_df  = d['test_df']

    sb   = s13['simple_benchmark']
    dca  = s12['dca']
    cal  = s12['calibration']

    PREOP_FEATS = ['age', 'sex_male', 'bmi', 'asa_3plus', 'emop']
    HMM_FEATS   = ['pct_frail', 'frail_duration_min', 'transition_rate', 'max_frail_streak']
    INTRA_FEATS = ['surgery_duration_min'] + HMM_FEATS

    model_configs = [
        ('A: Pre-operative',  PREOP_FEATS,              C['blue'],   '-'),
        ('B: Intraoperative', INTRA_FEATS,               C['orange'], '--'),
        ('C: HMM features',   HMM_FEATS,                 C['green'],  ':'),
        ('D: All features',   PREOP_FEATS + INTRA_FEATS, C['red'],    '-.'),
    ]

    stored_aurocs = {
        'A: Pre-operative':  (sb['model_A_preop']['auroc'],
                              sb['model_A_preop']['ci_lo'],
                              sb['model_A_preop']['ci_hi']),
        'B: Intraoperative': (sb['model_B_simple_intraop']['auroc'],
                              sb['model_B_simple_intraop']['ci_lo'],
                              sb['model_B_simple_intraop']['ci_hi']),
        'C: HMM features':   (sb['model_C_hmm']['auroc'],
                              sb['model_C_hmm']['ci_lo'],
                              sb['model_C_hmm']['ci_hi']),
        'D: All features':   (sb['model_D_full']['auroc'],
                              sb['model_D_full']['ci_lo'],
                              sb['model_D_full']['ci_hi']),
    }

    # ── Layout: row 0 → 3 equal panels; row 1 → DCA (wider) + Forest (wider) ──
    # Use a 6-column GridSpec so rows can share columns flexibly
    fig = plt.figure(figsize=(7.2, 7.0))
    gs  = gridspec.GridSpec(2, 9, figure=fig, wspace=0.55, hspace=0.48)
    ax_roc = fig.add_subplot(gs[0, 0:3])
    ax_pr  = fig.add_subplot(gs[0, 3:6])
    ax_cal = fig.add_subplot(gs[0, 6:9])
    ax_dca = fig.add_subplot(gs[1, 0:4])
    ax_for = fig.add_subplot(gs[1, 5:9])

    # Pre-train models once; collect predictions for ROC, PR, and calibration
    test_y      = test_df['icu_label'].values
    prevalence  = test_y.mean()          # random-classifier baseline for PR

    model_probs = {}
    for (label, feats, col, ls) in model_configs:
        avail = [f for f in feats if f in train_df.columns]
        tr = train_df[avail].fillna(train_df[avail].median())
        te = test_df[avail].fillna(train_df[avail].median())
        lr = LogisticRegression(max_iter=1000, C=0.1).fit(tr, train_df['icu_label'])
        model_probs[label] = lr.predict_proba(te)[:, 1]

    # --- (a) ROC curves ---
    for (label, feats, col, ls) in model_configs:
        prob = model_probs[label]
        fpr, tpr, _ = roc_curve(test_y, prob)
        auc, lo, hi = stored_aurocs[label]
        ax_roc.plot(fpr, tpr, color=col, linewidth=1.2, linestyle=ls,
                    label=f'{label}\nAUC {auc:.3f} ({lo:.3f}–{hi:.3f})')

    ax_roc.plot([0, 1], [0, 1], '--', color='#AAAAAA', linewidth=0.8)
    ax_roc.set_xlabel('1 − Specificity')
    ax_roc.set_ylabel('Sensitivity')
    ax_roc.legend(frameon=False, loc='lower right', fontsize=4.5)
    add_panel_label(ax_roc, '(a)')

    # --- (b) Precision-Recall curves ---
    for (label, feats, col, ls) in model_configs:
        prob = model_probs[label]
        prec, rec, _ = precision_recall_curve(test_y, prob)
        ap = average_precision_score(test_y, prob)
        # Bootstrap 95 % CI for AP
        rng_pr = np.random.default_rng(42)
        ap_boot = []
        for _ in range(1000):
            idx = rng_pr.integers(0, len(test_y), len(test_y))
            if len(np.unique(test_y[idx])) < 2:
                continue
            ap_boot.append(average_precision_score(test_y[idx], prob[idx]))
        ap_lo = float(np.percentile(ap_boot, 2.5))
        ap_hi = float(np.percentile(ap_boot, 97.5))
        ax_pr.plot(rec, prec, color=col, linewidth=1.2, linestyle=ls,
                   label=f'{label}\nAP {ap:.3f} ({ap_lo:.3f}–{ap_hi:.3f})')

    ax_pr.axhline(prevalence, color='#AAAAAA', linestyle='--', linewidth=0.8,
                  label=f'Baseline (prev. {prevalence:.2f})')
    ax_pr.set_xlabel('Recall')
    ax_pr.set_ylabel('Precision')
    ax_pr.set_xlim(-0.02, 1.02)
    ax_pr.set_ylim(0, 1.05)
    ax_pr.legend(frameon=False, loc='upper right', fontsize=4.5)
    add_panel_label(ax_pr, '(b)')

    # --- (c) Calibration plot (Model D) ---
    prob_D = model_probs['D: All features']
    n_bins = 10
    bin_edges = np.quantile(prob_D, np.linspace(0, 1, n_bins + 1))
    bin_edges[0]  -= 1e-6
    bin_edges[-1] += 1e-6
    bin_ids = np.digitize(prob_D, bin_edges) - 1
    bin_ids = np.clip(bin_ids, 0, n_bins - 1)
    obs_rates, pred_rates = [], []
    for bi in range(n_bins):
        mask = bin_ids == bi
        if mask.sum() > 0:
            obs_rates.append(test_y[mask].mean())
            pred_rates.append(prob_D[mask].mean())

    ax_cal.scatter(pred_rates, obs_rates, s=30, color=C['blue'],
                   edgecolors='white', linewidths=0.4, zorder=5)
    ax_cal.plot([0, 1], [0, 1], '--', color='#888888', linewidth=0.8, label='Perfect calibration')

    slope_D = cal['combined']['slope']
    inter_D = cal['combined']['intercept']
    x_cal   = np.linspace(0, 0.8, 50)
    ax_cal.plot(x_cal, x_cal * slope_D + inter_D * 0.1,
                color=C['red'], linewidth=1.0, linestyle='--',
                label=f'Fitted (slope={slope_D:.3f})')

    ax_cal.set_xlabel('Predicted probability')
    ax_cal.set_ylabel('Observed frequency')
    ax_cal.set_xlim(-0.02, 0.75)
    ax_cal.set_ylim(-0.02, 0.95)
    hl = d['ab']['calibration']
    ax_cal.text(0.97, 0.05,
                f"Hosmer-Lemeshow\nP = {hl['combined_hl_p']:.3f}",
                transform=ax_cal.transAxes, ha='right', va='bottom', fontsize=5.5,
                bbox=dict(boxstyle='round,pad=0.2', fc='white', ec='#CCCCCC', lw=0.5))
    ax_cal.legend(frameon=False, fontsize=4.5)
    add_panel_label(ax_cal, '(c)')

    # --- (d) Decision curve analysis ---
    thresh      = np.array(dca['thresholds'])
    nb_combined = np.array(dca['combined_nb'])
    nb_preop    = np.array(dca['preop_nb'])
    nb_all      = np.array(dca['treat_all_nb'])
    nb_none     = np.zeros_like(thresh)

    ax_dca.plot(thresh * 100, nb_combined, color=C['red'],    lw=1.2, label='Model D (All features)')
    ax_dca.plot(thresh * 100, nb_preop,    color=C['blue'],   lw=1.0, linestyle='--', label='Model A (Pre-operative)')
    ax_dca.plot(thresh * 100, nb_all,      color='#888888',   lw=0.8, linestyle=':', label='Treat all')
    ax_dca.plot(thresh * 100, nb_none,     color='#AAAAAA',   lw=0.8, linestyle=':', label='Treat none')
    ax_dca.set_xlabel('Threshold probability (%)')
    ax_dca.set_ylabel('Net benefit')
    ax_dca.set_xlim(thresh[0] * 100 - 1, thresh[-1] * 100 + 1)
    ax_dca.set_ylim(-0.02, None)
    ax_dca.legend(frameon=False, fontsize=4.8, loc='upper left',
                  bbox_to_anchor=(0.04, 0.98), borderaxespad=0)
    add_panel_label(ax_dca, '(d)')

    # --- (e) Forest plot: sensitivity analysis ---
    forest_items = [
        ('K=3, Volatile = highest\nMAP-CV (primary)',
         s14['K3_primary_highest_cv5']['OR'],
         s14['K3_primary_highest_cv5']['CI_lo'],
         s14['K3_primary_highest_cv5']['CI_hi'],
         C['red']),
        ('K=3, Volatile = lowest\nMAP (alternate)',
         s14['K3_alt_lowest_map']['OR'],
         s14['K3_alt_lowest_map']['CI_lo'],
         s14['K3_alt_lowest_map']['CI_hi'],
         C['orange']),
        ('K=4, Volatile = highest\nMAP-CV',
         s14['K4_primary_highest_cv5']['OR'],
         s14['K4_primary_highest_cv5']['CI_lo'],
         s14['K4_primary_highest_cv5']['CI_hi'],
         C['blue']),
        ('K=4, Volatile = lowest\nMAP',
         s14['K4_alt_lowest_map']['OR'],
         s14['K4_alt_lowest_map']['CI_lo'],
         s14['K4_alt_lowest_map']['CI_hi'],
         C['green']),
        ('Vasopressor users\nonly',
         s14['vaso_users']['OR'],
         s14['vaso_users']['CI_lo'],
         s14['vaso_users']['CI_hi'],
         C['pink']),
        ('Maintenance phase\nonly',
         s14['maintenance_only']['OR'],
         s14['maintenance_only']['CI_lo'],
         s14['maintenance_only']['CI_hi'],
         C['sky']),
    ]

    n_items = len(forest_items)
    ys = np.arange(n_items - 1, -1, -1, dtype=float)

    for y_pos, (label, or_v, ci_lo, ci_hi, col) in zip(ys, forest_items):
        ax_for.errorbar(or_v, y_pos, xerr=[[or_v - ci_lo], [ci_hi - or_v]],
                        fmt='D', color=col, markersize=5, capsize=3,
                        linewidth=1.0, elinewidth=0.8, markeredgewidth=0.5,
                        markeredgecolor='white')
        ax_for.text(ci_hi + 0.12, y_pos,
                    f'{or_v:.2f} ({ci_lo:.2f}–{ci_hi:.2f})',
                    va='center', fontsize=5.0)
        ax_for.text(-0.05, y_pos, label, ha='right', va='center', fontsize=5.0,
                    transform=ax_for.get_yaxis_transform())

    ax_for.axvline(1.0, color='#888888', linestyle='--', linewidth=0.8)
    ax_for.set_xlabel('Adjusted OR per minute in Volatile state')
    ax_for.set_yticks([])
    ax_for.set_xlim(0.5, 6.5)
    ax_for.set_ylim(-0.8, n_items - 0.2)
    add_panel_label(ax_for, '(e)', x=-0.02)

    plt.tight_layout(pad=0.5)
    safe_save(fig, "Fig5_ROC_PR_calibration_DCA_forest.png")


# ════════════════════════════════════════════════════════════════════
# Supplementary Fig S1: Representative cases  (7.2 in wide)
# ════════════════════════════════════════════════════════════════════
def make_suppfig1(d):
    logging.info("Generating Supplementary Fig S1: Representative cases...")
    hmm    = d['hmm']
    scaler = d['scaler']

    FEATURES = ['MAP', 'HR', 'PP', 'MAP_cv_5min']
    ART = {'MAP': (20, 300), 'HR': (20, 250), 'PP': (5, 200), 'MAP_cv_5min': (0, 5)}

    def clean_feat(df):
        df = df.copy()
        for f in FEATURES:
            if f in ART:
                df[f] = df[f].clip(*ART[f])
        df[FEATURES] = df[FEATURES].interpolate(method='linear', limit=5)
        return df

    # State assignment
    means     = hmm.means_
    map_idx, cv_idx = 0, 3
    frail_id  = int(np.argmax(means[:, cv_idx]))
    stress_id = int(np.argmin(means[:, map_idx]))
    stable_id = int(({0,1,2} - {frail_id, stress_id}).pop())
    id_to_name = {stable_id: 'Stable', stress_id: 'Lower-pressure', frail_id: 'Volatile'}

    state_fill = {stable_id: C['green'], stress_id: C['blue'], frail_id: C['red']}

    # Load features
    feat_df = pd.read_parquet(WORK / "outputs" / "features" / "features_1min.parquet")

    # State summaries (already decoded)
    summ = pd.read_csv(MET / "state_summaries_K3_primary.csv")
    clin = d['df'][['caseid', 'icu_label']].copy()
    summ = summ.merge(clin, on='caseid', how='inner')

    # Pick 4 representative cases
    # Panel 1: Predominantly stable (>90% Stable, > 90 min)
    s_cases = summ[(summ['pct_stable'] > 90) & (summ['n_timepoints'] > 90)]['caseid'].tolist()
    # Panel 2: Brief hypotensive episodes (stress 10-30%, volatile <5%)
    h_cases = summ[(summ['pct_frail'] >= 10) & (summ['pct_frail'] < 20)
                   & (summ['n_timepoints'] > 90)]['caseid'].tolist()
    # Panel 3: High Volatile (frail >20%, ICU=1)
    v_cases = summ[(summ['pct_frail'] > 20) & (summ['icu_label'] == 1)
                   & (summ['n_timepoints'] > 90)]['caseid'].tolist()
    # Panel 4: Oscillating (high transition rate)
    tr_90 = summ['transition_rate'].quantile(0.90)
    o_cases = summ[(summ['transition_rate'] > tr_90) & (summ['n_timepoints'] > 90)]['caseid'].tolist()

    picks = []
    rng   = np.random.default_rng(42)
    for pool, label in [(s_cases, 'Predominantly Stable'), (h_cases, 'Elevated Volatile'),
                        (v_cases, 'Progressive Volatile (ICU admission)'), (o_cases, 'Oscillating States')]:
        if pool:
            # Pick a case with enough data points
            idx = rng.integers(0, min(5, len(pool)))
            picks.append((pool[idx], label))
        else:
            picks.append((None, label))

    picks = [(c, l) for c, l in picks if c is not None][:4]
    n_panels = len(picks)

    panel_h = 2.0
    fig_h   = panel_h * n_panels + 0.5
    fig, axes = plt.subplots(n_panels, 1, figsize=(6.9, min(fig_h, 9.3)))
    if n_panels == 1:
        axes = [axes]

    legend_patches = [
        mpatches.Patch(color=C['green'], alpha=0.4, label='Stable'),
        mpatches.Patch(color=C['blue'],  alpha=0.4, label='Lower-pressure'),
        mpatches.Patch(color=C['red'],   alpha=0.4, label='Volatile'),
        Line2D([0], [0], color=C['blue'], linewidth=1.2, label='MAP (mmHg)'),
        Line2D([0], [0], color=C['pink'], linewidth=1.0, linestyle='--', label='HR (bpm)'),
    ]

    for pi, (ax, (cid, title)) in enumerate(zip(axes, picks)):
        sub = feat_df[feat_df['caseid'] == cid].sort_values('time_min').copy()
        sub = clean_feat(sub)
        sub_clean = sub[FEATURES].dropna()
        if len(sub_clean) < 5:
            ax.text(0.5, 0.5, f'Case {cid}: insufficient data', transform=ax.transAxes,
                    ha='center', va='center')
            continue

        X      = scaler.transform(sub_clean.values.astype(np.float32))
        states = hmm.predict(X)
        t      = np.arange(len(states))
        map_v  = sub_clean['MAP'].values
        hr_v   = sub_clean['HR'].values

        # Background state shading
        for i, s in enumerate(states):
            ax.axvspan(i - 0.5, i + 0.5, alpha=0.22,
                       color=state_fill.get(s, '#DDDDDD'), linewidth=0)

        ax.plot(t, map_v, color=C['blue'], linewidth=1.0, label='MAP')
        ax.set_ylabel('MAP (mmHg)', color=C['blue'], fontsize=6)
        ax.tick_params(axis='y', labelcolor=C['blue'])
        ax.axhline(65, color=C['blue'], linewidth=0.5, linestyle=':', alpha=0.7)

        ax2 = ax.twinx()
        ax2.plot(t, hr_v, color=C['pink'], linewidth=0.8, linestyle='--', alpha=0.75)
        ax2.set_ylabel('HR (bpm)', color=C['pink'], fontsize=6)
        ax2.tick_params(axis='y', labelcolor=C['pink'])
        ax2.spines['top'].set_visible(False)

        ax.set_title(f'({chr(97+pi)}) Case {cid}: {title}', fontsize=7, fontweight='bold',
                     loc='left', pad=2)
        ax.set_xlabel('Time (min)')
        ax.set_xlim(-1, len(states) + 1)

        if pi == 0:
            ax.legend(handles=legend_patches, frameon=False, ncol=5,
                      loc='upper right', fontsize=5)

    plt.tight_layout(pad=0.5)
    safe_save(fig, "SuppFig1_representative_cases.png")


# ════════════════════════════════════════════════════════════════════
# Main
# ════════════════════════════════════════════════════════════════════
def main():
    logging.info("=== Scientific Reports figure regeneration ===")
    logging.info(f"Output directory: {FIG_DIR}")

    d = load_shared()

    make_fig1(d)
    gc.collect()

    make_fig2(d)
    gc.collect()

    make_fig3(d)
    gc.collect()

    make_fig4(d)
    gc.collect()

    make_fig5(d)
    gc.collect()

    make_suppfig1(d)
    gc.collect()

    logging.info("=== All figures generated ===")
    for dest_dir in [FIG_DIR, SREP_FIG_DIR]:
        logging.info(f"--- {dest_dir} ---")
        for f in sorted(dest_dir.glob("Fig*.png")):
            size_kb = f.stat().st_size // 1024
            logging.info(f"  {f.name:55s}  {size_kb:>6} KB")


if __name__ == "__main__":
    main()
