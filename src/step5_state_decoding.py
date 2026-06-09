#!/home/lxk/anaconda3/envs/ana/bin/python
# -*- coding: utf-8 -*-
"""
Script: step5_state_decoding.py | Topic: 8 | Purpose: Viterbi decode HMM states for all cases, compute per-case summaries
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

def max_frail_streak(states, frail_id):
    max_run = cur_run = 0
    for s in states:
        if s == frail_id:
            cur_run += 1
            max_run = max(max_run, cur_run)
        else:
            cur_run = 0
    return max_run

def main():
    log_file = init_log(WORK / "outputs", "step5_state_decoding")
    logging.info("=== Phase 4: State Decoding ===")

    # ── Load best model (choose K with lowest BIC) ──
    sel_path = WORK / "outputs" / "metrics" / "model_selection.json"
    with open(sel_path) as f:
        sel = json.load(f)
    best_K = int(min(sel, key=lambda k: sel[k]['bic']))
    logging.info(f"Best K by BIC: {best_K}")

    model   = joblib.load(WORK / "models" / f"hmm_K{best_K}.pkl")
    scaler  = joblib.load(WORK / "models" / "scaler.pkl")

    # ── Load features ──
    df = pd.read_parquet(WORK / "outputs" / "features" / "features_1min.parquet")
    if 'PP' not in df.columns and 'SBP' in df.columns:
        df['PP'] = df['SBP'] - df['DBP']
    logging.info(f"Loaded {len(df)} rows, {df['caseid'].nunique()} cases")

    # ── Assign state names: Volatile=highest MAP_cv, Hypotensive=lowest MAP, Stable=remainder ──
    map_idx = FEATURES.index('MAP')
    cv_idx  = FEATURES.index('MAP_cv_5min')
    means   = model.means_
    frail_id  = int(np.argmax(means[:, cv_idx]))       # highest MAP_cv → Volatile
    stress_id = int(np.argmin(means[:, map_idx]))      # lowest MAP → Hypotensive
    if stress_id == frail_id:                          # edge-case: same state
        sorted_map = np.argsort(means[:, map_idx])
        stress_id = int(sorted_map[1]) if sorted_map[0] == frail_id else int(sorted_map[0])
    stable_id = int(({0, 1, 2} - {frail_id, stress_id}).pop()) if best_K >= 3 else (
                int(({0, 1} - {frail_id}).pop()))
    id_to_name  = {stable_id: 'Stable', stress_id: 'Hypotensive', frail_id: 'Volatile'}
    name_to_id  = {v: k for k, v in id_to_name.items()}
    logging.info(f"State mapping (v3 nomenclature): {id_to_name}")
    logging.info(f"  Stable  {stable_id}: MAP={means[stable_id,map_idx]:.1f}, MAP_cv={means[stable_id,cv_idx]:.3f}")
    logging.info(f"  Hypoten {stress_id}: MAP={means[stress_id,map_idx]:.1f}, MAP_cv={means[stress_id,cv_idx]:.3f}")
    logging.info(f"  Volatil {frail_id}: MAP={means[frail_id,map_idx]:.1f}, MAP_cv={means[frail_id,cv_idx]:.3f}")

    # ── Decode every case ──
    summaries = []
    all_cases = df['caseid'].unique()

    for idx, cid in enumerate(all_cases):
        if idx % 200 == 0:
            logging.info(f"Decoding {idx}/{len(all_cases)} cases...")
            gc.collect()

        sub = df[df['caseid'] == cid].sort_values('time_min')
        sub = clean_features(sub)
        sub_clean = sub[FEATURES].dropna()
        if len(sub_clean) < 10:
            continue

        X = scaler.transform(sub_clean.values.astype(np.float32))
        try:
            states_raw  = model.predict(X)
            state_probs = model.predict_proba(X)
        except Exception as e:
            logging.warning(f"Case {cid}: decode failed – {e}")
            continue

        # Remap to named states (0=Stable, 1=Stress, 2=Frail)
        named = np.array([{v: list(id_to_name.keys()).index(v)
                           for v in id_to_name}
                          .get(s, 1) for s in states_raw])

        T = len(states_raw)
        frail_mask  = (states_raw == frail_id)
        stress_mask = (states_raw == state_order[1]) if best_K >= 2 else np.zeros(T, bool)
        stable_mask = (states_raw == state_order[0])

        frail_times = np.where(frail_mask)[0]
        time_to_first_frail = int(frail_times[0]) if len(frail_times) > 0 else -1

        frail_col = list(id_to_name.keys()).index(frail_id) if frail_id in id_to_name else -1
        max_frail_prob = (float(np.max(state_probs[:, frail_col]))
                          if frail_col >= 0 and state_probs.shape[1] > frail_col else np.nan)

        summaries.append({
            'caseid': int(cid),
            'n_timepoints': T,
            'pct_stable': float(np.mean(stable_mask) * 100),
            'pct_stress': float(np.mean(stress_mask) * 100),
            'pct_frail':  float(np.mean(frail_mask)  * 100),
            'frail_duration_min': int(np.sum(frail_mask)),
            'ever_frail': int(np.any(frail_mask)),
            'n_transitions': int(np.sum(np.diff(states_raw) != 0)),
            'transition_rate': float(np.sum(np.diff(states_raw) != 0) / T),
            'time_to_first_frail': time_to_first_frail,
            'max_frail_streak': max_frail_streak(states_raw, frail_id),
            'max_frail_prob': max_frail_prob,
        })

    summ_df = pd.DataFrame(summaries)
    out_path = safe_path(WORK / "outputs" / "metrics" / "state_summaries.csv")
    summ_df.to_csv(out_path, index=False)
    logging.info(f"Saved {len(summ_df)} case summaries → {out_path}")

    # ── Visualise 4 representative cases ──
    logging.info("Generating 4-panel case visualisation...")
    feat_df = pd.read_parquet(WORK / "outputs" / "features" / "features_1min.parquet")
    if 'PP' not in feat_df.columns and 'SBP' in feat_df.columns:
        feat_df['PP'] = feat_df['SBP'] - feat_df['DBP']

    # Pick representative cases: all-stable, brief stress, progressive frail, oscillating
    stable_cases  = summ_df[(summ_df['pct_stable'] > 90)  & (summ_df['n_timepoints'] > 90)]['caseid'].tolist()
    stress_cases  = summ_df[(summ_df['pct_stress'] > 20)  & (summ_df['pct_frail'] < 5)
                             & (summ_df['n_timepoints'] > 90)]['caseid'].tolist()
    frail_cases   = summ_df[(summ_df['pct_frail']  > 15)  & (summ_df['n_timepoints'] > 90)]['caseid'].tolist()
    unstable_cases= summ_df[(summ_df['transition_rate'] > summ_df['transition_rate'].quantile(0.90))
                             & (summ_df['n_timepoints'] > 90)]['caseid'].tolist()

    picks = []
    for pool, label in [(stable_cases,'Predominantly Stable'), (stress_cases,'Brief Stress'),
                        (frail_cases,'Progressive Frail'),    (unstable_cases,'Unstable/Oscillating')]:
        if pool:
            picks.append((pool[0], label))

    STATE_COLORS = {stable_id: '#009E73', stress_id: '#E69F00', frail_id: '#D55E00'}
    STATE_LABELS = {stable_id: 'Stable', stress_id: 'Hypotensive', frail_id: 'Volatile'}

    n_panels = len(picks)
    if n_panels > 0:
        fig, axes = plt.subplots(n_panels, 1, figsize=(12, 3.5 * n_panels))
        if n_panels == 1:
            axes = [axes]

        for ax, (cid, title) in zip(axes, picks):
            sub = feat_df[feat_df['caseid'] == cid].sort_values('time_min')
            sub = clean_features(sub)
            sub_clean = sub[FEATURES].dropna()
            if len(sub_clean) < 5:
                continue
            X = scaler.transform(sub_clean.values.astype(np.float32))
            states_raw = model.predict(X)

            t = np.arange(len(states_raw))
            map_vals = sub_clean['MAP'].values
            hr_vals  = sub_clean['HR'].values

            ax.set_title(f"Case {cid}: {title}", fontsize=11, fontweight='bold')

            # Background state colouring
            for i, s in enumerate(states_raw):
                sid = list(id_to_name.keys()).index(s) if s in id_to_name else 1
                ax.axvspan(i - 0.5, i + 0.5, alpha=0.25,
                           color=STATE_COLORS.get(sid, '#CCCCCC'), linewidth=0)

            ax.plot(t, map_vals, color='#0072B2', linewidth=1.5, label='MAP (mmHg)')
            ax.set_ylabel('MAP (mmHg)', color='#0072B2', fontsize=9)
            ax.tick_params(axis='y', labelcolor='#0072B2')

            ax2 = ax.twinx()
            ax2.plot(t, hr_vals, color='#CC79A7', linewidth=1.0, alpha=0.7, label='HR (bpm)')
            ax2.set_ylabel('HR (bpm)', color='#CC79A7', fontsize=9)
            ax2.tick_params(axis='y', labelcolor='#CC79A7')

            ax.set_xlabel('Time (min)', fontsize=9)
            patches = [mpatches.Patch(color=STATE_COLORS[i], alpha=0.5, label=STATE_LABELS[i])
                       for i in range(min(best_K, 3))]
            ax.legend(handles=patches + [plt.Line2D([0],[0], color='#0072B2', label='MAP')],
                      loc='upper right', fontsize=8, ncol=4)

        plt.tight_layout()
        fig_path = safe_path(WORK / "outputs" / "figures" / "state_examples_4panels.png")
        plt.savefig(fig_path, dpi=300, bbox_inches='tight')
        plt.close()
        logging.info(f"4-panel figure saved → {fig_path}")

    logging.info("Phase 4 state decoding complete.")

if __name__ == "__main__":
    main()
