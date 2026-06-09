#!/home/lxk/anaconda3/envs/ana/bin/python
# -*- coding: utf-8 -*-
"""
Script: step11_option_ab_analysis.py | Topic: 8 | Purpose: Option A+B analysis
  - Option A: pre-operative variables only as baseline (remove surgery_duration)
  - Option B: add phase-stratified HMM features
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
from scipy import stats
import statsmodels.api as sm
from sklearn.metrics import roc_auc_score, brier_score_loss
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler as SKScaler

# === PATH SAFETY ===
RAW_DATA = Path("/home/lxk/vitaldb/physionet.org")
WORK = Path("/home/lxk/vitaldb/analysis/topic8_frailty_state")
OUT = WORK / "outputs" / "metrics"
FIG = WORK / "outputs" / "figures"
LOGS = WORK / "outputs" / "logs"

def safe_path(p):
    assert not str(Path(p).resolve()).startswith(str(RAW_DATA.resolve())), \
        f"FATAL: Attempted write to RAW_DATA_PATH! {p}"
    return Path(p)

# === LOGGING ===
def init_log():
    ts = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    lf = LOGS / f"{ts}_step11_option_ab.log"
    lf.parent.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
        handlers=[logging.FileHandler(lf), logging.StreamHandler()])
    return lf

# ============================================================
# Statistical helper functions
# ============================================================

def bootstrap_auroc(y_true, y_score, n=1000, seed=42):
    """Bootstrap AUROC with 95% CI."""
    rng = np.random.RandomState(seed)
    aucs = []
    for _ in range(n):
        idx = rng.choice(len(y_true), len(y_true), replace=True)
        if len(np.unique(y_true[idx])) < 2:
            continue
        aucs.append(roc_auc_score(y_true[idx], y_score[idx]))
    return np.median(aucs), np.percentile(aucs, 2.5), np.percentile(aucs, 97.5)


def delong_bootstrap(y_true, y_score1, y_score2, n=2000, seed=42):
    """DeLong-style comparison via bootstrap covariance (2000 resamples)."""
    rng = np.random.RandomState(seed)
    diffs = []
    auc1_list, auc2_list = [], []
    n_obs = len(y_true)
    for _ in range(n):
        idx = rng.choice(n_obs, n_obs, replace=True)
        if len(np.unique(y_true[idx])) < 2:
            continue
        a1 = roc_auc_score(y_true[idx], y_score1[idx])
        a2 = roc_auc_score(y_true[idx], y_score2[idx])
        auc1_list.append(a1)
        auc2_list.append(a2)
        diffs.append(a1 - a2)
    auc1_point = roc_auc_score(y_true, y_score1)
    auc2_point = roc_auc_score(y_true, y_score2)
    delta = auc1_point - auc2_point
    se = np.std(diffs)
    z = delta / se if se > 0 else 0.0
    p = 2 * (1 - stats.norm.cdf(abs(z)))
    return {
        "auc1": round(float(auc1_point), 4),
        "auc2": round(float(auc2_point), 4),
        "delta": round(float(delta), 4),
        "se": round(float(se), 4),
        "z": round(float(z), 4),
        "p": round(float(p), 4)
    }


def compute_nri_idi(y_true, y_prob_old, y_prob_new, threshold=0.255):
    """Categorical NRI and IDI."""
    events = y_true == 1
    nonevents = y_true == 0

    up_events   = np.sum((y_prob_new[events]    > threshold) & (y_prob_old[events]   <= threshold))
    down_events = np.sum((y_prob_new[events]   <= threshold) & (y_prob_old[events]    > threshold))
    up_non      = np.sum((y_prob_new[nonevents] > threshold) & (y_prob_old[nonevents] <= threshold))
    down_non    = np.sum((y_prob_new[nonevents] <= threshold) & (y_prob_old[nonevents]  > threshold))

    nri_events    = (up_events - down_events) / max(events.sum(), 1)
    nri_nonevents = (down_non - up_non) / max(nonevents.sum(), 1)
    nri = nri_events + nri_nonevents

    idi = (y_prob_new[events].mean() - y_prob_old[events].mean()) - \
          (y_prob_new[nonevents].mean() - y_prob_old[nonevents].mean())

    return {
        "NRI": round(float(nri), 4),
        "NRI_events": round(float(nri_events), 4),
        "NRI_nonevents": round(float(nri_nonevents), 4),
        "IDI": round(float(idi), 4)
    }


def hosmer_lemeshow(y_true, y_prob, g=10):
    """Hosmer-Lemeshow goodness-of-fit test."""
    df_hl = pd.DataFrame({'y': y_true, 'p': y_prob})
    df_hl['decile'] = pd.qcut(df_hl['p'], g, duplicates='drop')
    grouped = df_hl.groupby('decile').agg(
        obs_events=('y', 'sum'),
        obs_nonevents=('y', lambda x: (x == 0).sum()),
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
    return round(float(hl_stat), 3), int(df_chi), round(float(p_val), 4)


def fit_lr_predict(X_train, y_train, X_test, scaler_=None, seed=42):
    """Fit logistic regression on train, return test probabilities."""
    if scaler_ is None:
        scaler_ = SKScaler()
        X_tr_s = scaler_.fit_transform(X_train)
    else:
        X_tr_s = scaler_.transform(X_train)
    X_te_s = scaler_.transform(X_test)
    lr = LogisticRegression(max_iter=1000, random_state=seed, solver='lbfgs')
    lr.fit(X_tr_s, y_train)
    return lr.predict_proba(X_te_s)[:, 1], scaler_, lr


# ============================================================
# Phase feature extraction
# ============================================================

def extract_phase_features(feat_df, all_caseids, model, scaler_hmm, frail_id, stress_id, stable_id):
    """
    For each case, assign HMM states and compute phase-stratified features.
    Returns DataFrame with columns: caseid, v_early, v_mid, v_late, v_trend, h_mid
    """
    FEATURES = ['MAP', 'HR', 'PP', 'MAP_cv_5min']
    records = []

    logging.info(f"Extracting phase features for {len(all_caseids)} cases...")
    n_failed = 0

    for i, cid in enumerate(all_caseids):
        try:
            sub = feat_df[feat_df['caseid'] == cid][FEATURES].copy()
            if len(sub) < 10:
                n_failed += 1
                continue
            # Fill NaN with column mean
            sub = sub.fillna(sub.mean())
            if sub.isnull().any().any():
                sub = sub.fillna(0)

            X = scaler_hmm.transform(sub.values.astype(np.float32))
            states = model.predict(X)

            n = len(states)
            # Phase boundaries
            early_end = max(1, int(n * 0.2))
            mid_end   = max(early_end + 1, int(n * 0.8))

            early_states = states[:early_end]
            mid_states   = states[early_end:mid_end]
            late_states  = states[mid_end:]

            def pct_state(arr, sid):
                if len(arr) == 0:
                    return 0.0
                return float((arr == sid).sum()) / len(arr) * 100.0

            v_early = pct_state(early_states, frail_id)
            v_mid   = pct_state(mid_states,   frail_id)
            v_late  = pct_state(late_states,  frail_id)
            v_trend = v_late - v_early
            h_mid   = pct_state(mid_states,   stress_id)

            records.append({
                'caseid': cid,
                'v_early': v_early,
                'v_mid': v_mid,
                'v_late': v_late,
                'v_trend': v_trend,
                'h_mid': h_mid
            })
        except Exception as e:
            n_failed += 1
            if n_failed <= 10:
                logging.warning(f"Case {cid}: {e}")
            continue

        if (i + 1) % 500 == 0:
            logging.info(f"  Processed {i+1}/{len(all_caseids)} cases ({n_failed} failed)")

    logging.info(f"Phase features extracted: {len(records)} cases, {n_failed} failed")
    return pd.DataFrame(records)


# ============================================================
# MAIN
# ============================================================

def main():
    log_file = init_log()
    logging.info("=== Step 11: Option A+B Analysis ===")
    logging.info(f"Log: {log_file}")

    OUT.mkdir(parents=True, exist_ok=True)
    FIG.mkdir(parents=True, exist_ok=True)

    # ── 1. Load data ──────────────────────────────────────────────────────────
    logging.info("\n[1] Loading data...")

    summ = pd.read_csv(WORK / "outputs" / "metrics" / "state_summaries_K3_primary.csv")
    clin = pd.read_csv(WORK / "outputs" / "metrics" / "eligible_cases_with_info.csv")
    feat_df = pd.read_parquet(WORK / "outputs" / "features" / "features_1min.parquet")
    model_hmm = joblib.load(WORK / "models" / "hmm_K3.pkl")
    scaler_hmm = joblib.load(WORK / "models" / "scaler.pkl")

    with open(WORK / "outputs" / "metrics" / "train_test_split.json") as f:
        split = json.load(f)

    logging.info(f"State summaries: {summ.shape}, Clin: {clin.shape}, Features: {feat_df.shape}")
    logging.info(f"Train IDs: {len(split['train_ids'])}, Test IDs: {len(split['test_ids'])}")

    # ── 2. Determine state IDs ─────────────────────────────────────────────────
    logging.info("\n[2] Determining state IDs from HMM emission means...")

    means_raw = model_hmm.means_
    means_orig = scaler_hmm.inverse_transform(means_raw)
    logging.info("K=3 emission means (original scale): MAP, HR, PP, MAP_cv_5min")
    for k in range(3):
        logging.info(f"  State {k}: MAP={means_orig[k,0]:.1f}, HR={means_orig[k,1]:.1f}, "
                     f"PP={means_orig[k,2]:.1f}, MAP_cv={means_orig[k,3]:.3f}")

    # Volatile = highest MAP_cv; Hypotensive = lowest MAP; Stable = remainder
    frail_id  = int(np.argmax(means_orig[:, 3]))
    stress_id = int(np.argmin(means_orig[:, 0]))
    if stress_id == frail_id:
        sorted_map = np.argsort(means_orig[:, 0])
        stress_id = int(sorted_map[1]) if sorted_map[0] == frail_id else int(sorted_map[0])
    stable_id = int(({0, 1, 2} - {frail_id, stress_id}).pop())

    logging.info(f"State assignment: Stable={stable_id}, Hypotensive={stress_id}, Volatile={frail_id}")

    # ── 3. Prepare clinical variables ─────────────────────────────────────────
    logging.info("\n[3] Preparing clinical variables...")

    clin['icu_label'] = (clin['icu_days'].fillna(0) > 0).astype(int)
    clin['sex_male']  = (clin['sex'] == 'M').astype(int)
    clin['asa_3plus'] = (pd.to_numeric(clin['asa'], errors='coerce').fillna(0) >= 3).astype(int)
    clin['emop']      = pd.to_numeric(clin['emop'], errors='coerce').fillna(0).astype(int)
    clin['bmi']       = pd.to_numeric(clin['bmi'], errors='coerce')
    clin['age']       = pd.to_numeric(clin['age'], errors='coerce')

    icu_prevalence = float(clin['icu_label'].mean())
    logging.info(f"ICU admission prevalence: {icu_prevalence*100:.1f}% ({clin['icu_label'].sum()}/{len(clin)})")

    # ── 4. Feature engineering: rate-normalized HMM features ──────────────────
    logging.info("\n[4] Engineering rate-normalized HMM features...")

    summ['pct_volatile'] = summ['pct_frail']
    summ['transition_rate_hr'] = summ['n_transitions'] / (summ['n_timepoints'] / 60.0)
    summ['max_streak_pct']     = summ['max_frail_streak'] / summ['n_timepoints'] * 100.0
    summ['first_volatile_pct'] = summ['time_to_first_frail'] / summ['n_timepoints'] * 100.0
    summ['early_volatile']     = (summ['time_to_first_frail'] < summ['n_timepoints'] * 0.2).astype(int)

    logging.info(f"Rate-normalized HMM features computed for {len(summ)} cases.")

    # ── 5. Phase feature extraction ────────────────────────────────────────────
    logging.info("\n[5] Extracting phase features...")

    all_caseids = summ['caseid'].unique().tolist()
    phase_df = extract_phase_features(feat_df, all_caseids, model_hmm, scaler_hmm,
                                      frail_id, stress_id, stable_id)
    logging.info(f"Phase features computed for {len(phase_df)} cases.")

    # ── 6. Merge all features ──────────────────────────────────────────────────
    logging.info("\n[6] Merging all features...")

    df = summ.merge(clin[['caseid', 'age', 'sex_male', 'bmi', 'asa_3plus',
                           'emop', 'surgery_duration_min', 'icu_label']], on='caseid', how='inner')
    df = df.merge(phase_df, on='caseid', how='inner')

    logging.info(f"Merged dataset: {len(df)} cases")
    logging.info(f"ICU in merged: {df['icu_label'].sum()} / {len(df)} = {df['icu_label'].mean()*100:.1f}%")

    # ── 7. Train/test split ────────────────────────────────────────────────────
    train_ids = set(split['train_ids'])
    test_ids  = set(split['test_ids'])

    train_df = df[df['caseid'].isin(train_ids)].copy()
    test_df  = df[df['caseid'].isin(test_ids)].copy()

    logging.info(f"Train: {len(train_df)} cases (ICU: {train_df['icu_label'].sum()})")
    logging.info(f"Test:  {len(test_df)} cases (ICU: {test_df['icu_label'].sum()})")

    # ── 8. Define feature sets ─────────────────────────────────────────────────
    preop_feats     = ['age', 'sex_male', 'bmi', 'asa_3plus', 'emop']
    hmm_rate_feats  = ['pct_volatile', 'transition_rate_hr', 'max_streak_pct',
                       'first_volatile_pct', 'early_volatile']
    hmm_phase_feats = ['v_early', 'v_mid', 'v_late', 'v_trend', 'h_mid']
    hmm_all_feats   = hmm_rate_feats + hmm_phase_feats
    combined_feats  = preop_feats + hmm_all_feats
    trad_feats      = ['age', 'asa_3plus', 'surgery_duration_min']

    y_train = train_df['icu_label'].values
    y_test  = test_df['icu_label'].values

    logging.info(f"\nFeature sets:")
    logging.info(f"  preop_feats ({len(preop_feats)}): {preop_feats}")
    logging.info(f"  hmm_rate_feats ({len(hmm_rate_feats)}): {hmm_rate_feats}")
    logging.info(f"  hmm_phase_feats ({len(hmm_phase_feats)}): {hmm_phase_feats}")
    logging.info(f"  combined_feats ({len(combined_feats)}): {combined_feats}")

    # ── 9. Train models and get test predictions ───────────────────────────────
    logging.info("\n[9] Training logistic regression models...")

    def get_arrays(df_, feats):
        """Get feature array with mean imputation (fill NaN with training mean)."""
        X = df_[feats].copy()
        # Only for the final get, use passed df_ medians
        return X.fillna(X.mean()).values

    # Compute training set medians for imputation
    train_medians = {f: train_df[f].median() for f in combined_feats + trad_feats
                     if f in train_df.columns}

    def impute_with_train(df_, feats):
        X = df_[feats].copy()
        for f in feats:
            if f in train_medians:
                X[f] = X[f].fillna(train_medians[f])
        return X.fillna(0).values

    # Preop only
    X_tr_preop = impute_with_train(train_df, preop_feats)
    X_te_preop = impute_with_train(test_df, preop_feats)
    prob_preop, sc_preop, lr_preop = fit_lr_predict(X_tr_preop, y_train, X_te_preop)
    logging.info(f"Preop model fitted.")

    # HMM only (hmm_all)
    X_tr_hmm = impute_with_train(train_df, hmm_all_feats)
    X_te_hmm = impute_with_train(test_df, hmm_all_feats)
    prob_hmm, sc_hmm, lr_hmm = fit_lr_predict(X_tr_hmm, y_train, X_te_hmm)
    logging.info(f"HMM-only model fitted.")

    # Combined
    X_tr_comb = impute_with_train(train_df, combined_feats)
    X_te_comb = impute_with_train(test_df, combined_feats)
    prob_comb, sc_comb, lr_comb = fit_lr_predict(X_tr_comb, y_train, X_te_comb)
    logging.info(f"Combined model fitted.")

    # Traditional (age + ASA + surgery_duration) for sensitivity
    X_tr_trad = impute_with_train(train_df, trad_feats)
    X_te_trad = impute_with_train(test_df, trad_feats)
    prob_trad, sc_trad, lr_trad = fit_lr_predict(X_tr_trad, y_train, X_te_trad)

    # preop + hmm_rate
    hmm_rate_plus_feats = preop_feats + hmm_rate_feats
    X_tr_rp = impute_with_train(train_df, hmm_rate_plus_feats)
    X_te_rp = impute_with_train(test_df, hmm_rate_plus_feats)
    prob_rp, sc_rp, lr_rp = fit_lr_predict(X_tr_rp, y_train, X_te_rp)

    # preop + hmm_phase
    hmm_phase_plus_feats = preop_feats + hmm_phase_feats
    X_tr_pp = impute_with_train(train_df, hmm_phase_plus_feats)
    X_te_pp = impute_with_train(test_df, hmm_phase_plus_feats)
    prob_pp, sc_pp, lr_pp = fit_lr_predict(X_tr_pp, y_train, X_te_pp)

    # Traditional + hmm_all
    trad_hmm_feats = trad_feats + hmm_all_feats
    X_tr_th = impute_with_train(train_df, trad_hmm_feats)
    X_te_th = impute_with_train(test_df, trad_hmm_feats)
    prob_th, sc_th, lr_th = fit_lr_predict(X_tr_th, y_train, X_te_th)

    # ── 10. AUROC with 95% CI ──────────────────────────────────────────────────
    logging.info("\n[10] Computing AUROC with 95% CI (1000 bootstrap)...")

    auc_preop_med, auc_preop_lo, auc_preop_hi = bootstrap_auroc(y_test, prob_preop, n=1000)
    auc_hmm_med, auc_hmm_lo, auc_hmm_hi       = bootstrap_auroc(y_test, prob_hmm,   n=1000)
    auc_comb_med, auc_comb_lo, auc_comb_hi     = bootstrap_auroc(y_test, prob_comb,  n=1000)
    auc_trad_med, auc_trad_lo, auc_trad_hi     = bootstrap_auroc(y_test, prob_trad,  n=1000)
    auc_rp_med, auc_rp_lo, auc_rp_hi           = bootstrap_auroc(y_test, prob_rp,    n=1000)
    auc_pp_med, auc_pp_lo, auc_pp_hi           = bootstrap_auroc(y_test, prob_pp,    n=1000)
    auc_th_med, auc_th_lo, auc_th_hi           = bootstrap_auroc(y_test, prob_th,    n=1000)

    logging.info(f"  Preop-only AUROC:         {auc_preop_med:.4f} (95% CI {auc_preop_lo:.4f}-{auc_preop_hi:.4f})")
    logging.info(f"  HMM-only AUROC:           {auc_hmm_med:.4f} (95% CI {auc_hmm_lo:.4f}-{auc_hmm_hi:.4f})")
    logging.info(f"  Combined AUROC:           {auc_comb_med:.4f} (95% CI {auc_comb_lo:.4f}-{auc_comb_hi:.4f})")
    logging.info(f"  Traditional AUROC:        {auc_trad_med:.4f} (95% CI {auc_trad_lo:.4f}-{auc_trad_hi:.4f})")
    logging.info(f"  Preop+HMMrate AUROC:      {auc_rp_med:.4f} (95% CI {auc_rp_lo:.4f}-{auc_rp_hi:.4f})")
    logging.info(f"  Preop+HMMphase AUROC:     {auc_pp_med:.4f} (95% CI {auc_pp_lo:.4f}-{auc_pp_hi:.4f})")
    logging.info(f"  Traditional+HMMall AUROC: {auc_th_med:.4f} (95% CI {auc_th_lo:.4f}-{auc_th_hi:.4f})")

    # ── 11. DeLong test: combined vs preop ─────────────────────────────────────
    logging.info("\n[11] DeLong test: combined vs preop_only (2000 resamples)...")
    delong_main = delong_bootstrap(y_test, prob_comb, prob_preop, n=2000, seed=42)
    logging.info(f"  Delta={delong_main['delta']:.4f}, Z={delong_main['z']:.3f}, P={delong_main['p']:.4f}")

    # Sensitivity: combined vs traditional
    delong_vs_trad = delong_bootstrap(y_test, prob_comb, prob_trad, n=2000, seed=42)
    logging.info(f"  vs Traditional: Delta={delong_vs_trad['delta']:.4f}, Z={delong_vs_trad['z']:.3f}, P={delong_vs_trad['p']:.4f}")

    # Sensitivity: preop+rate vs preop
    delong_rate = delong_bootstrap(y_test, prob_rp, prob_preop, n=2000, seed=42)
    logging.info(f"  Preop+Rate vs Preop: Delta={delong_rate['delta']:.4f}, P={delong_rate['p']:.4f}")

    # Sensitivity: preop+phase vs preop
    delong_phase = delong_bootstrap(y_test, prob_pp, prob_preop, n=2000, seed=42)
    logging.info(f"  Preop+Phase vs Preop: Delta={delong_phase['delta']:.4f}, P={delong_phase['p']:.4f}")

    # ── 12. NRI and IDI ───────────────────────────────────────────────────────
    logging.info("\n[12] Computing NRI and IDI (threshold=0.255)...")
    # Use ICU prevalence as threshold: ~0.245 rounded to 0.255
    nri_idi_main = compute_nri_idi(y_test, prob_preop, prob_comb, threshold=0.255)
    logging.info(f"  NRI={nri_idi_main['NRI']:.4f}, NRI_events={nri_idi_main['NRI_events']:.4f}, "
                 f"NRI_nonevents={nri_idi_main['NRI_nonevents']:.4f}, IDI={nri_idi_main['IDI']:.4f}")

    # ── 13. Hosmer-Lemeshow calibration ───────────────────────────────────────
    logging.info("\n[13] Hosmer-Lemeshow calibration (10 deciles)...")
    hl_comb_stat, hl_comb_df, hl_comb_p = hosmer_lemeshow(y_test, prob_comb, g=10)
    hl_preop_stat, hl_preop_df, hl_preop_p = hosmer_lemeshow(y_test, prob_preop, g=10)
    logging.info(f"  Combined: HL chi2={hl_comb_stat:.3f}, df={hl_comb_df}, P={hl_comb_p:.4f}")
    logging.info(f"  Preop:    HL chi2={hl_preop_stat:.3f}, df={hl_preop_df}, P={hl_preop_p:.4f}")

    # ── 14. Brier scores ──────────────────────────────────────────────────────
    logging.info("\n[14] Brier scores...")
    brier_comb  = brier_score_loss(y_test, prob_comb)
    brier_preop = brier_score_loss(y_test, prob_preop)
    brier_null  = brier_score_loss(y_test, np.full_like(prob_comb, y_test.mean()))
    logging.info(f"  Brier combined={brier_comb:.4f}, preop={brier_preop:.4f}, null={brier_null:.4f}")

    # Brier skill score (BSS = 1 - Brier/Brier_null)
    bss_comb  = 1 - brier_comb / brier_null
    bss_preop = 1 - brier_preop / brier_null
    logging.info(f"  BSS combined={bss_comb:.4f}, preop={bss_preop:.4f}")

    # ── 15. Multivariable logistic regression (statsmodels, training set) ──────
    logging.info("\n[15] Multivariable logistic regression (training set, statsmodels)...")

    def run_statsmodels_lr(df_, feats, y, train_medians_):
        """Fit statsmodels logistic regression, return OR and CIs.
        Uses bfgs optimizer to avoid Hessian singularity from near-collinear features.
        """
        X_raw = df_[feats].copy()
        for f in feats:
            if f in train_medians_:
                X_raw[f] = X_raw[f].fillna(train_medians_[f])
        X_raw = X_raw.fillna(0)
        # Standardize
        sc = SKScaler()
        X_s = sc.fit_transform(X_raw.values)
        X_sm = sm.add_constant(X_s)
        try:
            logit_model = sm.Logit(y, X_sm)
            # Use bfgs which handles near-singular Hessian better than Newton
            result = logit_model.fit(disp=0, maxiter=500, method='bfgs')
            params = result.params    # numpy array, index 0 = intercept
            pvals = result.pvalues    # numpy array

            # Try conf_int; fall back to Wald CIs if singular
            try:
                ci = result.conf_int()  # shape (n_params, 2)
                if np.any(np.isnan(ci)):
                    raise ValueError("NaN in conf_int — using Wald CIs")
            except Exception:
                # Fallback: Wald CI from SE
                se = result.bse
                z196 = 1.96
                ci = np.column_stack([params - z196 * se, params + z196 * se])

            ors = {}
            for i, f in enumerate(feats):
                idx = i + 1  # skip intercept at index 0
                ci_lo = ci[idx, 0]
                ci_hi = ci[idx, 1]
                ors[f] = {
                    "OR": round(float(np.exp(params[idx])), 4),
                    "CI_lo": round(float(np.exp(ci_lo)), 4) if not np.isnan(ci_lo) else None,
                    "CI_hi": round(float(np.exp(ci_hi)), 4) if not np.isnan(ci_hi) else None,
                    "P": round(float(pvals[idx]), 4) if not np.isnan(pvals[idx]) else None,
                    "coef": round(float(params[idx]), 4)
                }
            return ors, result
        except Exception as e:
            logging.warning(f"  statsmodels failed for {feats}: {e}")
            import traceback; traceback.print_exc()
            return {}, None

    logging.info("  Model 1: Preop only")
    ors_m1, res_m1 = run_statsmodels_lr(train_df, preop_feats, y_train, train_medians)

    logging.info("  Model 2: Preop + HMM rate")
    ors_m2, res_m2 = run_statsmodels_lr(train_df, preop_feats + hmm_rate_feats, y_train, train_medians)

    logging.info("  Model 3: Preop + HMM all (full model)")
    ors_m3, res_m3 = run_statsmodels_lr(train_df, combined_feats, y_train, train_medians)

    # Print ORs for HMM features in Model 3
    logging.info("\n  Model 3 OR table (HMM features):")
    for f in hmm_all_feats:
        if f in ors_m3:
            or_val = ors_m3[f]
            logging.info(f"    {f:25s}: OR={or_val['OR']:.3f} ({or_val['CI_lo']:.3f}-{or_val['CI_hi']:.3f}), P={or_val['P']:.4f}")

    # Pseudo-R2 (McFadden) for models
    def mcfadden_r2(result, y_true):
        if result is None:
            return None
        ll_model = result.llf
        null_model = sm.Logit(y_true, np.ones(len(y_true))).fit(disp=0)
        ll_null = null_model.llf
        return round(float(1 - ll_model / ll_null), 4)

    mr2_m1 = mcfadden_r2(res_m1, y_train)
    mr2_m2 = mcfadden_r2(res_m2, y_train)
    mr2_m3 = mcfadden_r2(res_m3, y_train)
    logging.info(f"\n  McFadden R2: Model1={mr2_m1}, Model2={mr2_m2}, Model3={mr2_m3}")

    # ── 16. Sensitivity analyses ───────────────────────────────────────────────
    logging.info("\n[16] Sensitivity analyses...")

    sensitivity = {
        "preop_plus_rate": {
            "auroc": round(float(auc_rp_med), 4),
            "ci_lo": round(float(auc_rp_lo), 4),
            "ci_hi": round(float(auc_rp_hi), 4),
            "delong_vs_preop": delong_rate
        },
        "preop_plus_phase": {
            "auroc": round(float(auc_pp_med), 4),
            "ci_lo": round(float(auc_pp_lo), 4),
            "ci_hi": round(float(auc_pp_hi), 4),
            "delong_vs_preop": delong_phase
        },
        "traditional_plus_hmm_all": {
            "auroc": round(float(auc_th_med), 4),
            "ci_lo": round(float(auc_th_lo), 4),
            "ci_hi": round(float(auc_th_hi), 4),
            "delong_vs_traditional": delong_vs_trad
        }
    }

    logging.info(f"  Preop+Rate:         AUROC={auc_rp_med:.4f}, DeLong P vs preop={delong_rate['p']:.4f}")
    logging.info(f"  Preop+Phase:        AUROC={auc_pp_med:.4f}, DeLong P vs preop={delong_phase['p']:.4f}")
    logging.info(f"  Traditional+HMMall: AUROC={auc_th_med:.4f}, DeLong P vs trad={delong_vs_trad['p']:.4f}")

    # ── 17. Compile and save results ──────────────────────────────────────────
    logging.info("\n[17] Compiling results...")

    results = {
        "auroc": {
            "preop": {
                "median": round(float(auc_preop_med), 4),
                "ci_lo": round(float(auc_preop_lo), 4),
                "ci_hi": round(float(auc_preop_hi), 4)
            },
            "hmm_only": {
                "median": round(float(auc_hmm_med), 4),
                "ci_lo": round(float(auc_hmm_lo), 4),
                "ci_hi": round(float(auc_hmm_hi), 4)
            },
            "combined": {
                "median": round(float(auc_comb_med), 4),
                "ci_lo": round(float(auc_comb_lo), 4),
                "ci_hi": round(float(auc_comb_hi), 4)
            },
            "traditional_baseline": {
                "median": round(float(auc_trad_med), 4),
                "ci_lo": round(float(auc_trad_lo), 4),
                "ci_hi": round(float(auc_trad_hi), 4)
            }
        },
        "delong": {
            "combined_vs_preop": delong_main,
            "combined_vs_traditional": delong_vs_trad
        },
        "nri_idi": nri_idi_main,
        "calibration": {
            "combined_hl_stat": hl_comb_stat,
            "combined_hl_df": hl_comb_df,
            "combined_hl_p": hl_comb_p,
            "preop_hl_stat": hl_preop_stat,
            "preop_hl_df": hl_preop_df,
            "preop_hl_p": hl_preop_p
        },
        "brier": {
            "combined": round(float(brier_comb), 4),
            "preop": round(float(brier_preop), 4),
            "null": round(float(brier_null), 4),
            "bss_combined": round(float(bss_comb), 4),
            "bss_preop": round(float(bss_preop), 4)
        },
        "regression": {
            "model1_preop_only": {
                "ORs": ors_m1,
                "mcfadden_r2": mr2_m1
            },
            "model2_preop_plus_rate": {
                "ORs": ors_m2,
                "mcfadden_r2": mr2_m2
            },
            "model3_full": {
                "ORs": ors_m3,
                "mcfadden_r2": mr2_m3,
                "hmm_feature_ORs": {f: ors_m3[f] for f in hmm_all_feats if f in ors_m3}
            }
        },
        "sensitivity": sensitivity,
        "data_summary": {
            "n_train": int(len(train_df)),
            "n_test": int(len(test_df)),
            "n_icu_train": int(train_df['icu_label'].sum()),
            "n_icu_test": int(test_df['icu_label'].sum()),
            "icu_prevalence": round(float(icu_prevalence), 4),
            "threshold_nri_idi": 0.255
        }
    }

    out_path = safe_path(OUT / "option_ab_results.json")
    with open(out_path, 'w') as f:
        json.dump(results, f, indent=2)
    logging.info(f"\n✓ Results saved to {out_path}")

    # ── 18. Print summary table ────────────────────────────────────────────────
    print("\n" + "="*70)
    print("OPTION A+B ANALYSIS RESULTS — SUMMARY")
    print("="*70)
    print(f"\n{'Model':<30} {'AUROC':>8} {'95% CI':>20} {'DeLong P':>10}")
    print("-"*70)
    print(f"{'Preop-only baseline':<30} {auc_preop_med:>8.4f} {f'({auc_preop_lo:.4f}-{auc_preop_hi:.4f})':>20} {'—':>10}")
    print(f"{'HMM-only':<30} {auc_hmm_med:>8.4f} {f'({auc_hmm_lo:.4f}-{auc_hmm_hi:.4f})':>20} {'—':>10}")
    print(f"{'Combined (preop+HMM)':<30} {auc_comb_med:>8.4f} {f'({auc_comb_lo:.4f}-{auc_comb_hi:.4f})':>20} {delong_main['p']:>10.4f}")
    print(f"{'Traditional (age+ASA+dur)':<30} {auc_trad_med:>8.4f} {f'({auc_trad_lo:.4f}-{auc_trad_hi:.4f})':>20} {'—':>10}")

    print(f"\n--- Sensitivity Analyses ---")
    print(f"{'Preop + HMM-rate':<30} {auc_rp_med:>8.4f} {f'({auc_rp_lo:.4f}-{auc_rp_hi:.4f})':>20} {delong_rate['p']:>10.4f}")
    print(f"{'Preop + HMM-phase':<30} {auc_pp_med:>8.4f} {f'({auc_pp_lo:.4f}-{auc_pp_hi:.4f})':>20} {delong_phase['p']:>10.4f}")
    print(f"{'Traditional + HMM-all':<30} {auc_th_med:>8.4f} {f'({auc_th_lo:.4f}-{auc_th_hi:.4f})':>20} {delong_vs_trad['p']:>10.4f}")

    print(f"\n--- NRI/IDI (combined vs preop, threshold=0.255) ---")
    print(f"  NRI={nri_idi_main['NRI']:.4f}  (events={nri_idi_main['NRI_events']:.4f}, "
          f"nonevents={nri_idi_main['NRI_nonevents']:.4f})")
    print(f"  IDI={nri_idi_main['IDI']:.4f}")

    print(f"\n--- Calibration (Hosmer-Lemeshow) ---")
    print(f"  Combined: chi2={hl_comb_stat:.3f}, df={hl_comb_df}, P={hl_comb_p:.4f}")
    print(f"  Preop:    chi2={hl_preop_stat:.3f}, df={hl_preop_df}, P={hl_preop_p:.4f}")

    print(f"\n--- Brier Scores ---")
    print(f"  Combined: {brier_comb:.4f} (BSS={bss_comb:.4f})")
    print(f"  Preop:    {brier_preop:.4f} (BSS={bss_preop:.4f})")
    print(f"  Null:     {brier_null:.4f}")

    print(f"\n--- Model 3 OR Table (HMM features in combined model) ---")
    print(f"{'Feature':<30} {'OR':>8} {'95% CI':>22} {'P':>8}")
    print("-"*70)
    for f in hmm_all_feats:
        if f in ors_m3:
            o = ors_m3[f]
            ci_str = f"({o['CI_lo']:.3f}-{o['CI_hi']:.3f})" if o['CI_lo'] is not None and o['CI_hi'] is not None else "(Wald CI unavail)"
            p_str = f"{o['P']:.4f}" if o['P'] is not None else "n/a"
            print(f"{f:<30} {o['OR']:>8.3f} {ci_str:>22} {p_str:>8}")
    print("="*70)

    gc.collect()
    logging.info("=== Step 11 complete ===")
    return results


if __name__ == '__main__':
    results = main()
