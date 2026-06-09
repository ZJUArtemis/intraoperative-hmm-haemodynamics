#!/home/lxk/anaconda3/envs/ana/bin/python
# -*- coding: utf-8 -*-
"""
Script: step4_hmm_fitting.py | Topic: 8 | Purpose: Fit Gaussian HMM (K=2-6) and select optimal state number
"""
import os, sys, json, logging, gc, random
from datetime import datetime
from pathlib import Path
import numpy as np
import pandas as pd
import joblib
from hmmlearn import hmm
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

# === PATH SAFETY ===
RAW_DATA = Path("/home/lxk/vitaldb/physionet.org")
WORK     = Path("/home/lxk/vitaldb/analysis/topic8_frailty_state")

def safe_path(p):
    assert not str(Path(p).resolve()).startswith(str(RAW_DATA.resolve()))
    return Path(p)

def seed_everything(seed=42):
    random.seed(seed); np.random.seed(seed)

def init_log(out_dir, name):
    ts = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    lf = Path(out_dir) / "logs" / f"{ts}_{name}.log"
    lf.parent.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
        handlers=[logging.FileHandler(lf), logging.StreamHandler()])
    return lf

# Primary 4-feature set (HRV not available without ECG wave, use hemodynamics only)
PRIMARY_FEATURES = ['MAP', 'HR', 'PP', 'MAP_cv_5min']

# Artifact clipping ranges
ARTIFACT_RULES = {
    'MAP': (20, 300),
    'HR':  (20, 250),
    'PP':  (5, 200),
    'MAP_cv_5min': (0, 5),
}

def clean_features(df, features):
    df = df.copy()
    for f in features:
        if f in ARTIFACT_RULES:
            lo, hi = ARTIFACT_RULES[f]
            df[f] = df[f].clip(lo, hi)
    # Short-gap linear interpolation (≤5 min)
    df[features] = df[features].interpolate(method='linear', limit=5)
    return df

def get_sequences(df, features, case_ids):
    """Return stacked X array and lengths list for hmmlearn."""
    seqs, lengths = [], []
    valid_ids = []
    for cid in case_ids:
        sub = df[df['caseid'] == cid].sort_values('time_min')
        sub = clean_features(sub, features)
        sub = sub[features].dropna()
        if len(sub) < 30:   # skip very short sequences
            continue
        seqs.append(sub.values.astype(np.float32))
        lengths.append(len(sub))
        valid_ids.append(cid)
    if not seqs:
        return None, None, []
    return np.vstack(seqs), lengths, valid_ids

def fit_best_hmm(X, lengths, K, n_seeds=10, n_iter=200):
    """Fit HMM with n_seeds random initializations; return best model."""
    best_model, best_ll = None, -np.inf
    for seed in range(n_seeds):
        try:
            model = hmm.GaussianHMM(
                n_components=K,
                covariance_type="full",
                n_iter=n_iter,
                tol=1e-4,
                random_state=seed,
                init_params="stmc",
            )
            model.fit(X, lengths)
            ll = model.score(X, lengths)
            if ll > best_ll:
                best_ll = ll
                best_model = model
        except Exception as e:
            logging.warning(f"  K={K} seed={seed} failed: {e}")
    return best_model, best_ll

def main():
    seed_everything(42)
    log_file = init_log(WORK / "outputs", "step4_hmm_fitting")
    logging.info("=== Phase 3: HMM Fitting ===")

    # --- Load features ---
    feat_path = WORK / "outputs" / "features" / "features_1min.parquet"
    df = pd.read_parquet(feat_path)
    logging.info(f"Loaded features: {len(df)} rows, {df['caseid'].nunique()} cases")

    # Compute PP if not present
    if 'PP' not in df.columns and 'SBP' in df.columns and 'DBP' in df.columns:
        df['PP'] = df['SBP'] - df['DBP']
    elif 'PP' not in df.columns:
        logging.warning("PP column missing and SBP/DBP not available; skipping PP")

    available_features = [f for f in PRIMARY_FEATURES if f in df.columns]
    logging.info(f"Using features: {available_features}")

    # --- Clinical data for stratified split ---
    clinical_path = Path('/home/lxk/vitaldb/physionet.org/files/vitaldb/1.0.0/clinical_data.csv')
    clinical = pd.read_csv(clinical_path)
    clinical['icu_label'] = (pd.to_numeric(clinical['icu_days'], errors='coerce').fillna(0) > 0).astype(int)

    all_case_ids = df['caseid'].unique().tolist()
    clinical_sub = clinical[clinical['caseid'].isin(all_case_ids)][['caseid','icu_label']].drop_duplicates()
    merged = pd.DataFrame({'caseid': all_case_ids}).merge(clinical_sub, on='caseid', how='left')
    merged['icu_label'] = merged['icu_label'].fillna(0).astype(int)

    # --- 70/30 stratified split ---
    train_ids, test_ids = train_test_split(
        merged['caseid'].tolist(),
        test_size=0.30,
        random_state=42,
        stratify=merged['icu_label'].tolist()
    )
    logging.info(f"Train: {len(train_ids)}, Test: {len(test_ids)}")

    # --- Build training sequences ---
    logging.info("Building training sequences...")
    X_train, lengths_train, valid_train = get_sequences(df, available_features, train_ids)
    if X_train is None:
        logging.error("No valid training sequences found!")
        sys.exit(1)
    logging.info(f"Training data: {X_train.shape[0]} timepoints, {len(lengths_train)} sequences")

    # --- Standardize ---
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)

    scaler_path = safe_path(WORK / "models" / "scaler.pkl")
    scaler_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(scaler, scaler_path)
    logging.info(f"Scaler saved to {scaler_path}")

    # Save train/test split
    split_path = safe_path(WORK / "outputs" / "metrics" / "train_test_split.json")
    with open(split_path, 'w') as f:
        json.dump({'train_ids': train_ids, 'test_ids': test_ids,
                   'valid_train_ids': valid_train}, f)

    # --- Fit HMM for K = 2 to 6 ---
    D = len(available_features)
    model_results = {}
    N = len(X_train_scaled)

    for K in [2, 3, 4, 5, 6]:
        logging.info(f"\n--- Fitting K={K} (10 seeds) ---")
        model, best_ll = fit_best_hmm(X_train_scaled, lengths_train, K, n_seeds=10)
        if model is None:
            logging.warning(f"K={K}: all seeds failed, skipping")
            continue

        n_params = K*K + K*D + K*D*(D+1)//2
        bic = -2 * best_ll + n_params * np.log(N)
        aic = -2 * best_ll + 2 * n_params

        model_results[K] = {
            'log_likelihood': float(best_ll),
            'bic': float(bic),
            'aic': float(aic),
            'n_params': n_params,
            'converged': bool(model.monitor_.converged),
            'n_iter_done': int(model.monitor_.iter),
        }
        logging.info(f"K={K}: LL={best_ll:.1f}, BIC={bic:.1f}, AIC={aic:.1f}, "
                     f"converged={model.monitor_.converged}")

        # Print state means for clinical interpretation
        for i in range(K):
            mean_str = ", ".join(f"{available_features[j]}={model.means_[i,j]:.1f}"
                                 for j in range(D))
            logging.info(f"  State {i}: {mean_str}")
        logging.info(f"  Transition matrix:\n{model.transmat_}")

        # Save model
        model_path = safe_path(WORK / "models" / f"hmm_K{K}.pkl")
        joblib.dump(model, model_path)
        logging.info(f"  Model saved: {model_path}")
        gc.collect()

    # --- Save model selection results ---
    results_path = safe_path(WORK / "outputs" / "metrics" / "model_selection.json")
    with open(results_path, 'w') as f:
        json.dump(model_results, f, indent=2)
    logging.info(f"\nModel selection results saved to {results_path}")

    # --- BIC/AIC plot ---
    Ks = sorted(model_results.keys())
    bics = [model_results[k]['bic'] for k in Ks]
    aics = [model_results[k]['aic'] for k in Ks]

    fig, axes = plt.subplots(1, 2, figsize=(9, 4))
    axes[0].plot(Ks, bics, 'o-', color='#0072B2', linewidth=2)
    axes[0].set_xlabel('Number of states (K)', fontsize=12)
    axes[0].set_ylabel('BIC', fontsize=12)
    axes[0].set_title('Model Selection: BIC', fontsize=13)
    axes[0].grid(alpha=0.3)

    axes[1].plot(Ks, aics, 'o-', color='#D55E00', linewidth=2)
    axes[1].set_xlabel('Number of states (K)', fontsize=12)
    axes[1].set_ylabel('AIC', fontsize=12)
    axes[1].set_title('Model Selection: AIC', fontsize=13)
    axes[1].grid(alpha=0.3)

    plt.tight_layout()
    fig_path = safe_path(WORK / "outputs" / "figures" / "model_selection_bic_aic.png")
    fig_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(fig_path, dpi=300, bbox_inches='tight')
    plt.close()
    logging.info(f"BIC/AIC plot saved to {fig_path}")

    # --- Select best K ---
    best_K = min(model_results, key=lambda k: model_results[k]['bic'])
    logging.info(f"\n=== BEST K by BIC: K={best_K} ===")
    logging.info(f"  BIC={model_results[best_K]['bic']:.1f}, "
                 f"LL={model_results[best_K]['log_likelihood']:.1f}")
    logging.info("Phase 3 HMM fitting complete.")

if __name__ == "__main__":
    main()
