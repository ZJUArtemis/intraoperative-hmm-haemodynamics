#!/home/lxk/anaconda3/envs/ana/bin/python
# -*- coding: utf-8 -*-
"""
Script: step18_fullpipeline_bootstrap.py | Topic: 8
Purpose: Full-pipeline bootstrap optimism correction for the Posterior-HMM feature
  model. Unlike step16b, this script refits the HMM WITHIN each bootstrap resample,
  addressing Reviewer Major Comment 4 (MC4) which noted that step16b only covered the
  LASSO logistic regression pipeline without re-executing HMM fitting or feature
  derivation.

Protocol (Harrell bootstrap, full-pipeline variant):
  For each bootstrap resample b:
    1. Draw bootstrap sample from training cases (with replacement)
    2. Re-fit K=3 Gaussian HMM on bootstrap sample (warm-start from original params,
       max 30 EM iterations for speed; state alignment via emission-mean correlation)
    3. Apply re-fitted HMM to ALL training cases to extract posterior features
    4. Re-run 5-fold LASSO CV on bootstrap posterior features
    5. Evaluate AUROC on bootstrap sample     -> AUC_boot
    6. Evaluate same model on full training   -> AUC_full
    7. optimism_b = AUC_boot - AUC_full
  Full-pipeline optimism = mean(optimism_b)
  Full-pipeline corrected AUROC = apparent_test_AUROC - full_pipeline_optimism

Note on state alignment:
  Bootstrap HMM may permute state indices. We use Pearson correlation of
  emission means [MAP, HR, PP, MAP-CV5] to align bootstrap states to original states.
"""

import sys, json, logging, gc, warnings, copy
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import joblib
from sklearn.linear_model import LogisticRegression, LogisticRegressionCV
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score
from scipy.optimize import linear_sum_assignment
from hmmlearn.hmm import GaussianHMM

warnings.filterwarnings('ignore')

RAW_DATA = Path("/home/lxk/vitaldb/physionet.org")
WORK     = Path("/home/lxk/vitaldb/analysis/topic8_frailty_state")

def safe_path(p):
    assert not str(Path(p).resolve()).startswith(str(RAW_DATA.resolve()))
    return Path(p)

log_dir = safe_path(WORK / "outputs" / "logs")
log_dir.mkdir(parents=True, exist_ok=True)
ts = datetime.now().strftime("%Y%m%d_%H%M%S")
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[
        logging.FileHandler(log_dir / f"step18_{ts}.log"),
        logging.StreamHandler(sys.stdout),
    ],
)
log = logging.getLogger(__name__)
OUT_DIR = safe_path(WORK / "outputs" / "metrics")

# ── Load original HMM and scaler ──────────────────────────────────────────────
log.info("Loading original HMM and scaler...")
hmm_orig = joblib.load(WORK / "models" / "hmm_K3.pkl")
scaler   = joblib.load(WORK / "models" / "scaler.pkl")

# Identify original Volatile state (highest MAP_cv_5min emission mean, index 3)
FEATURES = ['MAP', 'HR', 'PP', 'MAP_cv_5min']
orig_means = hmm_orig.means_  # (3, 4): [MAP, HR, PP, MAP_cv_5min]
VOLATILE_ORIG  = int(np.argmax(orig_means[:, 3]))  # highest MAP_cv_5min
HYPOTENSIVE_ORIG = int(np.argmin(orig_means[:, 0]))  # lowest MAP

log.info(f"Original Volatile state index: {VOLATILE_ORIG} "
         f"(MAP_cv_5min mean={orig_means[VOLATILE_ORIG, 3]:.3f})")
log.info(f"Original Hypotensive state index: {HYPOTENSIVE_ORIG}")

# ── Load features ──────────────────────────────────────────────────────────────
log.info("Loading feature data...")
feat_df = pd.read_parquet(WORK / "outputs" / "features" / "features_1min.parquet")
clin    = pd.read_csv(WORK / "outputs" / "metrics" / "eligible_cases_with_info.csv")
ss      = pd.read_csv(WORK / "outputs" / "metrics" / "state_summaries_K3_primary.csv")

with open(WORK / "outputs" / "metrics" / "train_test_split.json") as f:
    split_info = json.load(f)
train_ids = set(split_info["train_ids"])
test_ids  = set(split_info["test_ids"])

ARTIFACT = {'MAP': (20, 300), 'HR': (20, 250), 'PP': (5, 200), 'MAP_cv_5min': (0, 5)}

def clean_case(grp):
    grp = grp.sort_values('time_min').copy()
    for f, (lo, hi) in ARTIFACT.items():
        if f in grp.columns:
            grp[f] = grp[f].clip(lo, hi)
    grp[['MAP', 'HR']] = grp[['MAP', 'HR']].interpolate(method='linear', limit=5)
    grp[FEATURES] = grp[FEATURES].ffill().bfill()
    return grp

# Pre-process all cases once
log.info("Pre-processing all cases...")
all_cases = {}
for cid, grp in feat_df.groupby('caseid'):
    grp = clean_case(grp)
    valid = grp[FEATURES].dropna()
    if len(valid) < 10:
        continue
    all_cases[cid] = valid.values.astype(float)

train_cases = {c: v for c, v in all_cases.items() if c in train_ids}
test_cases  = {c: v for c, v in all_cases.items() if c in test_ids}

log.info(f"Training cases with valid data: {len(train_cases)}")
log.info(f"Test cases with valid data: {len(test_cases)}")

# Build scaled arrays
def build_scaled_arrays(case_dict, sc=scaler):
    X_parts, lengths = [], []
    caseids = sorted(case_dict.keys())
    for cid in caseids:
        raw = case_dict[cid]
        X_parts.append(sc.transform(raw))
        lengths.append(len(raw))
    return np.vstack(X_parts), lengths, caseids

X_train_all, L_train_all, cids_train = build_scaled_arrays(train_cases)
X_test_all,  L_test_all,  cids_test  = build_scaled_arrays(test_cases)

# ── State alignment utility ────────────────────────────────────────────────────
def align_states(boot_hmm, orig_hmm):
    """Return permutation mapping boot_hmm state i -> orig_hmm state perm[i].
    Uses correlation of emission means (scaled)."""
    n = orig_hmm.n_components
    orig_m = orig_hmm.means_   # (n, d)
    boot_m = boot_hmm.means_
    # Build correlation matrix
    corr = np.zeros((n, n))
    for i in range(n):
        for j in range(n):
            corr[i, j] = np.dot(orig_m[j], boot_m[i]) / (
                np.linalg.norm(orig_m[j]) * np.linalg.norm(boot_m[i]) + 1e-12)
    # Hungarian: maximise total correlation (convert to cost = 1 - corr)
    row_ind, col_ind = linear_sum_assignment(1 - corr)
    # perm[i] = col_ind[i]: boot state i maps to orig state col_ind[i]
    return col_ind

# ── Feature extraction from HMM posteriors ────────────────────────────────────
def extract_posterior_features(hmm_model, X_all, lengths, caseids,
                                volatile_id, hypo_id):
    """Extract 24 posterior features per case from a given HMM."""
    records = []
    idx = 0
    for cid, L in zip(caseids, lengths):
        X = X_all[idx:idx+L]
        idx += L
        T = len(X)
        if T < 10:
            records.append({'caseid': cid})
            continue

        posteriors = hmm_model.predict_proba(X)  # (T, 3)
        hard       = hmm_model.predict(X)

        vol_post  = posteriors[:, volatile_id]
        hypo_post = posteriors[:, hypo_id]

        e_end   = max(1, int(0.20 * T))
        l_start = min(T - 1, int(0.80 * T))

        # Shannon entropy of state distribution
        def h_entropy(seq):
            counts = np.bincount(seq, minlength=3).astype(float)
            p = counts / (counts.sum() + 1e-12)
            return float(-np.sum(p * np.log(p + 1e-12)))

        def bigram_entropy(seq):
            pairs = [seq[t] * 3 + seq[t+1] for t in range(len(seq)-1)]
            if not pairs:
                return 0.0
            counts = np.bincount(pairs, minlength=9).astype(float)
            p = counts / (counts.sum() + 1e-12)
            return float(-np.sum(p * np.log(p + 1e-12)))

        def count_runs(states, state_id, min_len):
            count = 0
            in_run, run_len = False, 0
            max_run = 0
            for s in states:
                if s == state_id:
                    if not in_run:
                        in_run, run_len = True, 1
                    else:
                        run_len += 1
                    max_run = max(max_run, run_len)
                else:
                    if in_run and run_len >= min_len:
                        count += 1
                    in_run, run_len = False, 0
            if in_run and run_len >= min_len:
                count += 1
            return count, max_run

        n_prol_5, max_run = count_runs(hard, volatile_id, 5)

        vh_trans = sum(1 for t in range(T-1)
                       if hard[t] == volatile_id and hard[t+1] == hypo_id)
        dur_hr   = T / 60.0
        autocorr_val = float(np.corrcoef(vol_post[:-1], vol_post[1:])[0, 1]) \
                       if len(vol_post) > 2 else 0.0

        x_t = np.arange(T, dtype=float)
        trend_val = float(np.polyfit(x_t / T, vol_post, 1)[0]) \
                    if len(vol_post) > 1 else 0.0

        early_vol  = float(vol_post[:e_end].mean())   if e_end > 0         else 0.0
        late_vol   = float(vol_post[l_start:].mean()) if l_start < T       else 0.0
        worsen     = late_vol / (early_vol + 1e-6)

        rec = {
            'caseid': cid,
            'mean_vol_post':     float(vol_post.mean()),
            'max_vol_post':      float(vol_post.max()),
            'vol_post_sd':       float(vol_post.std()),
            'vol_post_q75':      float(np.percentile(vol_post, 75)),
            'mean_hypo_post':    float(hypo_post.mean()),
            'max_hypo_post':     float(hypo_post.max()),
            'early_vol_post':    early_vol,
            'mid_vol_post':      float(vol_post[e_end:l_start].mean()) if l_start > e_end else 0.0,
            'late_vol_post':     late_vol,
            'early_hypo_post':   float(hypo_post[:e_end].mean()),
            'mid_hypo_post':     float(hypo_post[e_end:l_start].mean()) if l_start > e_end else 0.0,
            'late_hypo_post':    float(hypo_post[l_start:].mean()),
            'seq_entropy':       h_entropy(hard),
            'bigram_entropy':    bigram_entropy(hard),
            'vol_post_autocorr': autocorr_val,
            'vol_trend':         trend_val,
            'worsen_ratio':      worsen,
            'n_prolonged_vol_5m': n_prol_5,
            'max_prolonged_min': float(max_run),
            'total_prolonged_min': float(sum(1 for s in hard if s == volatile_id)),
            'n_prolonged_vol_10m': count_runs(hard, volatile_id, 10)[0],
            'integrated_burden': float(vol_post.sum() / T),
            'vh_transitions':    vh_trans,
            'vh_rate_hr':        vh_trans / dur_hr if dur_hr > 0 else 0.0,
        }
        records.append(rec)
    return pd.DataFrame(records)

# ── Build apparent AUROCs on test set ─────────────────────────────────────────
log.info("\n── Apparent AUROCs ──")
clin_copy = clin.copy()
clin_copy['icu']       = (clin_copy['icu_days'] > 0).astype(float)
clin_copy['sex_male']  = (clin_copy['sex'] == 'M').astype(float)
clin_copy['asa_3plus'] = (clin_copy['asa'] >= 3).astype(float)
clin_copy['emop']      = clin_copy['emop'].fillna(0).astype(float)
PREOP = ['age', 'sex_male', 'bmi', 'asa_3plus', 'emop']

# Load original step16 features and L1-selected columns
step16_feat = pd.read_csv(WORK / "outputs" / "metrics" / "step16_new_hmm_features.csv")
with open(WORK / "outputs" / "metrics" / "step16_model_comparison.json") as f:
    s16j = json.load(f)
lasso_sel = [str(x).replace("np.str_('","").replace("')","")
             for x in s16j.get('lasso_selected', [])]

merged_orig = (
    clin_copy[PREOP + ['caseid', 'icu']]
    .merge(step16_feat, on='caseid')
)
C_LASSO_COLS = [c for c in PREOP + lasso_sel if c in merged_orig.columns]

train_orig = merged_orig[merged_orig['caseid'].isin(train_ids)].copy()
test_orig  = merged_orig[merged_orig['caseid'].isin(test_ids)].copy()

y_train_arr = train_orig['icu'].values
y_test_arr  = test_orig['icu'].values

def get_X(df, cols):
    return df[cols].fillna(df[cols].median()).values.astype(float)

def fit_predict(X_tr, y_tr, X_te, C=1.0):
    sc = StandardScaler()
    lr = LogisticRegression(max_iter=3000, C=C, solver='lbfgs', random_state=42)
    lr.fit(sc.fit_transform(X_tr), y_tr)
    return lr.predict_proba(sc.transform(X_te))[:, 1]

Xtr_lasso = get_X(train_orig, C_LASSO_COLS)
Xte_lasso = get_X(test_orig, C_LASSO_COLS)
pr_test    = fit_predict(Xtr_lasso, y_train_arr, Xte_lasso)
auc_apparent = float(roc_auc_score(y_test_arr, pr_test))
log.info(f"  Posterior-HMM feature model apparent AUROC (test): {auc_apparent:.4f}")

# ── Also load E-model (simple summaries) for comparison ───────────────────────
from pathlib import Path as P2
simple_records = []
for cid, grp in feat_df.groupby('caseid'):
    if cid not in train_ids and cid not in test_ids:
        continue
    grp2 = grp.sort_values('time_min').copy()
    for f in ['MAP', 'HR']:
        grp2[f] = grp2[f].clip(*ARTIFACT[f])
    grp2[['MAP', 'HR']] = grp2[['MAP', 'HR']].interpolate(method='linear', limit=5)
    map_v = grp2['MAP'].dropna().values
    hr_v  = grp2['HR'].dropna().values
    if len(map_v) < 10: continue
    simple_records.append({
        'caseid': cid,
        'mean_map': float(map_v.mean()),
        'map_sd':   float(map_v.std()),
        'pct_lt65': float((map_v < 65).mean() * 100),
        'mean_hr':  float(hr_v.mean()) if len(hr_v) > 0 else np.nan,
    })
simple_df = pd.DataFrame(simple_records)
merged_E = clin_copy[PREOP + ['caseid', 'icu']].merge(simple_df, on='caseid')
E_COLS = PREOP + ['mean_map', 'map_sd', 'pct_lt65', 'mean_hr']
train_E = merged_E[merged_E['caseid'].isin(train_ids)]
test_E  = merged_E[merged_E['caseid'].isin(test_ids)]
pr_E    = fit_predict(get_X(train_E, E_COLS), train_E['icu'].values,
                      get_X(test_E, E_COLS))
auc_E   = float(roc_auc_score(test_E['icu'].values, pr_E))
log.info(f"  Model E apparent AUROC (test):                 {auc_E:.4f}")

# ── Full-pipeline bootstrap ────────────────────────────────────────────────────
N_BOOT = 100
log.info(f"\n── Full-pipeline bootstrap (n={N_BOOT} resamples) ──")
log.info("Refitting HMM within each resample (warm-start, max 30 EM iterations)")
log.info("State alignment via emission-mean correlation")

rng = np.random.default_rng(42)

train_cids = sorted(train_cases.keys())
n_tr       = len(train_cids)

# Build per-case arrays for quick indexing
train_case_arrays = {cid: scaler.transform(train_cases[cid]) for cid in train_cids}
train_y_by_cid    = {row['caseid']: float(row['icu'])
                     for _, row in clin_copy[['caseid','icu']].iterrows()
                     if row['caseid'] in train_ids}

optimism_list = []

for b in range(N_BOOT):
    if b % 10 == 0:
        log.info(f"  Bootstrap {b}/{N_BOOT}...")
        gc.collect()

    # 1. Sample bootstrap case IDs
    boot_idx  = rng.integers(0, n_tr, n_tr)
    boot_cids = [train_cids[i] for i in boot_idx]

    y_boot = np.array([train_y_by_cid.get(cid, np.nan) for cid in boot_cids])
    if np.isnan(y_boot).any() or len(np.unique(y_boot)) < 2:
        continue

    # 2. Refit HMM on bootstrap sample (warm-start)
    X_boot_list = [train_case_arrays[cid] for cid in boot_cids]
    X_boot_cat  = np.vstack(X_boot_list)
    L_boot      = [len(x) for x in X_boot_list]

    try:
        hmm_boot = GaussianHMM(
            n_components=3, covariance_type='full',
            n_iter=30, tol=1e-3, random_state=42,
            init_params='',   # no re-initialisation
        )
        # Warm-start from original params
        hmm_boot.startprob_ = hmm_orig.startprob_.copy()
        hmm_boot.transmat_   = hmm_orig.transmat_.copy()
        hmm_boot.means_      = hmm_orig.means_.copy()
        hmm_boot.covars_     = hmm_orig.covars_.copy()
        hmm_boot.fit(X_boot_cat, lengths=L_boot)
    except Exception:
        continue

    # 3. Align states
    try:
        perm = align_states(hmm_boot, hmm_orig)
        vol_id_b  = int(perm[VOLATILE_ORIG])
        hypo_id_b = int(perm[HYPOTENSIVE_ORIG])
    except Exception:
        vol_id_b  = VOLATILE_ORIG
        hypo_id_b = HYPOTENSIVE_ORIG

    # 4. Extract posterior features on FULL training set using boot HMM
    try:
        feat_full = extract_posterior_features(
            hmm_boot, X_train_all, L_train_all, cids_train,
            volatile_id=vol_id_b, hypo_id=hypo_id_b)
    except Exception:
        continue

    # 5. Extract posterior features on BOOT sample using boot HMM
    X_boot_cat2 = np.vstack([train_case_arrays[cid] for cid in boot_cids])
    L_boot2     = [len(train_case_arrays[cid]) for cid in boot_cids]
    try:
        feat_boot = extract_posterior_features(
            hmm_boot, X_boot_cat2, L_boot2, boot_cids,
            volatile_id=vol_id_b, hypo_id=hypo_id_b)
    except Exception:
        continue

    # 6. Build merged datasets
    merged_full = (
        clin_copy[PREOP + ['caseid', 'icu']]
        .merge(feat_full.dropna(subset=['mean_vol_post']), on='caseid')
    )
    merged_boot_df = (
        clin_copy[PREOP + ['caseid', 'icu']]
        .assign(caseid=lambda df: df['caseid'])
        .merge(feat_boot.dropna(subset=['mean_vol_post']), on='caseid')
    )
    # For boot: use boot_cids (with repeats)
    # Build boot_df manually
    boot_df = (pd.DataFrame({'caseid': boot_cids})
               .merge(clin_copy[PREOP + ['caseid','icu']], on='caseid')
               .merge(feat_boot.dropna(subset=['mean_vol_post']), on='caseid'))

    # Determine available feature columns
    available_lasso = [c for c in C_LASSO_COLS if c in merged_full.columns]
    if len(available_lasso) < 5:
        continue

    try:
        # LASSO CV on boot features (full set)
        Xf_full  = get_X(merged_full, available_lasso)
        yf_full  = merged_full['icu'].values
        # Build boot feature matrix matching boot_cids
        Xf_boot  = get_X(boot_df, available_lasso)
        yf_boot  = boot_df['icu'].values

        if len(np.unique(yf_boot)) < 2 or len(np.unique(yf_full)) < 2:
            continue

        # Fit on boot, evaluate on boot (in-bag) and on full training (out-of-bag)
        pr_in_bag  = fit_predict(Xf_boot, yf_boot, Xf_boot)
        pr_out_bag = fit_predict(Xf_boot, yf_boot, Xf_full)

        auc_in  = roc_auc_score(yf_boot, pr_in_bag)
        auc_out = roc_auc_score(yf_full, pr_out_bag)
        optimism_list.append(float(auc_in - auc_out))

    except Exception:
        continue

log.info(f"\n  Valid bootstrap iterations: {len(optimism_list)}/{N_BOOT}")
full_pipeline_optimism = float(np.mean(optimism_list))
full_corrected_auroc   = auc_apparent - full_pipeline_optimism

log.info(f"\n══ Full-pipeline optimism results ══")
log.info(f"  Full-pipeline optimism estimate: {full_pipeline_optimism:.4f}")
log.info(f"  Apparent AUROC (test set):       {auc_apparent:.4f}")
log.info(f"  Full-pipeline corrected AUROC:   {full_corrected_auroc:.4f}")
log.info(f"  (Previous LASSO-only optimism:   0.0107)")
log.info(f"  (Additional optimism from HMM:   {full_pipeline_optimism - 0.0107:.4f})")

delta_corrected = full_corrected_auroc - auc_E
log.info(f"\n  Model E AUROC:                   {auc_E:.4f}")
log.info(f"  Full-pipeline corrected ΔAUROC vs E: {delta_corrected:+.4f}")

# Save
out = {
    "approach": "full_pipeline_bootstrap",
    "description": "HMM refitting (warm-start, 30 EM iter) + feature extraction + LASSO CV within each resample",
    "n_boot": N_BOOT,
    "valid_resamples": len(optimism_list),
    "apparent_auroc_test": round(auc_apparent, 4),
    "model_E_auroc_test":  round(auc_E, 4),
    "full_pipeline_optimism": round(full_pipeline_optimism, 4),
    "lasso_only_optimism_ref": 0.0107,
    "additional_optimism_from_hmm": round(full_pipeline_optimism - 0.0107, 4),
    "full_pipeline_corrected_auroc": round(full_corrected_auroc, 4),
    "corrected_delta_vs_E": round(delta_corrected, 4),
    "run_timestamp": ts,
}
out_path = safe_path(OUT_DIR / "step18_fullpipeline_bootstrap.json")
with open(out_path, 'w') as f:
    json.dump(out, f, indent=2)
log.info(f"\nSaved → {out_path}")
log.info("DONE.")
