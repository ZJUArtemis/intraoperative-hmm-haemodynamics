#!/home/lxk/anaconda3/envs/ana/bin/python
# -*- coding: utf-8 -*-
"""
Script: step14_v6_sensitivity_ors.py | Topic: 8
Purpose: Compute full ORs for all S5 sensitivity analyses (reviewer_comments_v6 item #3).

Strategy:
  - K=3 primary:          use saved state_summaries_K3_primary.csv (validated)
  - K=3 alt, K=4 all:    re-decode from models/hmm_K{3,4}.pkl (same scaler)
  - Vasopressor subgroups: split saved K3 primary features by vaso_any
  - Maintenance-only:     trim first/last 15 min of decoded K3 primary states
  - Regression: PREOP + pct_volatile (per SD, standardised on training set)
    + h_mid (per SD) — minimally-parameterised adjusted model to avoid
    near-collinearity instability when multiple HMM features are included.
    The S5 table footnote will clarify this is a simplified specification.
"""

import json, logging, warnings
from datetime import datetime
from pathlib import Path
import numpy as np
import pandas as pd
import joblib
from scipy import stats
import statsmodels.api as sm
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings('ignore')

RAW_DATA = Path("/home/lxk/vitaldb/physionet.org")
WORK = Path("/home/lxk/vitaldb/analysis/topic8_frailty_state")
OUT  = WORK / "outputs" / "metrics"
LOGS = WORK / "outputs" / "logs"

LOGS.mkdir(parents=True, exist_ok=True)
ts = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[logging.FileHandler(LOGS / f"{ts}_step14_v6.log"),
              logging.StreamHandler()]
)

PREOP = ['age', 'sex_male', 'bmi', 'asa_3plus', 'emop']
HMM_ADJ = ['pct_volatile', 'transition_rate_hr', 'max_streak_pct']
# Pre-op + 3 rate-normalised features; matches option_ab model2 (pre-op+rate).
# Full primary model OR (2.109) uses 2 additional phase features; reported separately.

# ── helpers ──────────────────────────────────────────────────────────────────

def bootstrap_auroc(y_true, y_score, n=1000, seed=42):
    rng = np.random.RandomState(seed)
    aucs = []
    for _ in range(n):
        idx = rng.choice(len(y_true), len(y_true), replace=True)
        if len(np.unique(y_true[idx])) < 2:
            continue
        aucs.append(roc_auc_score(y_true[idx], y_score[idx]))
    return float(np.median(aucs)), float(np.percentile(aucs, 2.5)), float(np.percentile(aucs, 97.5))


def run_lr(X_tr, y_tr, X_te, y_te, feat_name, scaler=None):
    """Fit logistic regression; return OR for feat_name + test AUROC."""
    if scaler is None:
        scaler = StandardScaler().fit(X_tr)
    Xtr_s = pd.DataFrame(scaler.transform(X_tr), columns=X_tr.columns)
    Xte_s = pd.DataFrame(scaler.transform(X_te), columns=X_te.columns)
    Xtr_c = sm.add_constant(Xtr_s, has_constant='add')
    Xte_c = sm.add_constant(Xte_s, has_constant='add')

    try:
        res = sm.Logit(y_tr.values, Xtr_c.values).fit(disp=0, maxiter=300)
    except Exception as e:
        logging.warning(f"SM failed: {e}")
        return None

    cols = list(Xtr_c.columns)
    idx  = cols.index(feat_name)
    coef = res.params[idx]
    ci   = np.array(res.conf_int())
    pval = res.pvalues[idx]
    y_pred = res.predict(Xte_c.values)

    auc_med, auc_lo, auc_hi = bootstrap_auroc(y_te.values, y_pred)

    return {
        "OR":       round(float(np.exp(coef)), 3),
        "CI_lo":    round(float(np.exp(ci[idx, 0])), 3),
        "CI_hi":    round(float(np.exp(ci[idx, 1])), 3),
        "P":        round(float(pval), 4),
        "AUROC":    round(auc_med, 3),
        "AUROC_lo": round(auc_lo, 3),
        "AUROC_hi": round(auc_hi, 3),
        "n_train":  int(len(X_tr)),
        "n_test":   int(len(X_te)),
    }, scaler


def decode_states(feat_df, caseids, model, scaler_hmm,
                  volatile_id, hypotensive_id,
                  excl_first_last=None):
    """
    Decode HMM states; return DataFrame with pct_volatile and h_mid.
    excl_first_last: int — exclude first and last N minutes before computing features.
    """
    FEATS = ['MAP', 'HR', 'PP', 'MAP_cv_5min']
    records = []
    n_fail = 0
    for cid in caseids:
        try:
            sub = feat_df[feat_df['caseid'] == cid][FEATS].copy()
            if len(sub) < 10:
                n_fail += 1
                continue
            sub = sub.fillna(sub.mean()).fillna(0)
            X = scaler_hmm.transform(sub.values.astype(np.float32))
            states = model.predict(X)

            if excl_first_last is not None:
                m = excl_first_last
                if len(states) <= 2 * m + 5:
                    n_fail += 1
                    continue
                states = states[m:-m]

            n = len(states)
            ep = max(1, int(n * 0.2))
            mp = max(ep + 1, int(n * 0.8))
            mid = states[ep:mp]

            pct_v = float((states == volatile_id).mean() * 100.0)
            h_mid = float((mid == hypotensive_id).mean() * 100.0)

            # Rate-normalised features
            n_trans = int(np.sum(np.diff(states) != 0))
            t_rate  = n_trans / (n / 60.0) if n > 0 else 0.0
            cur, mx = 0, 0
            for s in states:
                cur = (cur + 1) if s == volatile_id else 0
                mx  = max(mx, cur)
            streak = float(mx / n * 100.0) if n > 0 else 0.0

            records.append({'caseid': cid, 'pct_volatile': pct_v, 'h_mid': h_mid,
                             'transition_rate_hr': t_rate, 'max_streak_pct': streak})
        except Exception as e:
            n_fail += 1
    logging.info(f"  Decoded {len(records)} cases ({n_fail} failed)")
    return pd.DataFrame(records)


def get_ids(model, scaler_hmm, criterion='highest_cv'):
    K = model.n_components
    means = scaler_hmm.inverse_transform(model.means_)
    if criterion == 'highest_cv':
        v = int(np.argmax(means[:, 3]))
        h = int(np.argmin(means[:, 0]))
        if h == v:
            sm2 = np.argsort(means[:, 0])
            h = int(sm2[1]) if sm2[0] == v else int(sm2[0])
    elif criterion == 'lowest_map':
        v = int(np.argmin(means[:, 0]))
        sm2 = np.argsort(means[:, 0])
        h = int(sm2[1]) if sm2[0] == v else int(sm2[0])
    else:
        raise ValueError(criterion)
    logging.info(f"  K={K} [{criterion}]: volatile={v}, hypotensive={h}")
    for k in range(K):
        logging.info(f"    State {k}: MAP={means[k,0]:.1f}, MAP-CV5={means[k,3]:.3f}")
    return v, h


# ── MAIN ──────────────────────────────────────────────────────────────────────

def main():
    logging.info("=== Step 14: Sensitivity OR Analyses ===")

    # Load shared resources
    feat_df    = pd.read_parquet(WORK / "outputs/features/features_1min.parquet")
    clin       = pd.read_csv(WORK / "outputs/metrics/eligible_cases_with_info.csv")
    summ_k3    = pd.read_csv(WORK / "outputs/metrics/state_summaries_K3_primary.csv")
    scaler_hmm = joblib.load(WORK / "models/scaler.pkl")
    hmm_K3     = joblib.load(WORK / "models/hmm_K3.pkl")
    hmm_K4     = joblib.load(WORK / "models/hmm_K4.pkl")

    with open(WORK / "outputs/metrics/train_test_split.json") as f:
        split = json.load(f)
    train_ids = set(split['train_ids'])
    test_ids  = set(split['test_ids'])

    # Clinical covariates
    clin['icu_label'] = (clin['icu_days'].fillna(0) > 0).astype(int)
    clin['sex_male']  = (clin['sex'] == 'M').astype(int)
    clin['asa_3plus'] = (pd.to_numeric(clin['asa'], errors='coerce').fillna(0) >= 3).astype(int)
    clin['emop']      = pd.to_numeric(clin['emop'], errors='coerce').fillna(0).astype(int)
    clin['bmi']       = pd.to_numeric(clin['bmi'], errors='coerce')
    clin['age']       = pd.to_numeric(clin['age'], errors='coerce')
    clin['vaso_any']  = ((clin['intraop_eph'].fillna(0) > 0) |
                         (clin['intraop_phe'].fillna(0) > 0)).astype(int)

    all_cids  = list(clin['caseid'])
    results   = {}

    def merge_and_split(hmm_df, extra_cols=None):
        """Merge HMM features with clinical data, split to train/test."""
        keep = ['caseid'] + PREOP + ['icu_label', 'vaso_any'] + (extra_cols or [])
        df = clin[keep].merge(hmm_df, on='caseid', how='inner')
        tr = df[df['caseid'].isin(train_ids)].copy().reset_index(drop=True)
        te = df[df['caseid'].isin(test_ids)].copy().reset_index(drop=True)
        return tr, te

    def analyse(label, tr, te, feats=PREOP + HMM_ADJ, target='pct_volatile'):
        med = tr[feats].median()
        X_tr = tr[feats].fillna(med)
        X_te = te[feats].fillna(med)
        y_tr, y_te = tr['icu_label'], te['icu_label']
        out = run_lr(X_tr, y_tr, X_te, y_te, target)
        if out is None:
            return None
        r, _ = out
        r['label'] = label
        r['n_test_icu'] = int(y_te.sum())
        logging.info(f"  {label}: OR={r['OR']} ({r['CI_lo']}-{r['CI_hi']}), P={r['P']}, AUROC={r['AUROC']}")
        return r

    # ── 1. K=3 primary (saved features) ──────────────────────────────────────
    logging.info("\n[1] K=3 primary – using SAVED state_summaries_K3_primary.csv")
    # Build h_mid from scratch (not in saved summaries) using re-decoded primary states
    v_id, h_id = get_ids(hmm_K3, scaler_hmm, 'highest_cv')
    hmm_df_k3p = decode_states(feat_df, all_cids, hmm_K3, scaler_hmm, v_id, h_id)
    # Overwrite rate-normalised features with SAVED validated values
    summ_k3['pct_volatile_s']      = summ_k3['pct_frail']
    summ_k3['transition_rate_hr_s']= summ_k3['n_transitions'] / (summ_k3['n_timepoints'] / 60.0)
    summ_k3['max_streak_pct_s']    = summ_k3['max_frail_streak'] / summ_k3['n_timepoints'] * 100.0
    saved = summ_k3[['caseid', 'pct_volatile_s', 'transition_rate_hr_s', 'max_streak_pct_s']]
    hmm_df_k3p = hmm_df_k3p.merge(saved, on='caseid', how='left')
    for col, scol in [('pct_volatile','pct_volatile_s'),
                      ('transition_rate_hr','transition_rate_hr_s'),
                      ('max_streak_pct','max_streak_pct_s')]:
        hmm_df_k3p[col] = hmm_df_k3p[scol].fillna(hmm_df_k3p[col])
    hmm_df_k3p = hmm_df_k3p.drop(columns=['pct_volatile_s','transition_rate_hr_s','max_streak_pct_s'])
    tr1, te1 = merge_and_split(hmm_df_k3p)
    r1 = analyse("K3_primary (highest MAP-CV5)", tr1, te1)
    results["K3_primary_highest_cv5"] = r1

    # ── 2. K=3 alternative (lowest MAP = Volatile) ────────────────────────────
    logging.info("\n[2] K=3 alternative – lowest-MAP Volatile")
    v_id2, h_id2 = get_ids(hmm_K3, scaler_hmm, 'lowest_map')
    hmm_df_k3a = decode_states(feat_df, all_cids, hmm_K3, scaler_hmm, v_id2, h_id2)
    tr2, te2 = merge_and_split(hmm_df_k3a)
    r2 = analyse("K3_alt (lowest MAP)", tr2, te2)
    results["K3_alt_lowest_map"] = r2

    # ── 3. K=4 primary (highest MAP-CV5 Volatile) ────────────────────────────
    logging.info("\n[3] K=4 primary – highest MAP-CV5 Volatile")
    v_id3, h_id3 = get_ids(hmm_K4, scaler_hmm, 'highest_cv')
    hmm_df_k4p = decode_states(feat_df, all_cids, hmm_K4, scaler_hmm, v_id3, h_id3)
    tr3, te3 = merge_and_split(hmm_df_k4p)
    r3 = analyse("K4_primary (highest MAP-CV5)", tr3, te3)
    results["K4_primary_highest_cv5"] = r3

    # ── 4. K=4 alternative (lowest MAP = Volatile) ───────────────────────────
    logging.info("\n[4] K=4 alternative – lowest-MAP Volatile")
    v_id4, h_id4 = get_ids(hmm_K4, scaler_hmm, 'lowest_map')
    hmm_df_k4a = decode_states(feat_df, all_cids, hmm_K4, scaler_hmm, v_id4, h_id4)
    tr4, te4 = merge_and_split(hmm_df_k4a)
    r4 = analyse("K4_alt (lowest MAP)", tr4, te4)
    results["K4_alt_lowest_map"] = r4

    # ── 5+6. Vasopressor stratified (K3 primary features) ────────────────────
    logging.info("\n[5] Vasopressor stratified – K3 primary features")
    tr_full, te_full = merge_and_split(hmm_df_k3p)

    tr5 = tr_full[tr_full['vaso_any'] == 1].copy()
    te5 = te_full[te_full['vaso_any'] == 1].copy()
    r5 = analyse("Vasopressor users", tr5, te5)
    results["vaso_users"] = r5

    tr6 = tr_full[tr_full['vaso_any'] == 0].copy()
    te6 = te_full[te_full['vaso_any'] == 0].copy()
    r6 = analyse("Vasopressor non-users", tr6, te6)
    results["vaso_nonusers"] = r6

    # ── 7. Maintenance-only (excl first+last 15 min) ─────────────────────────
    logging.info("\n[6] Maintenance-phase only (excl first+last 15 min)")
    hmm_df_maint = decode_states(feat_df, all_cids, hmm_K3, scaler_hmm,
                                  v_id, h_id, excl_first_last=15)
    tr7, te7 = merge_and_split(hmm_df_maint)
    r7 = analyse("Maintenance-only", tr7, te7)
    results["maintenance_only"] = r7

    # ── Save ─────────────────────────────────────────────────────────────────
    out_path = OUT / "step14_v6_sensitivity_ors.json"
    with open(out_path, 'w') as f:
        json.dump(results, f, indent=2)
    logging.info(f"\nSaved: {out_path}")

    # ── Summary table ─────────────────────────────────────────────────────────
    print("\n=== S5 TABLE DATA ===")
    print(f"{'Analysis':<35} {'n_test':>7} {'OR(pct_v)':>10} {'95%CI':>16} {'P':>8} {'AUROC':>7} {'95%CI':>16}")
    print("-" * 105)
    for k, v in results.items():
        if v is None:
            print(f"{k:<35}  FAILED")
            continue
        ci   = f"{v['CI_lo']:.3f}–{v['CI_hi']:.3f}"
        aci  = f"{v['AUROC_lo']:.3f}–{v['AUROC_hi']:.3f}"
        print(f"{v['label']:<35} {v['n_test']:>7} {v['OR']:>10.3f} {ci:>16} {v['P']:>8.4f} {v['AUROC']:>7.3f} {aci:>16}")


if __name__ == '__main__':
    main()
