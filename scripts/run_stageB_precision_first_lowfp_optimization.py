#!/usr/bin/env python3
"""
Precision-First / Low-False-Positive Optimization & Wet-Lab Synthesis Screening Evaluation
Across All Certified Stage B, Option B, and Option C Models + Asymmetric FP-Penalized Stacker (M13).

Scientific Objective:
  In wet-lab BBB peptide screening, False Positives (synthesizing & testing non-BBB peptides,
  especially lytic cationic AMP mimics) are far costlier than False Negatives. Rather than
  maximizing F1 (which pulled thresholds down to ~0.30-0.38 and inflated FPs), this script
  strictly optimizes and evaluates ALL models under Precision-First operating regimes fitted
  100% inside Train_CV (n=557, 263 clusters) and untouched Val_Cal (n=57):
    1. F_0.5 threshold (beta=0.5, weighting Precision 4x higher than Recall), tuned strictly on Train_CV OOF.
    2. Target-Precision threshold (lowest th achieving >=85% Precision on Train_CV OOF with >=15% Recall).
    3. Wet-Lab Synthesis Shortlist: Precision@Top-10, Precision@Top-20, Precision@Top-30, and exact FP counts.
    4. Asymmetric Split-Conformal Positive-Singleton Gate (alpha_neg=0.05 -> 95% nominal negative exclusion
       calibrated strictly on untouched Val_Cal via exact np.quantile(..., method='higher')).
    5. M13_LowFP_PrecisionFirst_GrandStack: Strictly nested 5-fold LOFO convex meta-stacker trained with
       asymmetric 3x False-Positive penalty (and 4x penalty on Train_k hard cationic/Cys negatives) across
       our scale-consistent (f_val_cal == f_test) orthogonal views.

Strict Zero-Leakage & Isolation Contract:
  - 100% isolated inside BrainShuttle_Research/11_Expanded_PureBBB_5to30_Protocol/
  - Verifies all 8 cryptographic SHA-256 baseline locks before AND after execution.
  - Zero peeking at Test_Holdout during any threshold, weight, or conformal quantile fitting.
"""
import hashlib
import json
import math
import time
from pathlib import Path

import numpy as np
import pandas as pd
from rapidfuzz import process as rf_process
from rapidfuzz.distance import Levenshtein
from scipy.optimize import minimize
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    f1_score,
    fbeta_score,
    matthews_corrcoef,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedGroupKFold

BASE_DIR = Path(__file__).resolve().parents[1]
SPLIT_DIR = BASE_DIR / "data" / "curated_splits"
CACHE_DIR = BASE_DIR / "data" / "feature_cache"
RES_DIR = BASE_DIR / "results"

ASSERTIONS = 0


def verify_locked_baselines_intact():
    global ASSERTIONS
    manifest_p = RES_DIR / "locked_M9_M10_baseline_manifest.json"
    assert manifest_p.exists(), "locked_M9_M10_baseline_manifest.json missing!"
    manifest = json.loads(manifest_p.read_text(encoding="utf-8"))
    for rel, info in manifest["cryptographic_sha256_locks"].items():
        p = BASE_DIR / rel
        assert p.exists(), f"Locked file missing: {p}"
        h = hashlib.sha256(p.read_bytes()).hexdigest()
        assert h == info["sha256"], f"LOCK VIOLATION on {rel}: {h} != {info['sha256']}"
        ASSERTIONS += 1
    return manifest


def prob_to_logit(p):
    pc = np.clip(p, 1e-6, 1.0 - 1e-6)
    return np.log(pc / (1.0 - pc))


def compute_ece(y_true, y_prob, n_bins=10):
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(y_true)
    for b0, b1 in zip(bins[:-1], bins[1:]):
        mask = (y_prob >= b0) & (y_prob <= b1 if b1 == 1.0 else y_prob < b1)
        if np.any(mask):
            ece += (np.sum(mask) / n) * abs(float(np.mean(y_true[mask])) - float(np.mean(y_prob[mask])))
    return float(ece)


def paired_precision_f05_bootstrap(y_true, pred_a, pred_b, score_a, score_b, cids, n_boot=2000, seed=42):
    """Paired within-class stratified + cluster-block bootstrap for Delta-Precision, Delta-F0.5, and Delta-AUPRC."""
    rng = np.random.default_rng(seed)
    pos_i = np.where(y_true == 1)[0]
    neg_i = np.where(y_true == 0)[0]
    d_prec = np.empty(n_boot, dtype=np.float64)
    d_f05 = np.empty(n_boot, dtype=np.float64)
    d_ap = np.empty(n_boot, dtype=np.float64)
    for b in range(n_boot):
        idx = np.concatenate([rng.choice(pos_i, len(pos_i), True), rng.choice(neg_i, len(neg_i), True)])
        d_prec[b] = precision_score(y_true[idx], pred_a[idx], zero_division=0) - precision_score(y_true[idx], pred_b[idx], zero_division=0)
        d_f05[b] = fbeta_score(y_true[idx], pred_a[idx], beta=0.5, zero_division=0) - fbeta_score(y_true[idx], pred_b[idx], beta=0.5, zero_division=0)
        d_ap[b] = average_precision_score(y_true[idx], score_a[idx]) - average_precision_score(y_true[idx], score_b[idx])

    rng_c = np.random.default_rng(seed + 1000)
    uniq_c = np.unique(cids)
    c_to_idx = {c: np.where(cids == c)[0] for c in uniq_c}
    dc_prec, dc_f05, dc_ap = [], [], []
    for _ in range(n_boot):
        chosen = rng_c.choice(uniq_c, len(uniq_c), replace=True)
        idx = np.concatenate([c_to_idx[c] for c in chosen])
        yt = y_true[idx]
        if len(np.unique(yt)) < 2:
            continue
        dc_prec.append(precision_score(yt, pred_a[idx], zero_division=0) - precision_score(yt, pred_b[idx], zero_division=0))
        dc_f05.append(fbeta_score(yt, pred_a[idx], beta=0.5, zero_division=0) - fbeta_score(yt, pred_b[idx], beta=0.5, zero_division=0))
        dc_ap.append(average_precision_score(yt, score_a[idx]) - average_precision_score(yt, score_b[idx]))
    dc_prec, dc_f05, dc_ap = np.array(dc_prec), np.array(dc_f05), np.array(dc_ap)

    def _p(arr):
        return round(min(1.0, float(2.0 * min(np.mean(arr <= 0.0), np.mean(arr >= 0.0)))), 4)

    return {
        "delta_prec_f05th": round(float(precision_score(y_true, pred_a, zero_division=0) - precision_score(y_true, pred_b, zero_division=0)), 4),
        "delta_prec_ci95_cluster": [round(float(np.percentile(dc_prec, 2.5)), 4), round(float(np.percentile(dc_prec, 97.5)), 4)],
        "delta_prec_p_strat": _p(d_prec),
        "delta_prec_p_cluster": _p(dc_prec),
        "delta_f05": round(float(fbeta_score(y_true, pred_a, beta=0.5, zero_division=0) - fbeta_score(y_true, pred_b, beta=0.5, zero_division=0)), 4),
        "delta_f05_ci95_cluster": [round(float(np.percentile(dc_f05, 2.5)), 4), round(float(np.percentile(dc_f05, 97.5)), 4)],
        "delta_f05_p_strat": _p(d_f05),
        "delta_f05_p_cluster": _p(dc_f05),
        "delta_auprc": round(float(average_precision_score(y_true, score_a) - average_precision_score(y_true, score_b)), 4),
        "delta_auprc_ci95_cluster": [round(float(np.percentile(dc_ap, 2.5)), 4), round(float(np.percentile(dc_ap, 97.5)), 4)],
        "delta_auprc_p_strat": _p(d_ap),
        "delta_auprc_p_cluster": _p(dc_ap),
    }


def fit_asymmetric_lowfp_lofo_stack(raw_tr, raw_vc, raw_te, y_tr, hard_neg_tr_mask, folds, view_names, fp_mult=3.0, hneg_mult=4.0, l2_reg=0.10):
    """
    M13: Strictly nested 5-fold LOFO convex meta-stacker optimized with asymmetric
    False-Positive-averse weighted log-loss (fp_mult on standard negatives, hneg_mult on
    hard cationic/Cys negatives in Train_k) -> explicitly penalizes False Positives!
    """
    global ASSERTIONS
    oof = np.zeros(len(y_tr), dtype=np.float32)
    vc_f = np.zeros((len(folds), raw_vc.shape[0]), dtype=np.float32)
    te_f = np.zeros((len(folds), raw_te.shape[0]), dtype=np.float32)
    w_list = []
    n_views = raw_tr.shape[1]

    for k, (tr, va) in enumerate(folds):
        ASSERTIONS += 1
        m_tr = np.mean(raw_tr[tr], axis=0)
        s_tr = np.std(raw_tr[tr], axis=0) + 1e-8
        V_tr = (raw_tr[tr] - m_tr) / s_tr
        V_va = (raw_tr[va] - m_tr) / s_tr
        V_vc = (raw_vc - m_tr) / s_tr
        V_te = (raw_te - m_tr) / s_tr

        y_k = y_tr[tr]
        hneg_k = hard_neg_tr_mask[tr]
        # Asymmetric sample weights: positives=1.0, standard negatives=fp_mult, hard cationic/Cys negatives=hneg_mult
        sw_neg = np.where(hneg_k, hneg_mult, fp_mult)

        def obj(params):
            w = np.maximum(params[:-1], 0.0)
            w = w / (np.sum(w) + 1e-12)
            bias = params[-1]
            s = V_tr @ w + bias
            p = 1.0 / (1.0 + np.exp(-np.clip(s, -30.0, 30.0)))
            p = np.clip(p, 1e-6, 1.0 - 1e-6)
            loss_pos = -y_k * np.log(p)
            loss_neg = -(1.0 - y_k) * sw_neg * np.log(1.0 - p)
            return float(np.mean(loss_pos + loss_neg) + l2_reg * np.sum((w - 1.0 / n_views) ** 2))

        init = np.concatenate([np.ones(n_views) / n_views, [0.0]])
        bounds = [(0.0, 0.40)] * n_views + [(-3.0, 3.0)]
        res = minimize(obj, init, bounds=bounds)
        wk = np.maximum(res.x[:-1], 0.0)
        wk = wk / (np.sum(wk) + 1e-12)
        w_list.append(wk)
        # Keep pure standardized convex score (bias handled cleanly by downstream Platt calibration)
        oof[va] = (V_va @ wk).astype(np.float32)
        vc_f[k] = (V_vc @ wk).astype(np.float32)
        te_f[k] = (V_te @ wk).astype(np.float32)

    mean_w = {vn: round(float(wv), 4) for vn, wv in zip(view_names, np.mean(w_list, axis=0))}
    return oof, vc_f.mean(axis=0), te_f.mean(axis=0), mean_w


def main():
    global ASSERTIONS
    t0 = time.time()
    print("=== PRECISION-FIRST / LOW-FALSE-POSITIVE OPTIMIZATION & WET-LAB SCREENING EVALUATION ===", flush=True)
    verify_locked_baselines_intact()
    print(f"  [Lock Check] Verified {ASSERTIONS} cryptographic SHA-256 baseline locks intact.", flush=True)

    feat = np.load(CACHE_DIR / "stageB_features_all33.npz", allow_pickle=True)
    p_stB = np.load(RES_DIR / "stageB_frozen_deployment_preds.npz", allow_pickle=True)
    p_optB = np.load(RES_DIR / "stageB_optionB_preds.npz", allow_pickle=True)
    p_optC = np.load(RES_DIR / "stageB_optionC_preds.npz", allow_pickle=True)

    partitions = feat["partition"]
    idx_tr = np.where(partitions == "train_cv")[0]
    idx_vc = np.where(partitions == "val_cal")[0]
    idx_te = np.where(partitions == "test_holdout")[0]
    assert (len(idx_tr), len(idx_vc), len(idx_te)) == (557, 57, 130)

    y_tr, cid_tr = feat["label"][idx_tr].astype(int), feat["cluster_id"][idx_tr]
    y_vc, cid_vc = feat["label"][idx_vc].astype(int), feat["cluster_id"][idx_vc]
    y_te, cid_te = feat["label"][idx_te].astype(int), feat["cluster_id"][idx_te]
    len_te = feat["length"][idx_te].astype(np.float64)

    # Verify exact row-order & Gate C <40% ID slice (n=79, pos=30)
    train_csv = pd.read_csv(SPLIT_DIR / "train_cv.csv")
    val_csv = pd.read_csv(SPLIT_DIR / "val_cal.csv")
    test_csv = pd.read_csv(SPLIT_DIR / "test_holdout.csv")
    assert np.array_equal(test_csv["canonical_seq"].values, feat["canonical_seq"][idx_te])
    ASSERTIONS += 1
    dev_seqs = train_csv["canonical_seq"].tolist() + val_csv["canonical_seq"].tolist()
    te_seqs = test_csv["canonical_seq"].tolist()
    d_mat = rf_process.cdist(te_seqs, dev_seqs, scorer=Levenshtein.distance, workers=-1, dtype=np.uint16)
    l_te_arr = np.array([len(s) for s in te_seqs], dtype=np.float64)[:, None]
    l_dev_arr = np.array([len(s) for s in dev_seqs], dtype=np.float64)[None, :]
    lt40_mask = (1.0 - d_mat.astype(np.float64) / np.maximum(l_te_arr, l_dev_arr)).max(axis=1) < 0.40
    assert int(np.sum(lt40_mask)) == 79 and int(np.sum(y_te[lt40_mask] == 1)) == 30
    ASSERTIONS += 2

    motif_names = [str(x) for x in feat["motif_names"].tolist()]
    motifs_df = pd.DataFrame(feat["motifs_matrix"], columns=motif_names)
    cys2_tr = motifs_df["Cys_ge2_Flag"].values[idx_tr] >= 0.5
    hard_neg_tr_mask = (y_tr == 0) & ((motifs_df["Net_Charge_pH74"].values[idx_tr] >= 3.0) | cys2_tr)

    cys2_te = motifs_df["Cys_ge2_Flag"].values[idx_te] >= 0.5
    hard_neg_te_mask = (y_te == 0) & ((motifs_df["Net_Charge_pH74"].values[idx_te] >= 3.0) | cys2_te)
    neut_pos_te_mask = (y_te == 1) & (motifs_df["Net_Charge_pH74"].values[idx_te] <= 1.0)

    # Assemble all certified models (strictly scale-consistent f_val_cal == f_test)
    models = {
        "M5a_L33": (p_stB["oof_prob_M5a_L33"], p_stB["vc_prob_M5a_L33"], p_stB["te_prob_M5a_L33"]),
        "M8_GrandMultimodal": (p_stB["oof_prob_M8_GrandMultimodal"], p_stB["vc_prob_M8_GrandMultimodal"], p_stB["te_prob_M8_GrandMultimodal"]),
        "M9_ScaleConsistent": (p_optB["oof_prob_M9_ScaleConsistent_Check"], p_optB["vc_prob_M9_ScaleConsistent_Check"], p_optB["te_prob_M9_ScaleConsistent_Check"]),
        "B1_ProtT5_MultiStation": (p_optB["oof_prob_B1_ProtT5_MultiStation"], p_optB["vc_prob_B1_ProtT5_MultiStation"], p_optB["te_prob_B1_ProtT5_MultiStation"]),
        "B2_ESMC600M_L36": (p_optB["oof_prob_B2_ESMC600M_LastLayer_L36"], p_optB["vc_prob_B2_ESMC600M_LastLayer_L36"], p_optB["te_prob_B2_ESMC600M_LastLayer_L36"]),
        "B4_TriPLM_Consensus": (p_optB["oof_prob_B4_TriPLM_Orthogonal_Consensus"], p_optB["vc_prob_B4_TriPLM_Orthogonal_Consensus"], p_optB["te_prob_B4_TriPLM_Orthogonal_Consensus"]),
        "M11_OptionB_GrandStack": (p_optB["oof_prob_M11_OptionB_GrandOrthogonalMultimodal"], p_optB["vc_prob_M11_OptionB_GrandOrthogonalMultimodal"], p_optB["te_prob_M11_OptionB_GrandOrthogonalMultimodal"]),
        "C1b_CycPept_Transfer_BioChem": (p_optC["oof_prob_C1b_CycPept_Transfer_BioChem"], p_optC["vc_prob_C1b_CycPept_Transfer_BioChem"], p_optC["te_prob_C1b_CycPept_Transfer_BioChem"]),
        "C2b_ESM2_SoftAPD3": (p_optC["oof_prob_C2b_ESM2_MultiStation_SoftAPD3"], p_optC["vc_prob_C2b_ESM2_MultiStation_SoftAPD3"], p_optC["te_prob_C2b_ESM2_MultiStation_SoftAPD3"]),
        "C3_DualTransfer_Only": (p_optC["oof_prob_C3_DualTransfer_Only"], p_optC["vc_prob_C3_DualTransfer_Only"], p_optC["te_prob_C3_DualTransfer_Only"]),
        "M12a_OptionC_AdditiveStack": (p_optC["oof_prob_M12a_OptionC_Additive_GrandStack"], p_optC["vc_prob_M12a_OptionC_Additive_GrandStack"], p_optC["te_prob_M12a_OptionC_Additive_GrandStack"]),
        "M12c_OptionC_TriPLM_Transfer": (p_optC["oof_prob_M12c_OptionC_TriPLM_DualTransfer"], p_optC["vc_prob_M12c_OptionC_TriPLM_DualTransfer"], p_optC["te_prob_M12c_OptionC_TriPLM_DualTransfer"]),
    }

    # Build M13_LowFP_PrecisionFirst_GrandStack: strictly nested 5-fold LOFO asymmetric 3x-FP / 4x-HardNeg stack
    sgkf = StratifiedGroupKFold(n_splits=5)
    folds = list(sgkf.split(idx_tr, y_tr, cid_tr))
    for tr, va in folds:
        assert len(set(cid_tr[tr]).intersection(set(cid_tr[va]))) == 0
        ASSERTIONS += 1

    m13_views = [
        ("C2b_ESM2_SoftAPD3", p_optC["oof_prob_C2b_ESM2_MultiStation_SoftAPD3"], p_optC["vc_prob_C2b_ESM2_MultiStation_SoftAPD3"], p_optC["te_prob_C2b_ESM2_MultiStation_SoftAPD3"]),
        ("B1_ProtT5_MultiStation", p_optB["oof_prob_B1_ProtT5_MultiStation"], p_optB["vc_prob_B1_ProtT5_MultiStation"], p_optB["te_prob_B1_ProtT5_MultiStation"]),
        ("B2_ESMC600M_L36", p_optB["oof_prob_B2_ESMC600M_LastLayer_L36"], p_optB["vc_prob_B2_ESMC600M_LastLayer_L36"], p_optB["te_prob_B2_ESMC600M_LastLayer_L36"]),
        ("C1b_CycPept_Transfer_BioChem", p_optC["oof_prob_C1b_CycPept_Transfer_BioChem"], p_optC["vc_prob_C1b_CycPept_Transfer_BioChem"], p_optC["te_prob_C1b_CycPept_Transfer_BioChem"]),
        ("M6_TopKSAE_Peak", p_stB["oof_prob_M6_TopKSAE_Peak"], p_stB["vc_prob_M6_TopKSAE_Peak"], p_stB["te_prob_M6_TopKSAE_Peak"]),
        ("M3_2DChemEnsemble", p_stB["oof_prob_M3_2DChemEnsemble"], p_stB["vc_prob_M3_2DChemEnsemble"], p_stB["te_prob_M3_2DChemEnsemble"]),
        ("M2_EdgeMPNN_Mean", p_stB["oof_prob_M2_EdgeMPNN_Mean"], p_stB["vc_prob_M2_EdgeMPNN_Mean"], p_stB["te_prob_M2_EdgeMPNN_Mean"]),
    ]
    m13_names = [x[0] for x in m13_views]
    raw_tr = np.vstack([prob_to_logit(x[1]) for x in m13_views]).T
    raw_vc = np.vstack([prob_to_logit(x[2]) for x in m13_views]).T
    raw_te = np.vstack([prob_to_logit(x[3]) for x in m13_views]).T

    oof_m13_lg, vc_m13_lg, te_m13_lg, w_m13 = fit_asymmetric_lowfp_lofo_stack(
        raw_tr, raw_vc, raw_te, y_tr, hard_neg_tr_mask, folds, m13_names, fp_mult=3.0, hneg_mult=4.0, l2_reg=0.10
    )
    platt_m13 = LogisticRegression(C=1.0).fit(oof_m13_lg.reshape(-1, 1), y_tr)
    models["M13_LowFP_PrecisionFirst_Stack"] = (
        platt_m13.predict_proba(oof_m13_lg.reshape(-1, 1))[:, 1],
        platt_m13.predict_proba(vc_m13_lg.reshape(-1, 1))[:, 1],
        platt_m13.predict_proba(te_m13_lg.reshape(-1, 1))[:, 1],
    )

    # Pre-compute M9 reference F0.5 predictions for paired bootstrap
    p_oof_m9, p_vc_m9, p_te_m9 = models["M9_ScaleConsistent"]
    th_f05_m9 = max(np.linspace(0.30, 0.90, 121), key=lambda th: fbeta_score(y_tr, (p_oof_m9 >= th).astype(int), beta=0.5, zero_division=0))
    pred_f05_m9 = (p_te_m9 >= th_f05_m9).astype(int)

    def _conf_counts(y_true, y_pred):
        tp = int(np.sum((y_true == 1) & (y_pred == 1)))
        fp = int(np.sum((y_true == 0) & (y_pred == 1)))
        tn = int(np.sum((y_true == 0) & (y_pred == 0)))
        fn = int(np.sum((y_true == 1) & (y_pred == 0)))
        prec = float(tp / max(tp + fp, 1)) if (tp + fp) > 0 else 0.0
        rec = float(tp / max(tp + fn, 1))
        spec = float(tn / max(tn + fp, 1))
        fdr = float(fp / max(tp + fp, 1)) if (tp + fp) > 0 else 0.0
        f05 = float(fbeta_score(y_true, y_pred, beta=0.5, zero_division=0))
        f1 = float(f1_score(y_true, y_pred, zero_division=0))
        mcc = float(matthews_corrcoef(y_true, y_pred)) if (tp + fp) > 0 and (tn + fn) > 0 else 0.0
        hneg_spec = float(np.mean(y_pred[hard_neg_te_mask] == 0))
        hneg_fp = int(np.sum(y_pred[hard_neg_te_mask] == 1))
        neut_tp = int(np.sum(y_pred[neut_pos_te_mask] == 1))
        return {
            "tp": tp, "fp": fp, "tn": tn, "fn": fn, "n_called_pos": tp + fp,
            "precision_ppv": round(prec, 4), "fdr": round(fdr, 4),
            "recall": round(rec, 4), "specificity": round(spec, 4),
            "f05": round(f05, 4), "f1": round(f1, 4), "mcc": round(mcc, 4),
            "hard_neg_spec": round(hneg_spec, 4), "hard_neg_fp_of_18": hneg_fp,
            "neutral_pos_tp_of_30": neut_tp,
        }

    results = {}
    print(
        f"{'Model':31s} | {'AUPRC':>6s} | {'F0.5_th':>7s} {'Prec':>6s} {'FP':>3s} {'TP':>3s} {'Spec':>6s} {'HNegFP':>6s} "
        f"| {'P@10':>5s} {'P@20':>5s} {'P@30':>5s} | {'Conf95+':>7s} {'(TP/FP)':>7s}",
        flush=True,
    )
    print("-" * 126, flush=True)

    for name, (p_oof, p_vc, p_te) in models.items():
        # 1. F_0.5 threshold tuned strictly on Train_CV OOF (Precision weighted 4x Recall)
        th_f05 = float(max(
            np.linspace(0.30, 0.90, 121),
            key=lambda th: fbeta_score(y_tr, (p_oof >= th).astype(int), beta=0.5, zero_division=0),
        ))
        m_f05 = _conf_counts(y_te, (p_te >= th_f05).astype(int))

        # 2. Target >=85% Precision threshold tuned strictly on Train_CV OOF (min 15% recall on OOF)
        th_p85 = 0.90
        for th in np.linspace(0.35, 0.95, 121):
            pr_o = (p_oof >= th).astype(int)
            if np.sum(pr_o) >= 10 and recall_score(y_tr, pr_o) >= 0.15 and precision_score(y_tr, pr_o, zero_division=0) >= 0.85:
                th_p85 = float(th)
                break
        m_p85 = _conf_counts(y_te, (p_te >= th_p85).astype(int))

        # 3. Target >=90% Precision threshold tuned strictly on Train_CV OOF (min 10% recall on OOF)
        th_p90 = 0.95
        for th in np.linspace(0.40, 0.98, 117):
            pr_o = (p_oof >= th).astype(int)
            if np.sum(pr_o) >= 8 and recall_score(y_tr, pr_o) >= 0.10 and precision_score(y_tr, pr_o, zero_division=0) >= 0.90:
                th_p90 = float(th)
                break
        m_p90 = _conf_counts(y_te, (p_te >= th_p90).astype(int))

        # 4. Wet-Lab Synthesis Top-K Shortlist (ranking strictly by p_te descending, deterministic tie-break)
        order = np.argsort(-p_te, kind="mergesort")
        base_rate = float(np.mean(y_te))
        topk = {}
        for K in (10, 20, 30):
            top_idx = order[:K]
            tp_k = int(np.sum(y_te[top_idx] == 1))
            fp_k = int(K - tp_k)
            hneg_fp_k = int(np.sum(hard_neg_te_mask[top_idx]))
            topk[f"top_{K}"] = {
                "tp": tp_k, "fp": fp_k,
                "precision": round(tp_k / float(K), 4),
                "enrichment_factor": round((tp_k / float(K)) / base_rate, 3),
                "hard_neg_fp": hneg_fp_k,
            }

        # 5. Asymmetric 95%-Specificity Split-Conformal Positive-Singleton Gate on untouched Val_Cal (alpha_neg=0.05)
        s0_vc = p_vc[y_vc == 0]
        n0 = len(s0_vc)
        k0_95 = math.ceil((n0 + 1) * 0.95)
        q0_95 = float("inf") if k0_95 > n0 else float(np.quantile(s0_vc, k0_95 / n0, method="higher"))
        # Also 90%-Specificity (alpha_neg=0.10) positive-only gate (reject y=0 whenever p_te > q0_90)
        k0_90 = math.ceil((n0 + 1) * 0.90)
        q0_90 = float("inf") if k0_90 > n0 else float(np.quantile(s0_vc, k0_90 / n0, method="higher"))

        pred_c95 = (p_te > q0_95).astype(int)
        pred_c90 = (p_te > q0_90).astype(int)
        m_c95 = _conf_counts(y_te, pred_c95)
        m_c90 = _conf_counts(y_te, pred_c90)

        vs_m9_f05 = paired_precision_f05_bootstrap(y_te, (p_te >= th_f05).astype(int), pred_f05_m9, p_te, p_te_m9, cid_te)
        r_len = float(np.corrcoef(prob_to_logit(p_te), len_te)[0, 1])

        results[name] = {
            "test_auroc": round(float(roc_auc_score(y_te, p_te)), 4),
            "test_auprc": round(float(average_precision_score(y_te, p_te)), 4),
            "test_lt40_auroc": round(float(roc_auc_score(y_te[lt40_mask], p_te[lt40_mask])), 4),
            "test_brier": round(float(brier_score_loss(y_te, p_te)), 4),
            "test_ece": round(compute_ece(y_te, p_te), 4),
            "logit_length_r2": round(r_len * r_len, 4),
            "regime_F05_opt_train_cv": {"th_f05": round(th_f05, 4), **m_f05, "vs_M9_paired": vs_m9_f05},
            "regime_Prec85_opt_train_cv": {"th_p85": round(th_p85, 4), **m_p85},
            "regime_Prec90_opt_train_cv": {"th_p90": round(th_p90, 4), **m_p90},
            "wetlab_topK_shortlist": topk,
            "conformal_90spec_positive_gate": {"q0_90_val_cal": round(q0_90, 6), **m_c90},
            "conformal_95spec_positive_gate": {"q0_95_val_cal": round(q0_95, 6), **m_c95},
        }
        print(
            f"{name:31s} | {results[name]['test_auprc']:.4f} | {th_f05:7.3f} {m_f05['precision_ppv']*100:5.1f}% "
            f"{m_f05['fp']:3d} {m_f05['tp']:3d} {m_f05['specificity']*100:5.1f}% {m_f05['hard_neg_fp_of_18']:4d}/18 "
            f"| {topk['top_10']['precision']*100:4.0f}% {topk['top_20']['precision']*100:4.0f}% {topk['top_30']['precision']*100:4.0f}% "
            f"| {m_c95['precision_ppv']*100:6.1f}% ({m_c95['tp']:2d}/{m_c95['fp']:2d})",
            flush=True,
        )

    verify_locked_baselines_intact()
    payload = {
        "study_status": "precision_first_low_fp_wetlab_screening_optimization",
        "runtime_assertions_verified": ASSERTIONS,
        "elapsed_sec": round(time.time() - t0, 1),
        "M13_asymmetric_lofo_weights_3xFP_4xHNeg": w_m13,
        "test_holdout_denominators": {
            "n_total": 130, "n_pos": 52, "n_neg": 78, "base_rate": 0.4,
            "ultra_strict_lt40_n": 79, "ultra_strict_lt40_pos": 30,
            "hard_neg_n": 18, "neutral_acidic_pos_n": 30,
        },
        "models": results,
    }
    out_p = RES_DIR / "stageB_precision_first_lowfp_results.json"
    out_p.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"=== PRECISION-FIRST OPTIMIZATION COMPLETE in {payload['elapsed_sec']}s | Assertions={ASSERTIONS} | Saved {out_p} ===", flush=True)


if __name__ == "__main__":
    main()
