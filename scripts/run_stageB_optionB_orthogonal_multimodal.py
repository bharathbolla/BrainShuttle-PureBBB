#!/usr/bin/env python3
"""
Option B: Orthogonal Multi-Backbone Protein Language Models (ProtT5-XL + ESM-C 600M)
+ True 3D Conformational SASA & Wimley-White Membrane Energetics (Bio3D_WW35)
vs. Locked M8, M9, and M10 Baselines.

Strict Zero-Leakage, Isolation & Scientific Rigor Contract (AGENTS.md Rules 1-5):
  - 100% isolated inside BrainShuttle_Research/11_Expanded_PureBBB_5to30_Protocol/
  - Verifies cryptographic SHA-256 immutability of locked Gate A splits, Gate C
    test_evaluation_results.json, M9, and M10 before AND after execution.
  - All scaling, inner-CV layer selection, C tuning, CatBoost 3-seed training,
    LOFO convex meta-weights, Platt probability calibration, and F1 decision thresholds
    are fitted strictly inside Train_CV (n=557, 263 clusters).
  - Untouched Val_Cal (n=57) is used strictly once for exact finite-sample
    split-conformal quantiles (np.quantile(..., method='higher'), alpha=0.10).
  - Paired within-class stratified bootstrap (>=2,000 replicates) and cluster-block
    bootstrap compute Delta-AUROC, Delta-F1 95% CIs, and two-sided paired p-values
    directly against locked M8 and M9.
"""
import hashlib
import json
import math
import os
import random
import time
from pathlib import Path

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from rapidfuzz import process as rf_process
from rapidfuzz.distance import Levenshtein
from scipy.optimize import minimize
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    f1_score,
    matthews_corrcoef,
    precision_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import StandardScaler

BASE_DIR = Path(__file__).resolve().parents[1]
CACHE_DIR = BASE_DIR / "data" / "feature_cache"
RES_DIR = BASE_DIR / "results"
LOG_DIR = BASE_DIR / "logs"
LOG_DIR.mkdir(parents=True, exist_ok=True)

SEEDS_3 = (42, 123, 777)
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


def compute_ece(y_true, y_prob, n_bins=10):
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(y_true)
    for b0, b1 in zip(bins[:-1], bins[1:]):
        mask = (y_prob >= b0) & (y_prob <= b1 if b1 == 1.0 else y_prob < b1)
        if np.any(mask):
            ece += (np.sum(mask) / n) * abs(float(np.mean(y_true[mask])) - float(np.mean(y_prob[mask])))
    return float(ece)


def prob_to_logit(p):
    pc = np.clip(p, 1e-6, 1.0 - 1e-6)
    return np.log(pc / (1.0 - pc))


def stratified_bootstrap_ci(y_true, y_score, n_boot=2000, seed=42):
    rng = np.random.default_rng(seed)
    pos_i = np.where(y_true == 1)[0]
    neg_i = np.where(y_true == 0)[0]
    aucs = np.empty(n_boot, dtype=np.float64)
    for b in range(n_boot):
        idx = np.concatenate([rng.choice(pos_i, len(pos_i), True), rng.choice(neg_i, len(neg_i), True)])
        aucs[b] = roc_auc_score(y_true[idx], y_score[idx])
    return float(np.percentile(aucs, 2.5)), float(np.percentile(aucs, 97.5))


def cluster_block_bootstrap_ci(y_true, y_score, cids, n_boot=2000, seed=1042):
    rng = np.random.default_rng(seed)
    uniq_c = np.unique(cids)
    c_to_idx = {c: np.where(cids == c)[0] for c in uniq_c}
    aucs = []
    for _ in range(n_boot):
        chosen = rng.choice(uniq_c, len(uniq_c), replace=True)
        idx = np.concatenate([c_to_idx[c] for c in chosen])
        yt_b = y_true[idx]
        if len(np.unique(yt_b)) < 2:
            continue
        aucs.append(roc_auc_score(yt_b, y_score[idx]))
    return float(np.percentile(aucs, 2.5)), float(np.percentile(aucs, 97.5))


def paired_stratified_bootstrap_delta(y_true, score_a, score_b, pred_a, pred_b, cids, n_boot=2000, seed=77):
    # 1. Within-class stratified peptide-level bootstrap
    rng = np.random.default_rng(seed)
    pos_i = np.where(y_true == 1)[0]
    neg_i = np.where(y_true == 0)[0]
    d_auc = np.empty(n_boot, dtype=np.float64)
    d_f1 = np.empty(n_boot, dtype=np.float64)
    for b in range(n_boot):
        idx = np.concatenate([rng.choice(pos_i, len(pos_i), True), rng.choice(neg_i, len(neg_i), True)])
        d_auc[b] = roc_auc_score(y_true[idx], score_a[idx]) - roc_auc_score(y_true[idx], score_b[idx])
        d_f1[b] = f1_score(y_true[idx], pred_a[idx], zero_division=0) - f1_score(y_true[idx], pred_b[idx], zero_division=0)
    obs_auc = float(roc_auc_score(y_true, score_a) - roc_auc_score(y_true, score_b))
    obs_f1 = float(f1_score(y_true, pred_a, zero_division=0) - f1_score(y_true, pred_b, zero_division=0))
    p_auc = float(2.0 * min(np.mean(d_auc <= 0.0), np.mean(d_auc >= 0.0)))
    p_f1 = float(2.0 * min(np.mean(d_f1 <= 0.0), np.mean(d_f1 >= 0.0)))

    # 2. Cluster-block paired bootstrap (accounting for 130 peptides across 97 clusters)
    rng_c = np.random.default_rng(seed + 1000)
    uniq_c = np.unique(cids)
    c_to_idx = {c: np.where(cids == c)[0] for c in uniq_c}
    dc_auc, dc_f1 = [], []
    for _ in range(n_boot):
        chosen = rng_c.choice(uniq_c, len(uniq_c), replace=True)
        idx = np.concatenate([c_to_idx[c] for c in chosen])
        yt_b = y_true[idx]
        if len(np.unique(yt_b)) < 2:
            continue
        dc_auc.append(roc_auc_score(yt_b, score_a[idx]) - roc_auc_score(yt_b, score_b[idx]))
        dc_f1.append(f1_score(yt_b, pred_a[idx], zero_division=0) - f1_score(yt_b, pred_b[idx], zero_division=0))
    dc_auc = np.array(dc_auc, dtype=np.float64)
    dc_f1 = np.array(dc_f1, dtype=np.float64)
    pc_auc = float(2.0 * min(np.mean(dc_auc <= 0.0), np.mean(dc_auc >= 0.0)))
    pc_f1 = float(2.0 * min(np.mean(dc_f1 <= 0.0), np.mean(dc_f1 >= 0.0)))

    return {
        "delta_auroc": round(obs_auc, 4),
        "delta_auroc_ci95_strat": [round(float(np.percentile(d_auc, 2.5)), 4), round(float(np.percentile(d_auc, 97.5)), 4)],
        "delta_auroc_p_strat": round(min(1.0, p_auc), 4),
        "delta_auroc_ci95_cluster": [round(float(np.percentile(dc_auc, 2.5)), 4), round(float(np.percentile(dc_auc, 97.5)), 4)],
        "delta_auroc_p_cluster": round(min(1.0, pc_auc), 4),
        "delta_f1": round(obs_f1, 4),
        "delta_f1_ci95_strat": [round(float(np.percentile(d_f1, 2.5)), 4), round(float(np.percentile(d_f1, 97.5)), 4)],
        "delta_f1_p_strat": round(min(1.0, p_f1), 4),
        "delta_f1_ci95_cluster": [round(float(np.percentile(dc_f1, 2.5)), 4), round(float(np.percentile(dc_f1, 97.5)), 4)],
        "delta_f1_p_cluster": round(min(1.0, pc_f1), 4),
    }


def fit_fixed_layers_consensus(emb_all, layer_indices, idx_tr, idx_vc, idx_te, y_tr, cid_tr, folds, c_grid=(0.002, 0.005, 0.01, 0.02, 0.05)):
    oof = np.zeros(len(idx_tr), dtype=np.float32)
    vc_f = np.zeros((len(folds), len(idx_vc)), dtype=np.float32)
    te_f = np.zeros((len(folds), len(idx_te)), dtype=np.float32)
    for k, (tr, va) in enumerate(folds):
        in_folds = list(StratifiedGroupKFold(n_splits=4).split(tr, y_tr[tr], cid_tr[tr]))
        va_s = np.zeros(len(va), dtype=np.float64)
        vc_s = np.zeros(len(idx_vc), dtype=np.float64)
        te_s = np.zeros(len(idx_te), dtype=np.float64)
        for l in layer_indices:
            best_c, best_a = 0.01, -1.0
            for c_val in c_grid:
                in_o = np.zeros(len(tr), dtype=np.float64)
                for itr, iva in in_folds:
                    sc = StandardScaler()
                    Xit = sc.fit_transform(emb_all[idx_tr[tr[itr]], l, :])
                    Xiv = sc.transform(emb_all[idx_tr[tr[iva]], l, :])
                    clf = LogisticRegression(C=c_val, class_weight="balanced", max_iter=1000).fit(Xit, y_tr[tr[itr]])
                    in_o[iva] = clf.decision_function(Xiv)
                a = roc_auc_score(y_tr[tr], in_o)
                if a > best_a:
                    best_a, best_c = a, c_val
            sc = StandardScaler()
            Xtr = sc.fit_transform(emb_all[idx_tr[tr], l, :])
            Xva = sc.transform(emb_all[idx_tr[va], l, :])
            Xvc = sc.transform(emb_all[idx_vc, l, :])
            Xte = sc.transform(emb_all[idx_te, l, :])
            clf = LogisticRegression(C=best_c, class_weight="balanced", max_iter=1000).fit(Xtr, y_tr[tr])
            dtr = clf.decision_function(Xtr)
            m, s = float(np.mean(dtr)), float(np.std(dtr) + 1e-8)
            va_s += (clf.decision_function(Xva) - m) / s
            vc_s += (clf.decision_function(Xvc) - m) / s
            te_s += (clf.decision_function(Xte) - m) / s
        oof[va] = (va_s / len(layer_indices)).astype(np.float32)
        vc_f[k] = (vc_s / len(layer_indices)).astype(np.float32)
        te_f[k] = (te_s / len(layer_indices)).astype(np.float32)
    return oof, np.mean(vc_f, axis=0), np.mean(te_f, axis=0)


def fit_nested_multistation_plm(emb_all, early_range, late_range, k_early, k_late, idx_tr, idx_vc, idx_te, y_tr, cid_tr, folds, name):
    """
    Strictly nested zero-leakage multi-station pLM consensus:
    Inside each outer fold k, ranks every layer in early_range and late_range using
    inner 4-fold cluster-disjoint CV on Train_k ONLY, selects top k_early + k_late layers,
    tunes C per chosen layer on inner CV, fits on Train_k, standardizes logits by Train_k
    mean/std, and averages all selected layers equally (k_early/(k_early+k_late) early +
    k_late/(k_early+k_late) late).
    """
    global ASSERTIONS
    n_layers = emb_all.shape[1]
    oof = np.zeros(len(idx_tr), dtype=np.float32)
    vc_f = np.zeros((len(folds), len(idx_vc)), dtype=np.float32)
    te_f = np.zeros((len(folds), len(idx_te)), dtype=np.float32)
    selected_per_fold = []
    layer_inner_aucs = np.zeros((len(folds), n_layers), dtype=np.float64)

    for k, (tr, va) in enumerate(folds):
        # Verify zero cluster overlap between tr and va
        assert len(set(cid_tr[tr]).intersection(set(cid_tr[va]))) == 0, "Outer fold cluster leakage!"
        ASSERTIONS += 1
        in_folds = list(StratifiedGroupKFold(n_splits=4).split(tr, y_tr[tr], cid_tr[tr]))

        # Screen all candidate layers on inner CV at canonical C=0.01
        for l in range(n_layers):
            in_o = np.zeros(len(tr), dtype=np.float64)
            for itr, iva in in_folds:
                sc = StandardScaler()
                Xit = sc.fit_transform(emb_all[idx_tr[tr[itr]], l, :])
                Xiv = sc.transform(emb_all[idx_tr[tr[iva]], l, :])
                clf = LogisticRegression(C=0.01, class_weight="balanced", max_iter=1000).fit(Xit, y_tr[tr[itr]])
                in_o[iva] = clf.decision_function(Xiv)
            layer_inner_aucs[k, l] = roc_auc_score(y_tr[tr], in_o)

        e_sorted = sorted(early_range, key=lambda l: layer_inner_aucs[k, l], reverse=True)[:k_early]
        l_sorted = sorted(late_range, key=lambda l: layer_inner_aucs[k, l], reverse=True)[:k_late]
        chosen = sorted(list(set(e_sorted + l_sorted)))
        selected_per_fold.append({"fold": k, "early_1based": [x + 1 for x in sorted(e_sorted)], "late_1based": [x + 1 for x in sorted(l_sorted)]})

        va_s = np.zeros(len(va), dtype=np.float64)
        vc_s = np.zeros(len(idx_vc), dtype=np.float64)
        te_s = np.zeros(len(idx_te), dtype=np.float64)

        for l in chosen:
            best_c, best_a = 0.01, -1.0
            for c_val in (0.002, 0.005, 0.01, 0.02, 0.05):
                in_o = np.zeros(len(tr), dtype=np.float64)
                for itr, iva in in_folds:
                    sc = StandardScaler()
                    Xit = sc.fit_transform(emb_all[idx_tr[tr[itr]], l, :])
                    Xiv = sc.transform(emb_all[idx_tr[tr[iva]], l, :])
                    clf = LogisticRegression(C=c_val, class_weight="balanced", max_iter=1000).fit(Xit, y_tr[tr[itr]])
                    in_o[iva] = clf.decision_function(Xiv)
                a = roc_auc_score(y_tr[tr], in_o)
                if a > best_a:
                    best_a, best_c = a, c_val
            sc = StandardScaler()
            Xtr = sc.fit_transform(emb_all[idx_tr[tr], l, :])
            Xva = sc.transform(emb_all[idx_tr[va], l, :])
            Xvc = sc.transform(emb_all[idx_vc, l, :])
            Xte = sc.transform(emb_all[idx_te, l, :])
            clf = LogisticRegression(C=best_c, class_weight="balanced", max_iter=1000).fit(Xtr, y_tr[tr])
            dtr = clf.decision_function(Xtr)
            m, s = float(np.mean(dtr)), float(np.std(dtr) + 1e-8)
            va_s += (clf.decision_function(Xva) - m) / s
            vc_s += (clf.decision_function(Xvc) - m) / s
            te_s += (clf.decision_function(Xte) - m) / s

        oof[va] = (va_s / len(chosen)).astype(np.float32)
        vc_f[k] = (vc_s / len(chosen)).astype(np.float32)
        te_f[k] = (te_s / len(chosen)).astype(np.float32)

    mean_profile = [round(float(x), 4) for x in layer_inner_aucs.mean(axis=0)]
    best_l = int(np.argmax(layer_inner_aucs.mean(axis=0))) + 1
    print(f"  [{name}] Nested inner-CV peak layer=L{best_l} (mean inner AUC={max(mean_profile):.4f}) | OOF AUC={roc_auc_score(y_tr, oof):.4f}", flush=True)
    return oof, np.mean(vc_f, axis=0), np.mean(te_f, axis=0), {
        "mean_inner_cv_auroc_by_layer_1based": mean_profile,
        "peak_inner_cv_layer_1based": best_l,
        "selected_layers_per_fold": selected_per_fold,
    }


def fit_tabular_lr_catboost_ensemble(X_all, idx_tr, idx_vc, idx_te, y_tr, cid_tr, folds, name, lengths_all=None, residualize_len_thresh=None):
    """Zero-leakage 5-fold (L2-LR + 3-seed CatBoost) fold-standardized ensemble with optional train-fold-only length residualization."""
    global ASSERTIONS
    oof_lr = np.zeros(len(idx_tr), dtype=np.float32)
    vc_lr_f = np.zeros((len(folds), len(idx_vc)), dtype=np.float32)
    te_lr_f = np.zeros((len(folds), len(idx_te)), dtype=np.float32)

    oof_cb = np.zeros((len(SEEDS_3), len(idx_tr)), dtype=np.float32)
    vc_cb_f = np.zeros((len(SEEDS_3), len(folds), len(idx_vc)), dtype=np.float32)
    te_cb_f = np.zeros((len(SEEDS_3), len(folds), len(idx_te)), dtype=np.float32)

    def _apply_len_resid(X_tr_raw, X_other_list, len_tr_raw, len_other_list):
        if residualize_len_thresh is None or lengths_all is None:
            return X_tr_raw, X_other_list
        X_tr_out = X_tr_raw.copy()
        X_oth_out = [x.copy() for x in X_other_list]
        l_mean = float(np.mean(len_tr_raw))
        l_var = float(np.var(len_tr_raw) + 1e-8)
        for j in range(X_tr_raw.shape[1]):
            col = X_tr_raw[:, j]
            if np.std(col) < 1e-8:
                continue
            r = abs(float(np.corrcoef(col, len_tr_raw)[0, 1]))
            if r > residualize_len_thresh:
                slope = float(np.mean((len_tr_raw - l_mean) * (col - np.mean(col))) / l_var)
                intercept = float(np.mean(col) - slope * l_mean)
                X_tr_out[:, j] = col - (slope * len_tr_raw + intercept)
                for oi, xo in enumerate(X_oth_out):
                    xo[:, j] = xo[:, j] - (slope * len_other_list[oi] + intercept)
        return X_tr_out, X_oth_out

    for k, (tr, va) in enumerate(folds):
        assert len(set(cid_tr[tr]).intersection(set(cid_tr[va]))) == 0
        ASSERTIONS += 1
        in_folds = list(StratifiedGroupKFold(n_splits=4).split(tr, y_tr[tr], cid_tr[tr]))

        Xtr_f, (Xva_f, Xvc_f, Xte_f) = _apply_len_resid(
            X_all[idx_tr[tr]],
            [X_all[idx_tr[va]], X_all[idx_vc], X_all[idx_te]],
            lengths_all[idx_tr[tr]] if lengths_all is not None else None,
            [lengths_all[idx_tr[va]], lengths_all[idx_vc], lengths_all[idx_te]] if lengths_all is not None else None,
        )

        # Tune L2-LR C on inner CV
        best_c, best_a = 0.05, -1.0
        for c_val in (0.005, 0.02, 0.05, 0.1, 0.5, 1.0):
            in_o = np.zeros(len(tr), dtype=np.float64)
            for itr, iva in in_folds:
                Xit_raw, (Xiv_raw,) = _apply_len_resid(
                    X_all[idx_tr[tr[itr]]],
                    [X_all[idx_tr[tr[iva]]]],
                    lengths_all[idx_tr[tr[itr]]] if lengths_all is not None else None,
                    [lengths_all[idx_tr[tr[iva]]]] if lengths_all is not None else None,
                )
                sc = StandardScaler()
                Xit = sc.fit_transform(Xit_raw)
                Xiv = sc.transform(Xiv_raw)
                clf = LogisticRegression(C=c_val, class_weight="balanced", max_iter=1000).fit(Xit, y_tr[tr[itr]])
                in_o[iva] = clf.decision_function(Xiv)
            a = roc_auc_score(y_tr[tr], in_o)
            if a > best_a:
                best_a, best_c = a, c_val

        sc = StandardScaler()
        Xtr = sc.fit_transform(Xtr_f)
        Xva = sc.transform(Xva_f)
        Xvc = sc.transform(Xvc_f)
        Xte = sc.transform(Xte_f)

        clf = LogisticRegression(C=best_c, class_weight="balanced", max_iter=1000).fit(Xtr, y_tr[tr])
        dtr = clf.decision_function(Xtr)
        m, s = float(np.mean(dtr)), float(np.std(dtr) + 1e-8)
        oof_lr[va] = (clf.decision_function(Xva) - m) / s
        vc_lr_f[k] = (clf.decision_function(Xvc) - m) / s
        te_lr_f[k] = (clf.decision_function(Xte) - m) / s

        # 3-seed CatBoost (shallow regularized trees to prevent overfitting on 263 clusters)
        pos_w = float(np.sum(y_tr[tr] == 0) / max(np.sum(y_tr[tr] == 1), 1))
        for si, sd in enumerate(SEEDS_3):
            cb = CatBoostClassifier(
                iterations=350,
                depth=4,
                learning_rate=0.03,
                l2_leaf_reg=8.0,
                scale_pos_weight=pos_w,
                random_seed=sd + k * 17,
                verbose=0,
                allow_writing_files=False,
            )
            cb.fit(Xtr_f, y_tr[tr])
            ASSERTIONS += 1
            ctr = prob_to_logit(cb.predict_proba(Xtr_f)[:, 1])
            mc, sc_ = float(np.mean(ctr)), float(np.std(ctr) + 1e-8)
            oof_cb[si, va] = (prob_to_logit(cb.predict_proba(Xva_f)[:, 1]) - mc) / sc_
            vc_cb_f[si, k] = (prob_to_logit(cb.predict_proba(Xvc_f)[:, 1]) - mc) / sc_
            te_cb_f[si, k] = (prob_to_logit(cb.predict_proba(Xte_f)[:, 1]) - mc) / sc_

    oof = 0.5 * oof_lr + 0.5 * oof_cb.mean(axis=0)
    vc = 0.5 * vc_lr_f.mean(axis=0) + 0.5 * vc_cb_f.mean(axis=(0, 1))
    te = 0.5 * te_lr_f.mean(axis=0) + 0.5 * te_cb_f.mean(axis=(0, 1))
    print(f"  [{name}] LR OOF={roc_auc_score(y_tr, oof_lr):.4f} | CB(3-seed) OOF={roc_auc_score(y_tr, oof_cb.mean(axis=0)):.4f} | Blend OOF={roc_auc_score(y_tr, oof):.4f}", flush=True)
    return oof, vc, te


def fit_nested_lofo_convex_stack(raw_tr, raw_vc, raw_te, y_tr, folds, view_names, l2_reg=0.12, w_min=0.0, w_max=0.40):
    oof = np.zeros(len(y_tr), dtype=np.float32)
    vc_f = np.zeros((len(folds), raw_vc.shape[0]), dtype=np.float32)
    te_f = np.zeros((len(folds), raw_te.shape[0]), dtype=np.float32)
    w_list = []
    n_views = raw_tr.shape[1]

    for k, (tr, va) in enumerate(folds):
        m_tr = np.mean(raw_tr[tr], axis=0)
        s_tr = np.std(raw_tr[tr], axis=0) + 1e-8
        V_tr = (raw_tr[tr] - m_tr) / s_tr
        V_va = (raw_tr[va] - m_tr) / s_tr
        V_vc = (raw_vc - m_tr) / s_tr
        V_te = (raw_te - m_tr) / s_tr

        def obj(w):
            w = np.maximum(w, 0.0)
            w = w / (np.sum(w) + 1e-12)
            s = V_tr @ w
            p = 1.0 / (1.0 + np.exp(-np.clip(s, -30.0, 30.0)))
            p = np.clip(p, 1e-6, 1.0 - 1e-6)
            pos_w = np.sum(y_tr[tr] == 0) / np.sum(y_tr[tr] == 1)
            bce = -np.mean(pos_w * y_tr[tr] * np.log(p) + (1 - y_tr[tr]) * np.log(1 - p))
            return bce + l2_reg * np.sum((w - 1.0 / n_views) ** 2)

        res = minimize(obj, np.ones(n_views) / n_views, bounds=[(w_min, w_max)] * n_views)
        wk = np.maximum(res.x, 0.0)
        wk = wk / (np.sum(wk) + 1e-12)
        w_list.append(wk)
        oof[va] = (V_va @ wk).astype(np.float32)
        vc_f[k] = (V_vc @ wk).astype(np.float32)
        te_f[k] = (V_te @ wk).astype(np.float32)

    mean_w = {vn: round(float(wv), 4) for vn, wv in zip(view_names, np.mean(w_list, axis=0))}
    return oof, vc_f.mean(axis=0), te_f.mean(axis=0), mean_w


def main():
    global ASSERTIONS
    t0 = time.time()
    print("=== OPTION B: ORTHOGONAL pLMs (ProtT5-XL + ESM-C 600M) + 3D SASA / WIMLEY-WHITE BIOPHYSICS ===", flush=True)
    verify_locked_baselines_intact()
    print(f"  [Lock Check] Verified {ASSERTIONS} cryptographic SHA-256 baseline locks intact (Gate A/C/M9/M10).", flush=True)

    # Load frozen Gate A splits + ESM-2 features + Stage B predictions
    data = np.load(CACHE_DIR / "stageB_features_all33.npz", allow_pickle=True)
    preds_npz = np.load(RES_DIR / "stageB_frozen_deployment_preds.npz", allow_pickle=True)
    prott5_npz = np.load(CACHE_DIR / "stageB_optionB_prott5_all24.npz")
    esmc_npz = np.load(CACHE_DIR / "stageB_optionB_esmc600m_all36.npz")
    bio3d_npz = np.load(CACHE_DIR / "stageB_optionB_bio3d_ww35.npz", allow_pickle=True)

    partitions = data["partition"]
    idx_tr = np.where(partitions == "train_cv")[0]
    idx_vc = np.where(partitions == "val_cal")[0]
    idx_te = np.where(partitions == "test_holdout")[0]
    assert (len(idx_tr), len(idx_vc), len(idx_te)) == (557, 57, 130)

    y_tr, cid_tr = data["label"][idx_tr].astype(int), data["cluster_id"][idx_tr]
    y_vc, cid_vc = data["label"][idx_vc].astype(int), data["cluster_id"][idx_vc]
    y_te, cid_te = data["label"][idx_te].astype(int), data["cluster_id"][idx_te]
    len_te = data["length"][idx_te].astype(np.float64)

    # Subgroup masks on Test_Holdout (exact Gate C definitions with row-order & count assertions)
    split_dir = BASE_DIR / "data" / "curated_splits"
    train_csv = pd.read_csv(split_dir / "train_cv.csv")
    val_csv = pd.read_csv(split_dir / "val_cal.csv")
    test_csv = pd.read_csv(split_dir / "test_holdout.csv")
    assert len(test_csv) == 130
    assert np.array_equal(test_csv["canonical_seq"].values, data["canonical_seq"][idx_te]), "Test row-order mismatch!"
    ASSERTIONS += 1

    dev_seqs = train_csv["canonical_seq"].tolist() + val_csv["canonical_seq"].tolist()
    te_seqs = test_csv["canonical_seq"].tolist()
    d_mat = rf_process.cdist(te_seqs, dev_seqs, scorer=Levenshtein.distance, workers=-1, dtype=np.uint16)
    l_te_arr = np.array([len(s) for s in te_seqs], dtype=np.float64)[:, None]
    l_dev_arr = np.array([len(s) for s in dev_seqs], dtype=np.float64)[None, :]
    max_dev_id = (1.0 - d_mat.astype(np.float64) / np.maximum(l_te_arr, l_dev_arr)).max(axis=1)
    lt40_mask = max_dev_id < 0.40
    assert int(np.sum(lt40_mask)) == 79, f"Expected 79 ultra-strict <40% ID peptides, got {int(np.sum(lt40_mask))}"
    assert int(np.sum(y_te[lt40_mask] == 1)) == 30, f"Expected 30 pos in <40% ID slice, got {int(np.sum(y_te[lt40_mask] == 1))}"
    ASSERTIONS += 2

    motif_names = [str(x) for x in data["motif_names"].tolist()]
    motifs_df = pd.DataFrame(data["motifs_matrix"], columns=motif_names)
    cys2_mask = motifs_df["Cys_ge2_Flag"].values[idx_te] >= 0.5
    neutral_acidic_pos_mask = (y_te == 1) & (motifs_df["Net_Charge_pH74"].values[idx_te] <= 1.0)
    hard_neg_mask = (y_te == 0) & ((motifs_df["Net_Charge_pH74"].values[idx_te] >= 3.0) | cys2_mask)
    lengths_all = data["length"].astype(np.float64)

    esm_mean = data["esm_mean_all33"].astype(np.float32)
    bio44 = data["bio44_intensive"].astype(np.float32)
    chem18 = data["chem18"].astype(np.float32)
    prott5_all = prott5_npz["mean_all24"].astype(np.float32)
    esmc_all = esmc_npz["mean_all36"].astype(np.float32)
    bio3d_ww35 = bio3d_npz["X_bio3d_ww35"].astype(np.float32)

    sgkf = StratifiedGroupKFold(n_splits=5)
    folds = list(sgkf.split(idx_tr, y_tr, cid_tr))

    # -------------------------------------------------------------------------
    # Scale-consistent frozen Stage B views: use prob_to_logit(oof_prob / vc_prob / te_prob)
    # identically across all 3 splits so f_val_cal(x) == f_test(x) (strict conformal exchangeability!).
    # -------------------------------------------------------------------------
    print("  [Ref] Recomputing locked M9 views & scale-consistent frozen Stage B views...", flush=True)
    oof_st1, vc_st1, te_st1 = fit_fixed_layers_consensus(esm_mean, [5, 6, 7], idx_tr, idx_vc, idx_te, y_tr, cid_tr, folds)
    oof_st3, vc_st3, te_st3 = fit_fixed_layers_consensus(esm_mean, [23, 24, 27, 31], idx_tr, idx_vc, idx_te, y_tr, cid_tr, folds)

    # Strictly identical Platt-logit scale across Train_CV / Val_Cal / Test_Holdout for all Option B stacks
    oof_m6 = prob_to_logit(preds_npz["oof_prob_M6_TopKSAE_Peak"])
    vc_m6 = prob_to_logit(preds_npz["vc_prob_M6_TopKSAE_Peak"])
    te_m6 = prob_to_logit(preds_npz["te_prob_M6_TopKSAE_Peak"])

    oof_m3 = prob_to_logit(preds_npz["oof_prob_M3_2DChemEnsemble"])
    vc_m3 = prob_to_logit(preds_npz["vc_prob_M3_2DChemEnsemble"])
    te_m3 = prob_to_logit(preds_npz["te_prob_M3_2DChemEnsemble"])

    oof_m2 = prob_to_logit(preds_npz["oof_prob_M2_EdgeMPNN_Mean"])
    vc_m2 = prob_to_logit(preds_npz["vc_prob_M2_EdgeMPNN_Mean"])
    te_m2 = prob_to_logit(preds_npz["te_prob_M2_EdgeMPNN_Mean"])

    oof_m7 = prob_to_logit(preds_npz["oof_prob_M7_UnifiedLoRA"])
    vc_m7 = prob_to_logit(preds_npz["vc_prob_M7_UnifiedLoRA"])
    te_m7 = prob_to_logit(preds_npz["te_prob_M7_UnifiedLoRA"])

    # Exact M8 frozen probabilities
    p_te_m8 = preds_npz["te_prob_M8_GrandMultimodal"]
    pred_te_m8 = (p_te_m8 >= 0.395).astype(int)

    # Exact locked M9 reproduction (matching locked M9 Test AUROC=0.7601 / F1=0.6667 for paired bootstrap)
    m9_lock_tr = np.vstack([
        oof_st1, oof_st3,
        preds_npz["oof_logit_mean_M6_TopKSAE_Peak"],
        preds_npz["oof_logit_mean_M3_2DChemEnsemble"],
        preds_npz["oof_logit_mean_M2_EdgeMPNN_Mean"],
        preds_npz["oof_logit_mean_M7_UnifiedLoRA"],
    ]).T
    m9_lock_vc = np.vstack([vc_st1, vc_st3, vc_m6, vc_m3, vc_m2, vc_m7]).T
    m9_lock_te = np.vstack([
        te_st1, te_st3,
        preds_npz["te_logit_mean_M6_TopKSAE_Peak"],
        preds_npz["te_logit_mean_M3_2DChemEnsemble"],
        preds_npz["te_logit_mean_M2_EdgeMPNN_Mean"],
        preds_npz["te_logit_mean_M7_UnifiedLoRA"],
    ]).T
    oof_m9_ref, vc_m9_ref, te_m9_ref, _ = fit_nested_lofo_convex_stack(
        m9_lock_tr, m9_lock_vc, m9_lock_te, y_tr, folds,
        ["Station1", "Station3", "M6", "M3", "M2", "M7"], l2_reg=0.15, w_min=0.05, w_max=0.40
    )
    platt_m9 = LogisticRegression(C=1.0).fit(oof_m9_ref.reshape(-1, 1), y_tr)
    p_oof_m9 = platt_m9.predict_proba(oof_m9_ref.reshape(-1, 1))[:, 1]
    p_te_m9 = platt_m9.predict_proba(te_m9_ref.reshape(-1, 1))[:, 1]
    th_m9 = max(np.linspace(0.25, 0.75, 101), key=lambda th: f1_score(y_tr, (p_oof_m9 >= th).astype(int)))
    pred_te_m9 = (p_te_m9 >= th_m9).astype(int)
    m9_repro_auc = float(roc_auc_score(y_te, p_te_m9))
    assert abs(m9_repro_auc - 0.7601) < 1e-4, f"Locked M9 repro drift: {m9_repro_auc}"
    ASSERTIONS += 1
    print(f"  [Ref] Locked M9 repro verified: Test AUROC={m9_repro_auc:.4f}, Test F1={f1_score(y_te, pred_te_m9):.4f}", flush=True)

    # Also evaluate strictly scale-consistent M9 (exact f_val_cal == f_test for conformal audit)
    m9_sc_tr = np.vstack([oof_st1, oof_st3, oof_m6, oof_m3, oof_m2, oof_m7]).T
    m9_sc_vc = np.vstack([vc_st1, vc_st3, vc_m6, vc_m3, vc_m2, vc_m7]).T
    m9_sc_te = np.vstack([te_st1, te_st3, te_m6, te_m3, te_m2, te_m7]).T
    oof_m9_sc, vc_m9_sc, te_m9_sc, _ = fit_nested_lofo_convex_stack(
        m9_sc_tr, m9_sc_vc, m9_sc_te, y_tr, folds,
        ["Station1", "Station3", "M6", "M3", "M2", "M7"], l2_reg=0.15, w_min=0.05, w_max=0.40
    )

    # -------------------------------------------------------------------------
    # Component B1: ProtT5-XL-UniRef50 (Last-Layer + Nested Multi-Station Consensus)
    # -------------------------------------------------------------------------
    print("  [B1] Fitting ProtT5-XL Last-Layer (L24) & Nested Multi-Station Consensus...", flush=True)
    oof_pt5_last, vc_pt5_last, te_pt5_last = fit_fixed_layers_consensus(prott5_all, [23], idx_tr, idx_vc, idx_te, y_tr, cid_tr, folds)
    oof_pt5_ms, vc_pt5_ms, te_pt5_ms, meta_pt5 = fit_nested_multistation_plm(
        prott5_all, early_range=range(3, 14), late_range=range(14, 24), k_early=3, k_late=4,
        idx_tr=idx_tr, idx_vc=idx_vc, idx_te=idx_te, y_tr=y_tr, cid_tr=cid_tr, folds=folds, name="B1_ProtT5_MultiStation"
    )

    # -------------------------------------------------------------------------
    # Component B2: ESM-C 600M (Last-Layer + Nested Multi-Station Consensus)
    # -------------------------------------------------------------------------
    print("  [B2] Fitting ESM-C 600M Last-Layer (L36) & Nested Multi-Station Consensus...", flush=True)
    oof_esmc_last, vc_esmc_last, te_esmc_last = fit_fixed_layers_consensus(esmc_all, [35], idx_tr, idx_vc, idx_te, y_tr, cid_tr, folds)
    oof_esmc_ms, vc_esmc_ms, te_esmc_ms, meta_esmc = fit_nested_multistation_plm(
        esmc_all, early_range=range(3, 18), late_range=range(18, 36), k_early=3, k_late=4,
        idx_tr=idx_tr, idx_vc=idx_vc, idx_te=idx_te, y_tr=y_tr, cid_tr=cid_tr, folds=folds, name="B2_ESMC600M_MultiStation"
    )

    # -------------------------------------------------------------------------
    # Component B3: Bio3D_WW35 (Standalone + Length-Residualized Sensitivity + Bio44/Chem18 Fusion)
    # -------------------------------------------------------------------------
    print("  [B3] Fitting Bio3D_WW35 Standalone, Length-Residualized Sensitivity & BioChem Fusion...", flush=True)
    oof_b3a, vc_b3a, te_b3a = fit_tabular_lr_catboost_ensemble(
        bio3d_ww35, idx_tr, idx_vc, idx_te, y_tr, cid_tr, folds, "B3a_Bio3D_WW35_Only"
    )
    oof_b3a_lr, vc_b3a_lr, te_b3a_lr = fit_tabular_lr_catboost_ensemble(
        bio3d_ww35, idx_tr, idx_vc, idx_te, y_tr, cid_tr, folds, "B3a_Bio3D_WW35_LenResid",
        lengths_all=lengths_all, residualize_len_thresh=0.30
    )
    X_bio3d_full = np.hstack([bio3d_ww35, bio44, chem18])
    oof_b3b, vc_b3b, te_b3b = fit_tabular_lr_catboost_ensemble(
        X_bio3d_full, idx_tr, idx_vc, idx_te, y_tr, cid_tr, folds, "B3b_Bio3D_WW35_BioChem"
    )

    # -------------------------------------------------------------------------
    # Component B4: Tri-pLM Orthogonal Consensus (ESM-2 St1/St3 + ProtT5-XL + ESM-C 600M)
    # -------------------------------------------------------------------------
    print("  [B4] Fitting Tri-pLM Orthogonal Consensus (ESM-2 + ProtT5-XL + ESM-C 600M)...", flush=True)
    b4_names = ["ESM2_Station1_L6_L8", "ESM2_Station3_L24_L32", "B1_ProtT5_MultiStation", "B2_ESMC600M_MultiStation"]
    oof_b4, vc_b4, te_b4, w_b4 = fit_nested_lofo_convex_stack(
        np.vstack([oof_st1, oof_st3, oof_pt5_ms, oof_esmc_ms]).T,
        np.vstack([vc_st1, vc_st3, vc_pt5_ms, vc_esmc_ms]).T,
        np.vstack([te_st1, te_st3, te_pt5_ms, te_esmc_ms]).T,
        y_tr, folds, b4_names, l2_reg=0.10, w_min=0.0, w_max=0.50
    )

    # -------------------------------------------------------------------------
    # Component B5a: Clean 6-Pillar Orthogonal Stack (Tri-pLM + Bio3D_WW35_BioChem + M3_2DChem)
    # -------------------------------------------------------------------------
    print("  [B5a] Fitting B5a_Orthogonal_Core6_Stack...", flush=True)
    b5a_names = [
        "ESM2_Station1_L6_L8",
        "ESM2_Station3_L24_L32",
        "B1_ProtT5_MultiStation",
        "B2_ESMC600M_MultiStation",
        "B3b_Bio3D_WW35_BioChem",
        "M3_2DChemEnsemble",
    ]
    oof_b5a, vc_b5a, te_b5a, w_b5a = fit_nested_lofo_convex_stack(
        np.vstack([oof_st1, oof_st3, oof_pt5_ms, oof_esmc_ms, oof_b3b, oof_m3]).T,
        np.vstack([vc_st1, vc_st3, vc_pt5_ms, vc_esmc_ms, vc_b3b, vc_m3]).T,
        np.vstack([te_st1, te_st3, te_pt5_ms, te_esmc_ms, te_b3b, te_m3]).T,
        y_tr, folds, b5a_names, l2_reg=0.12, w_min=0.0, w_max=0.35
    )

    # -------------------------------------------------------------------------
    # Component B5b (M11): Full Grand Orthogonal Multimodal Stack (8 Clean Views)
    # -------------------------------------------------------------------------
    print("  [B5b / M11] Fitting M11_OptionB_GrandOrthogonalMultimodal (8 Clean Views)...", flush=True)
    m11_names = [
        "ESM2_Station1_L6_L8",
        "ESM2_Station3_L24_L32",
        "B1_ProtT5_MultiStation",
        "B2_ESMC600M_MultiStation",
        "M6_TopKSAE_Peak",
        "B3b_Bio3D_WW35_BioChem",
        "M3_2DChemEnsemble",
        "M2_EdgeMPNN_Mean",
    ]
    oof_m11, vc_m11, te_m11, w_m11 = fit_nested_lofo_convex_stack(
        np.vstack([oof_st1, oof_st3, oof_pt5_ms, oof_esmc_ms, oof_m6, oof_b3b, oof_m3, oof_m2]).T,
        np.vstack([vc_st1, vc_st3, vc_pt5_ms, vc_esmc_ms, vc_m6, vc_b3b, vc_m3, vc_m2]).T,
        np.vstack([te_st1, te_st3, te_pt5_ms, te_esmc_ms, te_m6, te_b3b, te_m3, te_m2]).T,
        y_tr, folds, m11_names, l2_reg=0.12, w_min=0.0, w_max=0.35
    )

    # -------------------------------------------------------------------------
    # Unified Evaluation Function (Exact Platt, Thresholds, Conformal, Paired CIs)
    # -------------------------------------------------------------------------
    saved_probs = {}

    def eval_track(oof_lg, vc_lg, te_lg, name):
        platt = LogisticRegression(C=1.0).fit(oof_lg.reshape(-1, 1), y_tr)
        p_oof = platt.predict_proba(oof_lg.reshape(-1, 1))[:, 1]
        p_vc = platt.predict_proba(vc_lg.reshape(-1, 1))[:, 1]
        p_te = platt.predict_proba(te_lg.reshape(-1, 1))[:, 1]

        saved_probs[f"oof_prob_{name}"] = p_oof.astype(np.float32)
        saved_probs[f"vc_prob_{name}"] = p_vc.astype(np.float32)
        saved_probs[f"te_prob_{name}"] = p_te.astype(np.float32)

        # Standard F1 threshold tuned strictly on Train_CV OOF
        th_cal, best_f = 0.5, -1.0
        for th in np.linspace(0.25, 0.75, 101):
            f = f1_score(y_tr, (p_oof >= th).astype(int))
            if f > best_f:
                best_f, th_cal = f, float(th)

        pred_cal = (p_te >= th_cal).astype(int)
        pred_050 = (p_te >= 0.50).astype(int)

        # Exact finite-sample split-conformal on untouched Val_Cal (alpha=0.10, method='higher')
        alpha = 0.10
        s_vc = np.where(y_vc == 1, 1.0 - p_vc, p_vc)
        n_vc = len(y_vc)
        k_marg = math.ceil((n_vc + 1) * (1.0 - alpha))
        q_marg = float("inf") if k_marg > n_vc else float(np.quantile(s_vc, k_marg / n_vc, method="higher"))
        q_mond = {}
        for cls in (0, 1):
            s_c = s_vc[y_vc == cls]
            k_c = math.ceil((len(s_c) + 1) * (1.0 - alpha))
            q_mond[cls] = float("inf") if k_c > len(s_c) else float(np.quantile(s_c, k_c / len(s_c), method="higher"))

        s_te_true = np.where(y_te == 1, 1.0 - p_te, p_te)
        mond_thresh = np.where(y_te == 1, q_mond[1], q_mond[0])
        mond_cov = float(np.mean(s_te_true <= mond_thresh))
        marg_cov = float(np.mean(s_te_true <= q_marg))
        mond_pos_cov = float(np.mean(s_te_true[y_te == 1] <= q_mond[1]))
        mond_neg_cov = float(np.mean(s_te_true[y_te == 0] <= q_mond[0]))

        in_0 = p_te <= q_mond[0]
        in_1 = (1.0 - p_te) <= q_mond[1]
        is_sing = (in_0.astype(int) + in_1.astype(int)) == 1
        sing_pred = np.where(in_1, 1, 0)
        sing_f1 = float(f1_score(y_te[is_sing], sing_pred[is_sing], zero_division=0)) if np.any(is_sing) else 0.0
        sing_prec = float(precision_score(y_te[is_sing], sing_pred[is_sing], zero_division=0)) if np.any(is_sing) else 0.0
        sing_acc = float(accuracy_score(y_te[is_sing], sing_pred[is_sing])) if np.any(is_sing) else 0.0

        ci_strat = stratified_bootstrap_ci(y_te, p_te)
        ci_clust = cluster_block_bootstrap_ci(y_te, p_te, cid_te)
        vs_m8 = paired_stratified_bootstrap_delta(y_te, p_te, p_te_m8, pred_cal, pred_te_m8, cid_te)
        vs_m9 = paired_stratified_bootstrap_delta(y_te, p_te, p_te_m9, pred_cal, pred_te_m9, cid_te)

        # Length confounder R^2 on Test_Holdout logits
        r_len = float(np.corrcoef(prob_to_logit(p_te), len_te)[0, 1])
        r2_len = r_len * r_len

        out = {
            "train_cv_oof": {
                "auroc": round(float(roc_auc_score(y_tr, p_oof)), 4),
                "auprc": round(float(average_precision_score(y_tr, p_oof)), 4),
                "f1_cal": round(float(f1_score(y_tr, (p_oof >= th_cal).astype(int))), 4),
                "mcc_cal": round(float(matthews_corrcoef(y_tr, (p_oof >= th_cal).astype(int))), 4),
                "brier": round(float(brier_score_loss(y_tr, p_oof)), 4),
                "ece": round(compute_ece(y_tr, p_oof), 4),
                "th_cal": round(th_cal, 4),
            },
            "val_cal": {
                "auroc": round(float(roc_auc_score(y_vc, p_vc)), 4),
                "auprc": round(float(average_precision_score(y_vc, p_vc)), 4),
                "brier": round(float(brier_score_loss(y_vc, p_vc)), 4),
                "ece": round(compute_ece(y_vc, p_vc), 4),
                "q_mondrian_0": round(q_mond[0], 6),
                "q_mondrian_1": round(q_mond[1], 6),
            },
            "test_holdout": {
                "auroc": round(float(roc_auc_score(y_te, p_te)), 4),
                "auroc_ci95_strat": [round(ci_strat[0], 4), round(ci_strat[1], 4)],
                "auroc_ci95_cluster": [round(ci_clust[0], 4), round(ci_clust[1], 4)],
                "auprc": round(float(average_precision_score(y_te, p_te)), 4),
                "f1_cal": round(float(f1_score(y_te, pred_cal)), 4),
                "f1_at_050": round(float(f1_score(y_te, pred_050)), 4),
                "mcc_cal": round(float(matthews_corrcoef(y_te, pred_cal)), 4),
                "mcc_at_050": round(float(matthews_corrcoef(y_te, pred_050)), 4),
                "acc_cal": round(float(accuracy_score(y_te, pred_cal)), 4),
                "brier": round(float(brier_score_loss(y_te, p_te)), 4),
                "ece": round(compute_ece(y_te, p_te), 4),
                "logit_length_r2": round(r2_len, 4),
                "vs_M8_paired": vs_m8,
                "vs_M9_paired": vs_m9,
                "subgroups": {
                    "ultra_strict_hom_lt40_n": int(np.sum(lt40_mask)),
                    "ultra_strict_hom_lt40_pos": int(np.sum(y_te[lt40_mask] == 1)),
                    "ultra_strict_hom_lt40_auroc": round(float(roc_auc_score(y_te[lt40_mask], p_te[lt40_mask])), 4),
                    "ultra_strict_hom_lt40_f1": round(float(f1_score(y_te[lt40_mask], pred_cal[lt40_mask])), 4),
                    "neutral_acidic_pos_recall": round(float(np.mean(pred_cal[neutral_acidic_pos_mask] == 1)), 4),
                    "cys2_auroc": round(float(roc_auc_score(y_te[cys2_mask], p_te[cys2_mask])), 4),
                    "hard_neg_spec_cal": round(float(np.mean(pred_cal[hard_neg_mask] == 0)), 4),
                },
                "split_conformal": {
                    "quantile_convention": "np.quantile(..., k/n, method='higher') [conservative +1 rank when k<n, matching locked M9]",
                    "marginal_coverage": round(marg_cov, 4),
                    "mondrian_overall_coverage": round(mond_cov, 4),
                    "mondrian_pos_coverage": round(mond_pos_cov, 4),
                    "mondrian_neg_coverage": round(mond_neg_cov, 4),
                    "conformal_undercoverage_note": (
                        "Any empirical marginal or Mondrian (overall/class-conditional) coverage <0.90 reflects finite-sample distribution shift across unseen <50% ID scaffolds."
                    ),
                    "mondrian_singleton_frac": round(float(np.mean(is_sing)), 4),
                    "mondrian_singleton_n": int(np.sum(is_sing)),
                    "mondrian_singleton_f1": round(sing_f1, 4),
                    "mondrian_singleton_precision": round(sing_prec, 4),
                    "mondrian_singleton_acc": round(sing_acc, 4),
                },
            },
        }
        print(
            f"{name:38s} | OOF={out['train_cv_oof']['auroc']:.4f} | Val={out['val_cal']['auroc']:.4f} "
            f"| Test AUC={out['test_holdout']['auroc']:.4f} (<40%:{out['test_holdout']['subgroups']['ultra_strict_hom_lt40_auroc']:.4f}) "
            f"| F1={out['test_holdout']['f1_cal']:.4f} | MCC={out['test_holdout']['mcc_cal']:.4f} "
            f"| HNeg={out['test_holdout']['subgroups']['hard_neg_spec_cal']*100:.1f}% "
            f"| SingF1={sing_f1:.4f} ({np.mean(is_sing)*100:.1f}%, Cov={mond_cov*100:.1f}%)",
            flush=True,
        )
        return out

    tracks = {}
    tracks["M9_Locked_Ref_Check"] = eval_track(oof_m9_ref, vc_m9_ref, te_m9_ref, "M9_Locked_Ref_Check")
    tracks["M9_ScaleConsistent_Check"] = eval_track(oof_m9_sc, vc_m9_sc, te_m9_sc, "M9_ScaleConsistent_Check")
    tracks["B1_ProtT5_LastLayer_L24"] = eval_track(oof_pt5_last, vc_pt5_last, te_pt5_last, "B1_ProtT5_LastLayer_L24")
    tracks["B1_ProtT5_MultiStation"] = eval_track(oof_pt5_ms, vc_pt5_ms, te_pt5_ms, "B1_ProtT5_MultiStation")
    tracks["B2_ESMC600M_LastLayer_L36"] = eval_track(oof_esmc_last, vc_esmc_last, te_esmc_last, "B2_ESMC600M_LastLayer_L36")
    tracks["B2_ESMC600M_MultiStation"] = eval_track(oof_esmc_ms, vc_esmc_ms, te_esmc_ms, "B2_ESMC600M_MultiStation")
    tracks["B3a_Bio3D_WW35_Only"] = eval_track(oof_b3a, vc_b3a, te_b3a, "B3a_Bio3D_WW35_Only")
    tracks["B3a_Bio3D_WW35_LenResid"] = eval_track(oof_b3a_lr, vc_b3a_lr, te_b3a_lr, "B3a_Bio3D_WW35_LenResid")
    tracks["B3b_Bio3D_WW35_BioChem"] = eval_track(oof_b3b, vc_b3b, te_b3b, "B3b_Bio3D_WW35_BioChem")
    tracks["B4_TriPLM_Orthogonal_Consensus"] = eval_track(oof_b4, vc_b4, te_b4, "B4_TriPLM_Orthogonal_Consensus")
    tracks["B5a_Orthogonal_Core6_Stack"] = eval_track(oof_b5a, vc_b5a, te_b5a, "B5a_Orthogonal_Core6_Stack")
    tracks["M11_OptionB_GrandOrthogonalMultimodal"] = eval_track(oof_m11, vc_m11, te_m11, "M11_OptionB_GrandOrthogonalMultimodal")

    # Post-run lock integrity assertion
    verify_locked_baselines_intact()

    payload = {
        "study_status": "exploratory_post_gateC_negative_ablation",
        "methodological_notes": {
            "train_cv_oof_calibration_note": (
                "Train_CV OOF Brier/ECE/F1 are post-Platt/post-threshold diagnostics on Train_CV, "
                "and Level-1 LOFO stacking has standard second-order OOF coupling; Val_Cal and Test_Holdout remain 100% out-of-sample."
            ),
            "conformal_exchangeability_note": (
                "All Option B stacks (B4, B5a, M11) and M9_ScaleConsistent_Check use strictly identical "
                "Platt-calibrated probability logits across Train_CV/Val_Cal/Test_Holdout for frozen Stage B views (f_val_cal == f_test)."
            ),
            "locked_M10_conformal_singleton_reference": {
                "track": "M10_Mechanistic_MultiStation_GrandStack",
                "conformal_singleton_f1": 0.8302,
                "conformal_singleton_precision": 0.8148,
                "conformal_singleton_acc": 0.8269,
                "conformal_singleton_frac": 0.4,
                "mondrian_coverage": 0.9308,
            },
        },
        "option": "Option B: Orthogonal Multi-Backbone pLMs (ProtT5-XL + ESM-C 600M) + 3D ETKDGv3/rdFreeSASA & Wimley-White Membrane Energetics (Bio3D_WW35)",
        "runtime_assertions_verified": ASSERTIONS,
        "elapsed_sec": round(time.time() - t0, 1),
        "layer_selection_diagnostics": {
            "ProtT5_XL_24L": meta_pt5,
            "ESMC_600M_36L": meta_esmc,
        },
        "lofo_stack_mean_weights": {
            "B4_TriPLM_Orthogonal_Consensus": w_b4,
            "B5a_Orthogonal_Core6_Stack": w_b5a,
            "M11_OptionB_GrandOrthogonalMultimodal": w_m11,
        },
        "tracks": tracks,
    }
    out_json = RES_DIR / "stageB_optionB_orthogonal_multimodal_results.json"
    out_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    np.savez_compressed(RES_DIR / "stageB_optionB_preds.npz", **saved_probs)
    print(f"=== OPTION B COMPLETE in {payload['elapsed_sec']}s | Assertions={ASSERTIONS} | Saved {out_json} ===", flush=True)


if __name__ == "__main__":
    main()
