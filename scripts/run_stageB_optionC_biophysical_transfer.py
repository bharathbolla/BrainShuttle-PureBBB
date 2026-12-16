#!/usr/bin/env python3
"""
Option C: External Biophysical Transfer Learning Pipeline
  - C1: CycPeptMPDB (~7,300+ unique cyclic peptides with continuous experimental log P_app)
        Multi-model passive membrane permeability oracle (LightGBM + Ridge + 3-seed LayerNorm
        PyTorch CycPeptNet MLP) transferring predicted log P_app, P(high perm >= -6.0), and
        64D passive-diffusion manifold onto pure-BBB N=744 peptides.
  - C2: APD3 / APD2024a (zero-leakage purged, length-matched natural 5-30 aa AMPs)
        (a) C2a_APD3_LyticContrast_Filter: BBB-Pos vs Length-Matched APD3 ESM-2 Multi-Station filter.
        (b) C2b_ESM2_MultiStation_SoftAPD3_Aug: Inner-CV-tuned soft-weighted AMP hard-negative
            regularization across ESM-2 Station 1 (L6-L8) & Station 3 (L24,L25,L28,L32).
  - C3 / M12: Scale-consistent (f_val_cal == f_test) nested LOFO convex meta-stacks evaluated
        against locked M8, M9, and M10 with paired peptide-level stratified AND cluster-block
        bootstrap (n_boot=2000), exact Gate C <40% ID slice (n=79, pos=30), and exact Val_Cal
        split-conformal quantiles (np.quantile(..., method='higher')).

Strict Zero-Leakage, Isolation & Runtime Integrity Contract (AGENTS.md Rules 1-5):
  - 100% isolated inside BrainShuttle_Research/11_Expanded_PureBBB_5to30_Protocol/
  - Verifies all 8 cryptographic SHA-256 baseline locks before AND after execution.
  - Zero BatchNorm; fresh LayerNorm/parameter SHA-256 & empty AdamW state assertions on every seed.
  - All scalers, SVD projections, C/lambda tuning, Platt calibrators, LOFO weights, and F1
    thresholds fitted strictly inside Train_CV (n=557, 263 clusters).
"""
import hashlib
import json
import math
import os
import random
import time
from pathlib import Path

os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"

import lightgbm as lgb
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from catboost import CatBoostClassifier
from rapidfuzz import fuzz, process as rf_process
from rapidfuzz.distance import Levenshtein
from scipy.optimize import minimize
from scipy.stats import spearmanr
from sklearn.decomposition import TruncatedSVD
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    f1_score,
    matthews_corrcoef,
    mean_squared_error,
    precision_score,
    r2_score,
    roc_auc_score,
)
from sklearn.model_selection import GroupKFold, StratifiedGroupKFold
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, TensorDataset

BASE_DIR = Path(__file__).resolve().parents[1]
SPLIT_DIR = BASE_DIR / "data" / "curated_splits"
CACHE_DIR = BASE_DIR / "data" / "feature_cache"
RES_DIR = BASE_DIR / "results"
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

SEEDS_3 = (42, 123, 777)
ASSERTIONS = 0
_PREV_HASHES = set()


def seed_everything(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def verify_fresh_module_and_opt(mod: nn.Module, opt: torch.optim.Optimizer):
    global ASSERTIONS
    for m in mod.modules():
        assert not isinstance(m, (nn.BatchNorm1d, nn.BatchNorm2d, nn.BatchNorm3d)), "BatchNorm forbidden!"
        if isinstance(m, nn.LayerNorm):
            assert torch.allclose(m.weight.detach(), torch.ones_like(m.weight)), "LayerNorm weight != 1"
            assert torch.allclose(m.bias.detach(), torch.zeros_like(m.bias)), "LayerNorm bias != 0"
    h = hashlib.sha256()
    for n, p in sorted(mod.named_parameters(), key=lambda kv: kv[0]):
        h.update(n.encode("utf-8"))
        h.update(p.detach().cpu().numpy().tobytes())
    hd = h.hexdigest()
    assert hd not in _PREV_HASHES, "Parameter init hash collision!"
    _PREV_HASHES.add(hd)
    assert len(opt.state) == 0, "Optimizer state non-empty!"
    ASSERTIONS += 1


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


def paired_bootstrap_delta(y_true, score_a, score_b, pred_a, pred_b, cids, n_boot=2000, seed=77):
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


class CycPeptNet(nn.Module):
    """Residual LayerNorm MLP (0 BatchNorm) pretrained strictly on CycPeptMPDB log P_app."""
    def __init__(self, d_in: int, d_hid: int = 192, d_emb: int = 64, dropout: float = 0.25):
        super().__init__()
        self.in_norm = nn.LayerNorm(d_in)
        self.fc1 = nn.Linear(d_in, d_hid)
        self.ln1 = nn.LayerNorm(d_hid)
        self.drop1 = nn.Dropout(dropout)
        self.fc2 = nn.Linear(d_hid, d_hid)
        self.ln2 = nn.LayerNorm(d_hid)
        self.drop2 = nn.Dropout(dropout)
        self.fc_emb = nn.Linear(d_hid, d_emb)
        self.ln_emb = nn.LayerNorm(d_emb)
        self.head_reg = nn.Linear(d_emb, 1)
        self.head_cls = nn.Linear(d_emb, 1)

    def forward(self, x):
        h = F.gelu(self.ln1(self.fc1(self.in_norm(x))))
        h = h + self.drop2(F.gelu(self.ln2(self.fc2(self.drop1(h)))))
        emb = F.gelu(self.ln_emb(self.fc_emb(h)))
        return self.head_reg(emb).squeeze(-1), self.head_cls(emb).squeeze(-1), emb


def train_cycpeptmpdb_oracle_and_transfer(cyc_npz):
    """
    Train passive membrane permeability oracle strictly on purged CycPeptMPDB (~7,300 cyclic peptides).
    First validates via 5-fold Murcko-scaffold GroupKFold CV; then fits full purged CycPeptMPDB
    ensemble (LightGBM + Ridge + 3-seed CycPeptNet) and extracts transferred features for N=744 BBB.
    """
    t0 = time.time()
    X_c22 = cyc_npz["X_cyc_chem22"].astype(np.float32)
    X_fp = cyc_npz["X_cyc_ecfp"].astype(np.float32)
    y_reg = cyc_npz["y_cyc_logpapp"].astype(np.float32)
    y_cls = (y_reg >= -6.0).astype(np.int32)
    scafs = cyc_npz["cyc_scaffolds"]

    X_bbb_c22 = cyc_npz["X_bbb_chem22"].astype(np.float32)
    X_bbb_fp = cyc_npz["X_bbb_ecfp"].astype(np.float32)

    X_cyc_full = np.hstack([X_c22, X_fp])
    X_bbb_full = np.hstack([X_bbb_c22, X_bbb_fp])

    # 1. 5-fold Murcko-scaffold GroupKFold internal validation on CycPeptMPDB
    print(f"  [C1 CycPeptMPDB] Validating passive permeability oracle via 5-fold Murcko-scaffold CV (n={len(y_reg)})...", flush=True)
    gkf = GroupKFold(n_splits=5)
    oof_lgb_reg = np.zeros(len(y_reg), dtype=np.float32)
    oof_lgb_cls = np.zeros(len(y_reg), dtype=np.float32)
    oof_ridge = np.zeros(len(y_reg), dtype=np.float32)

    for tr, va in gkf.split(X_cyc_full, y_reg, scafs):
        m_reg = lgb.LGBMRegressor(
            n_estimators=400, learning_rate=0.05, num_leaves=31, subsample=0.8,
            colsample_bytree=0.5, random_state=42, verbose=-1, n_jobs=8
        )
        m_reg.fit(X_cyc_full[tr], y_reg[tr])
        oof_lgb_reg[va] = m_reg.predict(X_cyc_full[va])

        m_cls = lgb.LGBMClassifier(
            n_estimators=400, learning_rate=0.05, num_leaves=31, subsample=0.8,
            colsample_bytree=0.5, random_state=42, verbose=-1, n_jobs=8
        )
        m_cls.fit(X_cyc_full[tr], y_cls[tr])
        oof_lgb_cls[va] = m_cls.predict_proba(X_cyc_full[va])[:, 1]

        sc = StandardScaler()
        Xtr_s = np.hstack([sc.fit_transform(X_c22[tr]), X_fp[tr]])
        Xva_s = np.hstack([sc.transform(X_c22[va]), X_fp[va]])
        rd = Ridge(alpha=100.0).fit(Xtr_s, y_reg[tr])
        oof_ridge[va] = rd.predict(Xva_s)

    oracle_cv_meta = {
        "n_cycpeptmpdb": int(len(y_reg)),
        "lgb_scaffold_cv_r2": round(float(r2_score(y_reg, oof_lgb_reg)), 4),
        "lgb_scaffold_cv_spearman": round(float(spearmanr(y_reg, oof_lgb_reg).statistic), 4),
        "lgb_scaffold_cv_rmse": round(float(math.sqrt(mean_squared_error(y_reg, oof_lgb_reg))), 4),
        "lgb_scaffold_cv_highperm_auroc": round(float(roc_auc_score(y_cls, oof_lgb_cls)), 4),
        "ridge_scaffold_cv_r2": round(float(r2_score(y_reg, oof_ridge)), 4),
        "ridge_scaffold_cv_spearman": round(float(spearmanr(y_reg, oof_ridge).statistic), 4),
    }
    print(
        f"  [C1 CycPeptMPDB] Scaffold-CV: LGB R2={oracle_cv_meta['lgb_scaffold_cv_r2']:.4f}, "
        f"Spearman={oracle_cv_meta['lgb_scaffold_cv_spearman']:.4f}, "
        f"HighPerm AUROC={oracle_cv_meta['lgb_scaffold_cv_highperm_auroc']:.4f} | "
        f"Ridge Spearman={oracle_cv_meta['ridge_scaffold_cv_spearman']:.4f}",
        flush=True,
    )

    # 2. Fit full purged CycPeptMPDB oracle models (zero BBB labels ever seen!)
    lgb_r_full = lgb.LGBMRegressor(
        n_estimators=500, learning_rate=0.05, num_leaves=31, subsample=0.8,
        colsample_bytree=0.5, random_state=42, verbose=-1, n_jobs=8
    ).fit(X_cyc_full, y_reg)
    lgb_c_full = lgb.LGBMClassifier(
        n_estimators=500, learning_rate=0.05, num_leaves=31, subsample=0.8,
        colsample_bytree=0.5, random_state=42, verbose=-1, n_jobs=8
    ).fit(X_cyc_full, y_cls)

    sc_full = StandardScaler()
    X_cyc_sc = np.hstack([sc_full.fit_transform(X_c22), X_fp]).astype(np.float32)
    X_bbb_sc = np.hstack([sc_full.transform(X_bbb_c22), X_bbb_fp]).astype(np.float32)
    ridge_full = Ridge(alpha=100.0).fit(X_cyc_sc, y_reg)

    pred_lgb_r = lgb_r_full.predict(X_bbb_full).astype(np.float32)
    pred_lgb_c = lgb_c_full.predict_proba(X_bbb_full)[:, 1].astype(np.float32)
    pred_ridge_r = ridge_full.predict(X_bbb_sc).astype(np.float32)

    # 3. Fit 3-seed PyTorch LayerNorm CycPeptNet on SVD(ECFP2048->128) + Chem22 (150D input)
    svd_fp = TruncatedSVD(n_components=128, random_state=42)
    X_cyc_fp128 = svd_fp.fit_transform(X_fp).astype(np.float32)
    X_bbb_fp128 = svd_fp.transform(X_bbb_fp).astype(np.float32)
    sc_nn = StandardScaler()
    X_cyc_nn = sc_nn.fit_transform(np.hstack([X_c22, X_cyc_fp128])).astype(np.float32)
    X_bbb_nn = sc_nn.transform(np.hstack([X_bbb_c22, X_bbb_fp128])).astype(np.float32)

    # Standardize regression target for stable Huber loss
    y_mu, y_sd = float(np.mean(y_reg)), float(np.std(y_reg) + 1e-8)
    y_reg_z = ((y_reg - y_mu) / y_sd).astype(np.float32)

    pred_mlp_r_s = np.zeros((len(SEEDS_3), len(X_bbb_nn)), dtype=np.float32)
    pred_mlp_c_s = np.zeros((len(SEEDS_3), len(X_bbb_nn)), dtype=np.float32)
    emb_mlp_s = np.zeros((len(SEEDS_3), len(X_bbb_nn), 64), dtype=np.float32)

    X_bbb_t = torch.tensor(X_bbb_nn, dtype=torch.float32, device=DEVICE)
    for si, sd in enumerate(SEEDS_3):
        seed_everything(sd + 900)
        net = CycPeptNet(X_cyc_nn.shape[1], d_hid=192, d_emb=64, dropout=0.25).to(DEVICE)
        opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=2e-3)
        verify_fresh_module_and_opt(net, opt)
        g = torch.Generator().manual_seed(sd + 900)
        ds = TensorDataset(
            torch.tensor(X_cyc_nn, dtype=torch.float32),
            torch.tensor(y_reg_z, dtype=torch.float32),
            torch.tensor(y_cls, dtype=torch.float32),
        )
        dl = DataLoader(ds, batch_size=128, shuffle=True, generator=g)
        net.train()
        for _ in range(25):
            for xb, yrb, ycb in dl:
                xb, yrb, ycb = xb.to(DEVICE), yrb.to(DEVICE), ycb.to(DEVICE)
                opt.zero_grad()
                pr, pc, _ = net(xb)
                loss = F.huber_loss(pr, yrb, delta=1.0) + 0.5 * F.binary_cross_entropy_with_logits(pc, ycb)
                loss.backward()
                opt.step()
        net.eval()
        with torch.no_grad():
            pr, pc, emb = net(X_bbb_t)
            pred_mlp_r_s[si] = pr.cpu().numpy() * y_sd + y_mu
            pred_mlp_c_s[si] = torch.sigmoid(pc).cpu().numpy()
            emb_mlp_s[si] = emb.cpu().numpy()
        del net

    P_cyc5 = np.vstack([
        pred_lgb_r,
        pred_ridge_r,
        pred_mlp_r_s.mean(axis=0),
        pred_lgb_c,
        pred_mlp_c_s.mean(axis=0),
    ]).T.astype(np.float32)
    # Concatenate 3-seed hidden embeddings (192D) prior to fold-local SVD to avoid averaging unaligned hidden units (F05)
    Z_cyc192 = np.hstack([emb_mlp_s[si] for si in range(len(SEEDS_3))]).astype(np.float32)
    oracle_cv_meta["elapsed_sec"] = round(time.time() - t0, 1)
    print(f"  [C1 CycPeptMPDB] Transferred P_cyc5={P_cyc5.shape} & Z_cyc192={Z_cyc192.shape} in {oracle_cv_meta['elapsed_sec']}s", flush=True)
    return P_cyc5, Z_cyc192, oracle_cv_meta


def _len_bin(L: int) -> str:
    if L <= 10:
        return "05-10"
    if L <= 15:
        return "11-15"
    if L <= 20:
        return "16-20"
    if L <= 25:
        return "21-25"
    return "26-30"


def _fold_symmetric_apd3_mask_and_weights(G_apd_tr, L_apd_tr, apd_lens, tr_idx, va_idx, y_tr, len_tr):
    """
    Strictly fold-local, class-symmetric APD3 purge & train-fold-only length-bin weighting (F01 fix):
      - Removes any APD3 peptide sharing >=50% global ID or >=80% partial_ratio containment with ANY
        peptide in tr_idx or va_idx (100% symmetric across both classes -> zero OOF asymmetry).
      - Fits length-bin matching weights strictly to tr_idx positives (zero va_idx peeking).
    """
    all_fold = np.concatenate([tr_idx, va_idx])
    keep = (G_apd_tr[:, all_fold].max(axis=1) < 0.50) & (L_apd_tr[:, all_fold].max(axis=1) < 80.0)
    k_idx = np.where(keep)[0]
    pos_lens = len_tr[tr_idx[y_tr[tr_idx] == 1]]
    tr_pos_bins = pd.Series([_len_bin(int(x)) for x in pos_lens]).value_counts(normalize=True).to_dict()
    apd_bins = [_len_bin(int(x)) for x in apd_lens[k_idx]]
    apd_bin_p = pd.Series(apd_bins).value_counts(normalize=True).to_dict()
    w = np.array([tr_pos_bins.get(b, 0.0) / max(apd_bin_p.get(b, 1e-6), 1e-6) for b in apd_bins], dtype=np.float64)
    w = w / float(np.mean(w))
    return k_idx, w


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


def fit_apd3_lytic_contrast_filter(esm_bbb, apd_stations, apd_lens, G_apd_tr, L_apd_tr, idx_tr, idx_vc, idx_te, y_tr, cid_tr, len_tr, folds):
    """
    C2a: Pure BBB-Pos (Train_k positives) vs Fold-Symmetric Length-Matched APD3 Natural AMPs (y=0)
    contrast filter across all 7 ESM-2 station layers (L6, L7, L8, L24, L25, L28, L32).
    """
    global ASSERTIONS
    station_idx_bbb = [5, 6, 7, 23, 24, 27, 31]
    oof = np.zeros(len(idx_tr), dtype=np.float32)
    vc_f = np.zeros((len(folds), len(idx_vc)), dtype=np.float32)
    te_f = np.zeros((len(folds), len(idx_te)), dtype=np.float32)
    kept_counts = []

    for k, (tr, va) in enumerate(folds):
        assert len(set(cid_tr[tr]).intersection(set(cid_tr[va]))) == 0
        ASSERTIONS += 1
        k_apd, w_apd_raw = _fold_symmetric_apd3_mask_and_weights(G_apd_tr, L_apd_tr, apd_lens, tr, va, y_tr, len_tr)
        kept_counts.append(int(len(k_apd)))
        pos_tr_idx = tr[y_tr[tr] == 1]
        n_pos = len(pos_tr_idx)
        n_apd = len(k_apd)
        w_pos = np.ones(n_pos, dtype=np.float64)
        w_apd = w_apd_raw * (float(n_pos) / float(np.sum(w_apd_raw)))
        y_bin = np.concatenate([np.ones(n_pos, dtype=int), np.zeros(n_apd, dtype=int)])
        sw = np.concatenate([w_pos, w_apd])

        va_s = np.zeros(len(va), dtype=np.float64)
        vc_s = np.zeros(len(idx_vc), dtype=np.float64)
        te_s = np.zeros(len(idx_te), dtype=np.float64)

        for li_apd, l_bbb in enumerate(station_idx_bbb):
            X_fit_raw = np.vstack([esm_bbb[idx_tr[pos_tr_idx], l_bbb, :], apd_stations[k_apd, li_apd, :]])
            sc = StandardScaler()
            X_fit = sc.fit_transform(X_fit_raw)
            clf = LogisticRegression(C=0.01, max_iter=1000).fit(X_fit, y_bin, sample_weight=sw)

            dtr_bbb = clf.decision_function(sc.transform(esm_bbb[idx_tr[tr], l_bbb, :]))
            m, s = float(np.mean(dtr_bbb)), float(np.std(dtr_bbb) + 1e-8)
            va_s += (clf.decision_function(sc.transform(esm_bbb[idx_tr[va], l_bbb, :])) - m) / s
            vc_s += (clf.decision_function(sc.transform(esm_bbb[idx_vc, l_bbb, :])) - m) / s
            te_s += (clf.decision_function(sc.transform(esm_bbb[idx_te, l_bbb, :])) - m) / s

        oof[va] = (va_s / len(station_idx_bbb)).astype(np.float32)
        vc_f[k] = (vc_s / len(station_idx_bbb)).astype(np.float32)
        te_f[k] = (te_s / len(station_idx_bbb)).astype(np.float32)
    print(f"  [C2a_APD3_LyticContrast_Filter] Mean fold-symmetric APD3 kept={np.mean(kept_counts):.1f} | OOF AUC={roc_auc_score(y_tr, oof):.4f}", flush=True)
    return oof, vc_f.mean(axis=0), te_f.mean(axis=0)


def fit_apd3_soft_augmented_station(esm_bbb, apd_stations, apd_lens, G_apd_tr, L_apd_tr, layer_pairs, idx_tr, idx_vc, idx_te, y_tr, cid_tr, len_tr, folds, name):
    """
    C2b: Soft-weighted fold-symmetric APD3 hard-negative augmentation inside ESM-2 stations.
    Inside each outer fold k and inner fold (itr, iva), applies symmetric <50% global / <80%
    partial_ratio purge and fold-local length-bin weighting before tuning (C, lambda_amp).
    """
    global ASSERTIONS
    oof = np.zeros(len(idx_tr), dtype=np.float32)
    vc_f = np.zeros((len(folds), len(idx_vc)), dtype=np.float32)
    te_f = np.zeros((len(folds), len(idx_te)), dtype=np.float32)
    chosen_lambdas = []

    for k, (tr, va) in enumerate(folds):
        assert len(set(cid_tr[tr]).intersection(set(cid_tr[va]))) == 0
        ASSERTIONS += 1
        in_folds = list(StratifiedGroupKFold(n_splits=4).split(tr, y_tr[tr], cid_tr[tr]))
        # Precompute fold-local symmetric APD3 subsets & length weights for outer fold & all 4 inner folds
        k_apd_out, w_apd_out = _fold_symmetric_apd3_mask_and_weights(G_apd_tr, L_apd_tr, apd_lens, tr, va, y_tr, len_tr)
        inner_apd = [
            _fold_symmetric_apd3_mask_and_weights(G_apd_tr, L_apd_tr, apd_lens, tr[itr], tr[iva], y_tr, len_tr)
            for itr, iva in in_folds
        ]

        va_s = np.zeros(len(va), dtype=np.float64)
        vc_s = np.zeros(len(idx_vc), dtype=np.float64)
        te_s = np.zeros(len(idx_te), dtype=np.float64)

        for li_apd, l_bbb in layer_pairs:
            best_cfg = (0.01, 0.05)
            best_auc = -1.0
            for lam in (0.0, 0.05, 0.15, 0.30, 0.50):
                for c_val in (0.005, 0.01, 0.02):
                    in_o = np.zeros(len(tr), dtype=np.float64)
                    for fi_idx, (itr, iva) in enumerate(in_folds):
                        X_bb = esm_bbb[idx_tr[tr[itr]], l_bbb, :]
                        y_bb = y_tr[tr[itr]]
                        n_p = float(np.sum(y_bb == 1))
                        n_n = float(np.sum(y_bb == 0))
                        w_bb = np.where(y_bb == 1, 1.0, (n_p / max(n_n, 1.0)) * (1.0 / (1.0 + lam)))
                        sc = StandardScaler()
                        if lam > 0.0:
                            k_in, w_in = inner_apd[fi_idx]
                            X_aug = np.vstack([X_bb, apd_stations[k_in, li_apd, :]])
                            y_aug = np.concatenate([y_bb, np.zeros(len(k_in), dtype=int)])
                            w_amp = w_in * (n_p * (lam / (1.0 + lam)) / float(np.sum(w_in)))
                            sw = np.concatenate([w_bb, w_amp])
                            Xit = sc.fit_transform(X_aug)
                            clf = LogisticRegression(C=c_val, max_iter=1000).fit(Xit, y_aug, sample_weight=sw)
                        else:
                            Xit = sc.fit_transform(X_bb)
                            clf = LogisticRegression(C=c_val, max_iter=1000).fit(Xit, y_bb, sample_weight=w_bb)
                        in_o[iva] = clf.decision_function(sc.transform(esm_bbb[idx_tr[tr[iva]], l_bbb, :]))
                    a = roc_auc_score(y_tr[tr], in_o)
                    if a > best_auc:
                        best_auc = a
                        best_cfg = (c_val, lam)

            best_c, best_lam = best_cfg
            chosen_lambdas.append(best_lam)
            X_bb = esm_bbb[idx_tr[tr], l_bbb, :]
            y_bb = y_tr[tr]
            n_p = float(np.sum(y_bb == 1))
            n_n = float(np.sum(y_bb == 0))
            w_bb = np.where(y_bb == 1, 1.0, (n_p / max(n_n, 1.0)) * (1.0 / (1.0 + best_lam)))
            sc = StandardScaler()
            if best_lam > 0.0:
                X_aug = np.vstack([X_bb, apd_stations[k_apd_out, li_apd, :]])
                y_aug = np.concatenate([y_bb, np.zeros(len(k_apd_out), dtype=int)])
                w_amp = w_apd_out * (n_p * (best_lam / (1.0 + best_lam)) / float(np.sum(w_apd_out)))
                sw = np.concatenate([w_bb, w_amp])
                Xtr = sc.fit_transform(X_aug)
                clf = LogisticRegression(C=best_c, max_iter=1000).fit(Xtr, y_aug, sample_weight=sw)
            else:
                Xtr = sc.fit_transform(X_bb)
                clf = LogisticRegression(C=best_c, max_iter=1000).fit(Xtr, y_bb, sample_weight=w_bb)

            dtr = clf.decision_function(sc.transform(X_bb))
            m, s = float(np.mean(dtr)), float(np.std(dtr) + 1e-8)
            va_s += (clf.decision_function(sc.transform(esm_bbb[idx_tr[va], l_bbb, :])) - m) / s
            vc_s += (clf.decision_function(sc.transform(esm_bbb[idx_vc, l_bbb, :])) - m) / s
            te_s += (clf.decision_function(sc.transform(esm_bbb[idx_te, l_bbb, :])) - m) / s

        oof[va] = (va_s / len(layer_pairs)).astype(np.float32)
        vc_f[k] = (vc_s / len(layer_pairs)).astype(np.float32)
        te_f[k] = (te_s / len(layer_pairs)).astype(np.float32)

    print(f"  [{name}] Inner-CV mean lambda_AMP={np.mean(chosen_lambdas):.3f} | OOF AUC={roc_auc_score(y_tr, oof):.4f}", flush=True)
    return oof, vc_f.mean(axis=0), te_f.mean(axis=0), round(float(np.mean(chosen_lambdas)), 4)


def fit_c1b_transfer_probe(P_cyc5, Z_cyc192, bio44, chem18, idx_tr, idx_vc, idx_te, y_tr, cid_tr, folds, use_cycpept=True, label="C1b_CycPept_Transfer_BioChem"):
    """
    Zero-leakage 5-fold (L2-LR + 3-seed CatBoost) probe.
    When use_cycpept=False, runs the exact matched Bio44+Chem18-only ablation control (F03).
    """
    global ASSERTIONS
    oof_lr = np.zeros(len(idx_tr), dtype=np.float32)
    vc_lr_f = np.zeros((len(folds), len(idx_vc)), dtype=np.float32)
    te_lr_f = np.zeros((len(folds), len(idx_te)), dtype=np.float32)

    oof_cb = np.zeros((len(SEEDS_3), len(idx_tr)), dtype=np.float32)
    vc_cb_f = np.zeros((len(SEEDS_3), len(folds), len(idx_vc)), dtype=np.float32)
    te_cb_f = np.zeros((len(SEEDS_3), len(folds), len(idx_te)), dtype=np.float32)

    X_base = np.hstack([P_cyc5, bio44, chem18]) if use_cycpept else np.hstack([bio44, chem18])

    for k, (tr, va) in enumerate(folds):
        assert len(set(cid_tr[tr]).intersection(set(cid_tr[va]))) == 0
        ASSERTIONS += 1
        in_folds = list(StratifiedGroupKFold(n_splits=4).split(tr, y_tr[tr], cid_tr[tr]))

        if use_cycpept:
            svd = TruncatedSVD(n_components=16, random_state=42 + k)
            Ztr = svd.fit_transform(Z_cyc192[idx_tr[tr]])
            Zva = svd.transform(Z_cyc192[idx_tr[va]])
            Zvc = svd.transform(Z_cyc192[idx_vc])
            Zte = svd.transform(Z_cyc192[idx_te])
            Xtr_f = np.hstack([X_base[idx_tr[tr]], Ztr])
            Xva_f = np.hstack([X_base[idx_tr[va]], Zva])
            Xvc_f = np.hstack([X_base[idx_vc], Zvc])
            Xte_f = np.hstack([X_base[idx_te], Zte])
        else:
            Xtr_f = X_base[idx_tr[tr]]
            Xva_f = X_base[idx_tr[va]]
            Xvc_f = X_base[idx_vc]
            Xte_f = X_base[idx_te]

        best_c, best_a = 0.05, -1.0
        for c_val in (0.005, 0.02, 0.05, 0.1, 0.5):
            in_o = np.zeros(len(tr), dtype=np.float64)
            for itr, iva in in_folds:
                if use_cycpept:
                    svd_i = TruncatedSVD(n_components=16, random_state=42)
                    Zit = svd_i.fit_transform(Z_cyc192[idx_tr[tr[itr]]])
                    Ziv = svd_i.transform(Z_cyc192[idx_tr[tr[iva]]])
                    Xit_raw = np.hstack([X_base[idx_tr[tr[itr]]], Zit])
                    Xiv_raw = np.hstack([X_base[idx_tr[tr[iva]]], Ziv])
                else:
                    Xit_raw = X_base[idx_tr[tr[itr]]]
                    Xiv_raw = X_base[idx_tr[tr[iva]]]
                sc = StandardScaler()
                Xit = sc.fit_transform(Xit_raw)
                Xiv = sc.transform(Xiv_raw)
                clf = LogisticRegression(C=c_val, class_weight="balanced", max_iter=1000).fit(Xit, y_tr[tr[itr]])
                in_o[iva] = clf.decision_function(Xiv)
            a = roc_auc_score(y_tr[tr], in_o)
            if a > best_a:
                best_a, best_c = a, c_val

        sc = StandardScaler()
        Xtr_s = sc.fit_transform(Xtr_f)
        clf = LogisticRegression(C=best_c, class_weight="balanced", max_iter=1000).fit(Xtr_s, y_tr[tr])
        dtr = clf.decision_function(Xtr_s)
        m, s = float(np.mean(dtr)), float(np.std(dtr) + 1e-8)
        oof_lr[va] = (clf.decision_function(sc.transform(Xva_f)) - m) / s
        vc_lr_f[k] = (clf.decision_function(sc.transform(Xvc_f)) - m) / s
        te_lr_f[k] = (clf.decision_function(sc.transform(Xte_f)) - m) / s

        pos_w = float(np.sum(y_tr[tr] == 0) / max(np.sum(y_tr[tr] == 1), 1))
        for si, sd in enumerate(SEEDS_3):
            cb = CatBoostClassifier(
                iterations=350, depth=4, learning_rate=0.03, l2_leaf_reg=8.0,
                scale_pos_weight=pos_w, random_seed=sd + k * 23, verbose=0, allow_writing_files=False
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
    print(f"  [{label}] LR OOF={roc_auc_score(y_tr, oof_lr):.4f} | CB OOF={roc_auc_score(y_tr, oof_cb.mean(axis=0)):.4f} | Blend OOF={roc_auc_score(y_tr, oof):.4f}", flush=True)
    return oof, vc, te


def fit_nested_lofo_convex_stack(raw_tr, raw_vc, raw_te, y_tr, folds, view_names, l2_reg=0.12, w_min=0.0, w_max=0.35):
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
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()

    print("=== OPTION C: EXTERNAL BIOPHYSICAL TRANSFER LEARNING (CycPeptMPDB log P_app + APD3 HARD NEGATIVES) ===", flush=True)
    verify_locked_baselines_intact()
    print(f"  [Lock Check] Verified {ASSERTIONS} cryptographic SHA-256 baseline locks intact (Gate A/C/M9/M10).", flush=True)

    # Load frozen Gate A splits + ESM-2 + Stage B + Option B + Option C caches
    data = np.load(CACHE_DIR / "stageB_features_all33.npz", allow_pickle=True)
    preds_npz = np.load(RES_DIR / "stageB_frozen_deployment_preds.npz", allow_pickle=True)
    optB_preds = np.load(RES_DIR / "stageB_optionB_preds.npz", allow_pickle=True)
    cyc_npz = np.load(CACHE_DIR / "stageB_optionC_cycpeptmpdb.npz", allow_pickle=True)
    apd_npz = np.load(CACHE_DIR / "stageB_optionC_apd3_esm2_stations.npz", allow_pickle=True)

    partitions = data["partition"]
    idx_tr = np.where(partitions == "train_cv")[0]
    idx_vc = np.where(partitions == "val_cal")[0]
    idx_te = np.where(partitions == "test_holdout")[0]
    assert (len(idx_tr), len(idx_vc), len(idx_te)) == (557, 57, 130)

    y_tr, cid_tr = data["label"][idx_tr].astype(int), data["cluster_id"][idx_tr]
    y_vc, cid_vc = data["label"][idx_vc].astype(int), data["cluster_id"][idx_vc]
    y_te, cid_te = data["label"][idx_te].astype(int), data["cluster_id"][idx_te]
    len_te = data["length"][idx_te].astype(np.float64)

    # Exact Gate C <40% homology subgroup mask with row-order & count assertions
    train_csv = pd.read_csv(SPLIT_DIR / "train_cv.csv")
    val_csv = pd.read_csv(SPLIT_DIR / "val_cal.csv")
    test_csv = pd.read_csv(SPLIT_DIR / "test_holdout.csv")
    assert np.array_equal(test_csv["canonical_seq"].values, data["canonical_seq"][idx_te])
    ASSERTIONS += 1

    dev_seqs = train_csv["canonical_seq"].tolist() + val_csv["canonical_seq"].tolist()
    te_seqs = test_csv["canonical_seq"].tolist()
    d_mat = rf_process.cdist(te_seqs, dev_seqs, scorer=Levenshtein.distance, workers=-1, dtype=np.uint16)
    l_te_arr = np.array([len(s) for s in te_seqs], dtype=np.float64)[:, None]
    l_dev_arr = np.array([len(s) for s in dev_seqs], dtype=np.float64)[None, :]
    max_dev_id = (1.0 - d_mat.astype(np.float64) / np.maximum(l_te_arr, l_dev_arr)).max(axis=1)
    lt40_mask = max_dev_id < 0.40
    assert int(np.sum(lt40_mask)) == 79 and int(np.sum(y_te[lt40_mask] == 1)) == 30
    ASSERTIONS += 2

    motif_names = [str(x) for x in data["motif_names"].tolist()]
    motifs_df = pd.DataFrame(data["motifs_matrix"], columns=motif_names)
    cys2_mask = motifs_df["Cys_ge2_Flag"].values[idx_te] >= 0.5
    neutral_acidic_pos_mask = (y_te == 1) & (motifs_df["Net_Charge_pH74"].values[idx_te] <= 1.0)
    hard_neg_mask = (y_te == 0) & ((motifs_df["Net_Charge_pH74"].values[idx_te] >= 3.0) | cys2_mask)

    esm_mean = data["esm_mean_all33"].astype(np.float32)
    bio44 = data["bio44_intensive"].astype(np.float32)
    chem18 = data["chem18"].astype(np.float32)
    len_tr = data["length"][idx_tr].astype(np.int32)
    tr_seqs_list = [str(s) for s in data["canonical_seq"][idx_tr].tolist()]

    apd_stations = apd_npz["esm2_stations"].astype(np.float32)
    apd_seqs_list = [str(s) for s in apd_npz["apd_seqs"].tolist()]
    apd_lens = apd_npz["apd_lengths"].astype(np.int32)

    # Precompute exact [N_apd, 557] global ID & partial_ratio matrices once for strictly fold-local symmetric purging
    d_apd_tr = rf_process.cdist(apd_seqs_list, tr_seqs_list, scorer=Levenshtein.distance, workers=-1, dtype=np.uint16)
    l_a_arr = np.array([len(s) for s in apd_seqs_list], dtype=np.float64)[:, None]
    l_t_arr = np.array([len(s) for s in tr_seqs_list], dtype=np.float64)[None, :]
    G_apd_tr = 1.0 - d_apd_tr.astype(np.float64) / np.maximum(l_a_arr, l_t_arr)
    L_apd_tr = rf_process.cdist(apd_seqs_list, tr_seqs_list, scorer=fuzz.partial_ratio, workers=-1)

    sgkf = StratifiedGroupKFold(n_splits=5)
    folds = list(sgkf.split(idx_tr, y_tr, cid_tr))

    # -------------------------------------------------------------------------
    # Reference locked M8 & M9 probabilities for exact paired bootstrap
    # -------------------------------------------------------------------------
    oof_st1, vc_st1, te_st1 = fit_fixed_layers_consensus(esm_mean, [5, 6, 7], idx_tr, idx_vc, idx_te, y_tr, cid_tr, folds)
    oof_st3, vc_st3, te_st3 = fit_fixed_layers_consensus(esm_mean, [23, 24, 27, 31], idx_tr, idx_vc, idx_te, y_tr, cid_tr, folds)

    # Strictly scale-consistent frozen Stage B views (f_val_cal == f_test!)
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

    # Option B orthogonal pLM views (strictly scale-consistent prob_to_logit)
    oof_pt5 = prob_to_logit(optB_preds["oof_prob_B1_ProtT5_MultiStation"])
    vc_pt5 = prob_to_logit(optB_preds["vc_prob_B1_ProtT5_MultiStation"])
    te_pt5 = prob_to_logit(optB_preds["te_prob_B1_ProtT5_MultiStation"])

    oof_esmc36 = prob_to_logit(optB_preds["oof_prob_B2_ESMC600M_LastLayer_L36"])
    vc_esmc36 = prob_to_logit(optB_preds["vc_prob_B2_ESMC600M_LastLayer_L36"])
    te_esmc36 = prob_to_logit(optB_preds["te_prob_B2_ESMC600M_LastLayer_L36"])

    p_te_m8 = preds_npz["te_prob_M8_GrandMultimodal"]
    pred_te_m8 = (p_te_m8 >= 0.395).astype(int)
    assert abs(float(roc_auc_score(y_te, p_te_m8)) - 0.7465) < 1e-4, "Locked M8 AUROC parity failed!"
    assert abs(float(f1_score(y_te, pred_te_m8)) - 0.6327) < 1e-4, "Locked M8 F1 parity failed!"
    ASSERTIONS += 2

    # Exact locked M9 reproduction for paired bootstrap
    p_te_m9 = optB_preds["te_prob_M9_Locked_Ref_Check"]
    p_oof_m9 = optB_preds["oof_prob_M9_Locked_Ref_Check"]
    th_m9 = max(np.linspace(0.25, 0.75, 101), key=lambda th: f1_score(y_tr, (p_oof_m9 >= th).astype(int)))
    pred_te_m9 = (p_te_m9 >= th_m9).astype(int)
    assert abs(float(roc_auc_score(y_te, p_te_m9)) - 0.7601) < 1e-4
    assert abs(float(f1_score(y_te, pred_te_m9)) - 0.6667) < 1e-4
    ASSERTIONS += 2

    # -------------------------------------------------------------------------
    # C1: CycPeptMPDB Continuous log P_app Transfer + Matched Bio44+Chem18 Control (F03)
    # -------------------------------------------------------------------------
    P_cyc5, Z_cyc192, oracle_cv_meta = train_cycpeptmpdb_oracle_and_transfer(cyc_npz)
    zs_logpapp = P_cyc5[:, :3].mean(axis=1)
    oof_c1a = zs_logpapp[idx_tr]
    vc_c1a = zs_logpapp[idx_vc]
    te_c1a = zs_logpapp[idx_te]
    print(f"  [C1a_CycPept_ZeroShot_LogPapp] Zero-shot AUROC: OOF={roc_auc_score(y_tr, oof_c1a):.4f} | Test={roc_auc_score(y_te, te_c1a):.4f}", flush=True)

    oof_c1b_ctrl, vc_c1b_ctrl, te_c1b_ctrl = fit_c1b_transfer_probe(
        P_cyc5, Z_cyc192, bio44, chem18, idx_tr, idx_vc, idx_te, y_tr, cid_tr, folds,
        use_cycpept=False, label="C1b_Control_Bio44_Chem18_Only"
    )
    oof_c1b, vc_c1b, te_c1b = fit_c1b_transfer_probe(
        P_cyc5, Z_cyc192, bio44, chem18, idx_tr, idx_vc, idx_te, y_tr, cid_tr, folds,
        use_cycpept=True, label="C1b_CycPept_Transfer_BioChem"
    )

    # -------------------------------------------------------------------------
    # C2: Fold-Symmetric APD3 Hard-Negative Contrast Filter & Soft-Weighted ESM-2 Multi-Station (F01)
    # -------------------------------------------------------------------------
    print("  [C2a] Fitting Fold-Symmetric APD3 Lytic-AMP Contrast Filter...", flush=True)
    oof_c2a, vc_c2a, te_c2a = fit_apd3_lytic_contrast_filter(
        esm_mean, apd_stations, apd_lens, G_apd_tr, L_apd_tr, idx_tr, idx_vc, idx_te, y_tr, cid_tr, len_tr, folds
    )

    print("  [C2b] Fitting Fold-Symmetric Inner-CV-Tuned Soft-APD3 Augmented ESM-2 Stations (St1 & St3)...", flush=True)
    oof_c2b_st1, vc_c2b_st1, te_c2b_st1, lam_st1 = fit_apd3_soft_augmented_station(
        esm_mean, apd_stations, apd_lens, G_apd_tr, L_apd_tr, [(0, 5), (1, 6), (2, 7)],
        idx_tr, idx_vc, idx_te, y_tr, cid_tr, len_tr, folds, "C2b_St1_SoftAPD3"
    )
    oof_c2b_st3, vc_c2b_st3, te_c2b_st3, lam_st3 = fit_apd3_soft_augmented_station(
        esm_mean, apd_stations, apd_lens, G_apd_tr, L_apd_tr, [(3, 23), (4, 24), (5, 27), (6, 31)],
        idx_tr, idx_vc, idx_te, y_tr, cid_tr, len_tr, folds, "C2b_St3_SoftAPD3"
    )
    oof_c2b = 0.5 * oof_c2b_st1 + 0.5 * oof_c2b_st3
    vc_c2b = 0.5 * vc_c2b_st1 + 0.5 * vc_c2b_st3
    te_c2b = 0.5 * te_c2b_st1 + 0.5 * te_c2b_st3

    # -------------------------------------------------------------------------
    # C3 & M12: Strictly Scale-Consistent Nested LOFO Convex Meta-Stacks
    # -------------------------------------------------------------------------
    c3_names = ["C1b_CycPept_Transfer_BioChem", "C2a_APD3_LyticContrast", "C2b_St1_SoftAPD3", "C2b_St3_SoftAPD3"]
    oof_c3, vc_c3, te_c3, w_c3 = fit_nested_lofo_convex_stack(
        np.vstack([oof_c1b, oof_c2a, oof_c2b_st1, oof_c2b_st3]).T,
        np.vstack([vc_c1b, vc_c2a, vc_c2b_st1, vc_c2b_st3]).T,
        np.vstack([te_c1b, te_c2a, te_c2b_st1, te_c2b_st3]).T,
        y_tr, folds, c3_names, l2_reg=0.10, w_min=0.0, w_max=0.50
    )

    m12a_names = [
        "ESM2_Station1", "ESM2_Station3", "M6_TopKSAE_Peak", "M3_2DChemEnsemble", "M2_EdgeMPNN_Mean", "M7_UnifiedLoRA",
        "C1b_CycPept_Transfer_BioChem", "C2a_APD3_LyticContrast", "C2b_ESM2_SoftAPD3"
    ]
    oof_m12a, vc_m12a, te_m12a, w_m12a = fit_nested_lofo_convex_stack(
        np.vstack([oof_st1, oof_st3, oof_m6, oof_m3, oof_m2, oof_m7, oof_c1b, oof_c2a, oof_c2b]).T,
        np.vstack([vc_st1, vc_st3, vc_m6, vc_m3, vc_m2, vc_m7, vc_c1b, vc_c2a, vc_c2b]).T,
        np.vstack([te_st1, te_st3, te_m6, te_m3, te_m2, te_m7, te_c1b, te_c2a, te_c2b]).T,
        y_tr, folds, m12a_names, l2_reg=0.12, w_min=0.0, w_max=0.35
    )

    m12b_names = [
        "C2b_St1_SoftAPD3", "C2b_St3_SoftAPD3", "M6_TopKSAE_Peak", "C1b_CycPept_Transfer_BioChem",
        "C2a_APD3_LyticContrast", "M3_2DChemEnsemble", "M2_EdgeMPNN_Mean", "M7_UnifiedLoRA"
    ]
    oof_m12b, vc_m12b, te_m12b, w_m12b = fit_nested_lofo_convex_stack(
        np.vstack([oof_c2b_st1, oof_c2b_st3, oof_m6, oof_c1b, oof_c2a, oof_m3, oof_m2, oof_m7]).T,
        np.vstack([vc_c2b_st1, vc_c2b_st3, vc_m6, vc_c1b, vc_c2a, vc_m3, vc_m2, vc_m7]).T,
        np.vstack([te_c2b_st1, te_c2b_st3, te_m6, te_c1b, te_c2a, te_m3, te_m2, te_m7]).T,
        y_tr, folds, m12b_names, l2_reg=0.12, w_min=0.0, w_max=0.35
    )

    m12c_names = [
        "C2b_St1_SoftAPD3", "C2b_St3_SoftAPD3", "B1_ProtT5_MultiStation", "B2_ESMC600M_LastLayer_L36",
        "M6_TopKSAE_Peak", "C1b_CycPept_Transfer_BioChem", "C2a_APD3_LyticContrast", "M3_2DChemEnsemble", "M2_EdgeMPNN_Mean"
    ]
    oof_m12c, vc_m12c, te_m12c, w_m12c = fit_nested_lofo_convex_stack(
        np.vstack([oof_c2b_st1, oof_c2b_st3, oof_pt5, oof_esmc36, oof_m6, oof_c1b, oof_c2a, oof_m3, oof_m2]).T,
        np.vstack([vc_c2b_st1, vc_c2b_st3, vc_pt5, vc_esmc36, vc_m6, vc_c1b, vc_c2a, vc_m3, vc_m2]).T,
        np.vstack([te_c2b_st1, te_c2b_st3, te_pt5, te_esmc36, te_m6, te_c1b, te_c2a, te_m3, te_m2]).T,
        y_tr, folds, m12c_names, l2_reg=0.12, w_min=0.0, w_max=0.35
    )

    # -------------------------------------------------------------------------
    # Unified Evaluation (Platt, Thresholds, Exact Val_Cal Conformal, Paired CIs)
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

        th_cal, best_f = 0.5, -1.0
        for th in np.linspace(0.25, 0.75, 101):
            f = f1_score(y_tr, (p_oof >= th).astype(int))
            if f > best_f:
                best_f, th_cal = f, float(th)

        pred_cal = (p_te >= th_cal).astype(int)
        pred_050 = (p_te >= 0.50).astype(int)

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
        vs_m8 = paired_bootstrap_delta(y_te, p_te, p_te_m8, pred_cal, pred_te_m8, cid_te)
        vs_m9 = paired_bootstrap_delta(y_te, p_te, p_te_m9, pred_cal, pred_te_m9, cid_te)

        r_len = float(np.corrcoef(prob_to_logit(p_te), len_te)[0, 1]) if np.std(p_te) > 1e-8 else 0.0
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
                    "neutral_acidic_pos_n": int(np.sum(neutral_acidic_pos_mask)),
                    "neutral_acidic_pos_recall": round(float(np.mean(pred_cal[neutral_acidic_pos_mask] == 1)), 4),
                    "cys2_n": int(np.sum(cys2_mask)),
                    "cys2_pos": int(np.sum(y_te[cys2_mask] == 1)),
                    "cys2_auroc": round(float(roc_auc_score(y_te[cys2_mask], p_te[cys2_mask])), 4),
                    "hard_neg_n": int(np.sum(hard_neg_mask)),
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
            f"| HNeg={out['test_holdout']['subgroups']['hard_neg_spec_cal']*100:.1f}% | NeutRec={out['test_holdout']['subgroups']['neutral_acidic_pos_recall']*100:.1f}% "
            f"| SingF1={sing_f1:.4f} ({np.mean(is_sing)*100:.1f}%, Cov={mond_cov*100:.1f}%)",
            flush=True,
        )
        return out

    tracks = {}
    tracks["C1a_CycPept_ZeroShot_LogPapp"] = eval_track(oof_c1a, vc_c1a, te_c1a, "C1a_CycPept_ZeroShot_LogPapp")
    tracks["C1b_Control_Bio44_Chem18_Only"] = eval_track(oof_c1b_ctrl, vc_c1b_ctrl, te_c1b_ctrl, "C1b_Control_Bio44_Chem18_Only")
    tracks["C1b_CycPept_Transfer_BioChem"] = eval_track(oof_c1b, vc_c1b, te_c1b, "C1b_CycPept_Transfer_BioChem")
    tracks["C2a_APD3_LyticContrast_Filter"] = eval_track(oof_c2a, vc_c2a, te_c2a, "C2a_APD3_LyticContrast_Filter")
    tracks["C2b_ESM2_MultiStation_SoftAPD3"] = eval_track(oof_c2b, vc_c2b, te_c2b, "C2b_ESM2_MultiStation_SoftAPD3")
    tracks["C3_DualTransfer_Only"] = eval_track(oof_c3, vc_c3, te_c3, "C3_DualTransfer_Only")
    tracks["M12a_OptionC_Additive_GrandStack"] = eval_track(oof_m12a, vc_m12a, te_m12a, "M12a_OptionC_Additive_GrandStack")
    tracks["M12b_OptionC_Replaced_GrandStack"] = eval_track(oof_m12b, vc_m12b, te_m12b, "M12b_OptionC_Replaced_GrandStack")
    tracks["M12c_OptionC_TriPLM_DualTransfer"] = eval_track(oof_m12c, vc_m12c, te_m12c, "M12c_OptionC_TriPLM_DualTransfer")

    # Direct causal paired ablation: C1b_CycPept_Transfer_BioChem vs exact matched C1b_Control_Bio44_Chem18_Only (F03)
    p_te_c1b = saved_probs["te_prob_C1b_CycPept_Transfer_BioChem"]
    p_te_ctrl = saved_probs["te_prob_C1b_Control_Bio44_Chem18_Only"]
    pred_c1b = (p_te_c1b >= tracks["C1b_CycPept_Transfer_BioChem"]["train_cv_oof"]["th_cal"]).astype(int)
    pred_ctrl = (p_te_ctrl >= tracks["C1b_Control_Bio44_Chem18_Only"]["train_cv_oof"]["th_cal"]).astype(int)
    c1b_vs_ctrl = paired_bootstrap_delta(y_te, p_te_c1b, p_te_ctrl, pred_c1b, pred_ctrl, cid_te)
    print(
        f"  [F03 Ablation] C1b vs Matched Bio44+Chem18 Control: "
        f"dAUROC={c1b_vs_ctrl['delta_auroc']:+.4f} (p_strat={c1b_vs_ctrl['delta_auroc_p_strat']:.4f}, p_clust={c1b_vs_ctrl['delta_auroc_p_cluster']:.4f}) | "
        f"dF1={c1b_vs_ctrl['delta_f1']:+.4f} (p_strat={c1b_vs_ctrl['delta_f1_p_strat']:.4f}, p_clust={c1b_vs_ctrl['delta_f1_p_cluster']:.4f})",
        flush=True,
    )

    verify_locked_baselines_intact()
    peak_vram_gb = round(float(torch.cuda.max_memory_allocated() / (1024 ** 3)), 4) if DEVICE.type == "cuda" else 0.0

    payload = {
        "study_status": "exploratory_post_gateC_transfer_ablation",
        "option": "Option C: External Biophysical Transfer Learning (CycPeptMPDB log P_app + Fold-Symmetric APD3 Hard Negatives)",
        "runtime_assertions_verified": ASSERTIONS,
        "peak_cuda_vram_gb": peak_vram_gb,
        "elapsed_sec": round(time.time() - t0, 1),
        "cycpeptmpdb_oracle_scaffold_cv": oracle_cv_meta,
        "c1b_vs_matched_biochem_control_paired": c1b_vs_ctrl,
        "apd3_soft_augmentation_mean_lambda": {"Station1_L6_L8": lam_st1, "Station3_L24_L32": lam_st3},
        "lofo_stack_mean_weights": {
            "C3_DualTransfer_Only": w_c3,
            "M12a_OptionC_Additive_GrandStack": w_m12a,
            "M12b_OptionC_Replaced_GrandStack": w_m12b,
            "M12c_OptionC_TriPLM_DualTransfer": w_m12c,
        },
        "methodological_notes": {
            "train_cv_oof_calibration_note": (
                "Train_CV OOF Brier/ECE/F1 are post-Platt/post-threshold diagnostics on Train_CV, "
                "and Level-1 LOFO stacking has standard second-order OOF coupling; Val_Cal and Test_Holdout remain 100% out-of-sample."
            ),
            "conformal_exchangeability_note": (
                "All Option C stacks (C3, M12a, M12b, M12c) use strictly identical Platt-calibrated probability logits "
                "across Train_CV/Val_Cal/Test_Holdout for all frozen Stage B / Option B views (f_val_cal == f_test)."
            ),
            "locked_champions_reference": {
                "M9_Test_AUROC": 0.7601, "M9_Test_F1": 0.6667, "M9_Test_MCC": 0.4778, "M9_HNeg_Spec": 0.6111,
                "M10_Conformal_Singleton_F1": 0.8302, "M10_Mondrian_Cov": 0.9308,
                "Station3_Test_AUROC": 0.7727,
            },
        },
        "tracks": tracks,
    }
    out_json = RES_DIR / "stageB_optionC_biophysical_transfer_results.json"
    out_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    np.savez_compressed(RES_DIR / "stageB_optionC_preds.npz", **saved_probs)
    print(f"=== OPTION C COMPLETE in {payload['elapsed_sec']}s | Assertions={ASSERTIONS} | VRAM={peak_vram_gb} GB | Saved {out_json} ===", flush=True)


if __name__ == "__main__":
    main()
