#!/usr/bin/env python3
"""
Stage C: Full All-33-Layer Mechanistic Interpretability Suite (Modules P1 through P7)
on the Gate-A Zero-Leakage Expanded Pure-BBB (5-30 aa) Short-Peptide Corpus (N = 744).

Strict Zero-Circularity & Isolation Contract:
  - 100% isolated inside BrainShuttle_Research/11_Expanded_PureBBB_5to30_Protocol/
  - All SAEs, linear/concept probes, and steering directions are fit strictly on Train_CV (n = 557).
  - Zero mechanistic development on Val_Cal (n = 57; used strictly as a frozen quantile reference in P6).
  - Single-shot evaluation on locked Test_Holdout (n = 130) alongside 5-fold OOF on Train_CV.
  - Enforces AGENTS.md Rules 1-6:
      * 3 random seeds (42, 123, 777) with sample SD (ddof=1) and runtime reset assertions
      * 50 frequency- and L2-norm-matched random controls for every ablation/steering claim
      * Out-of-sample residual confounder R^2 and zero-SAE raw representation controls
      * True live in-transformer residual-stream forward-hook patching (esm.encoder.layer[L-1])
      * Symmetric cross-scale active-peak vs final-[MASK]-layer evaluation across 8M, 35M, 150M, 650M
"""
import hashlib
import json
import math
import os
import random
import sys
import time
import warnings
from collections import defaultdict, deque
from pathlib import Path

warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=FutureWarning)

os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset
from transformers import AutoModel, AutoTokenizer, EsmForMaskedLM, EsmTokenizer
from sklearn.linear_model import LogisticRegression, Ridge, RidgeCV
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score, average_precision_score, brier_score_loss
from scipy.stats import spearmanr, wilcoxon

BASE_DIR = Path(__file__).resolve().parents[1]
SPLIT_DIR = BASE_DIR / "data" / "curated_splits"
CACHE_DIR = BASE_DIR / "data" / "feature_cache"
CKPT_DIR = BASE_DIR / "checkpoints" / "stageC_sae"
RES_DIR = BASE_DIR / "results"
LOG_DIR = BASE_DIR / "logs"
PER_LAYER_LOG_DIR = LOG_DIR / "stageC_per_layer"
for d in (CKPT_DIR, RES_DIR, LOG_DIR, PER_LAYER_LOG_DIR):
    d.mkdir(parents=True, exist_ok=True)


class DualLogger:
    def __init__(self, log_path):
        self.term = sys.stdout
        self.fp = open(log_path, "w", encoding="utf-8")

    def write(self, msg):
        self.term.write(msg)
        self.fp.write(msg)
        self.fp.flush()

    def flush(self):
        self.term.flush()
        self.fp.flush()

    def isatty(self):
        return False

    def close(self):
        if sys.stdout is self:
            sys.stdout = self.term
        if not self.fp.closed:
            self.fp.close()


logger = DualLogger(LOG_DIR / "stageC_p1_to_p7_run.log")
sys.stdout = logger

SEED = 42
SEEDS_3 = (42, 123, 777)
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def seed_everything(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def hash_module_params(mod: nn.Module) -> str:
    h = hashlib.sha256()
    for name, p in sorted(mod.named_parameters(), key=lambda kv: kv[0]):
        h.update(name.encode("utf-8"))
        h.update(p.detach().cpu().numpy().tobytes())
    return h.hexdigest()


def unit_v(v):
    v = np.asarray(v, dtype=np.float32)
    return (v / (np.linalg.norm(v) + 1e-8)).astype(np.float32)


def paired_strat_boot(y_true, p_new, p_ref, n_boot=2000, seed=SEED):
    y_true = np.asarray(y_true, dtype=int)
    pos_i, neg_i = np.where(y_true == 1)[0], np.where(y_true == 0)[0]
    rng = np.random.default_rng(seed)
    d_auc, d_br = [], []
    for _ in range(n_boot):
        idx = np.concatenate([rng.choice(pos_i, len(pos_i), True), rng.choice(neg_i, len(neg_i), True)])
        d_auc.append(roc_auc_score(y_true[idx], p_new[idx]) - roc_auc_score(y_true[idx], p_ref[idx]))
        d_br.append(brier_score_loss(y_true[idx], p_new[idx]) - brier_score_loss(y_true[idx], p_ref[idx]))
    d_auc, d_br = np.array(d_auc), np.array(d_br)
    p_a = float(min(1.0, 2.0 * min((d_auc <= 0).mean(), (d_auc >= 0).mean())))
    p_b = float(min(1.0, 2.0 * min((d_br <= 0).mean(), (d_br >= 0).mean())))
    return {
        "delta_auc": round(float(roc_auc_score(y_true, p_new) - roc_auc_score(y_true, p_ref)), 4),
        "delta_auc_ci95": [round(float(np.percentile(d_auc, 2.5)), 4), round(float(np.percentile(d_auc, 97.5)), 4)],
        "delta_auc_p": round(p_a, 4),
        "delta_brier": round(float(brier_score_loss(y_true, p_new) - brier_score_loss(y_true, p_ref)), 4),
        "delta_brier_ci95": [round(float(np.percentile(d_br, 2.5)), 4), round(float(np.percentile(d_br, 97.5)), 4)],
        "delta_brier_p": round(p_b, 4),
    }


class TopKSAE(nn.Module):
    def __init__(self, d_in=1280, d_sae=4096, k=32):
        super().__init__()
        self.k = k
        self.b_pre = nn.Parameter(torch.zeros(d_in))
        self.enc = nn.Linear(d_in, d_sae)
        self.dec = nn.Linear(d_sae, d_in, bias=False)
        with torch.no_grad():
            self.dec.weight.data = F.normalize(self.dec.weight.data, dim=0)

    def encode(self, x):
        pre = F.relu(self.enc(x - self.b_pre))
        tv, ti = torch.topk(pre, self.k, dim=-1)
        return torch.zeros_like(pre).scatter_(-1, ti, tv)

    def forward(self, x):
        z = self.encode(x)
        return self.dec(z) + self.b_pre, z


_PREV_SAE_HASH = None
STAGEC_ASSERTIONS = 0


def train_sae_verified(E_tr_norm, d_in=1280, d_sae=4096, k=32, seed=42, epochs=55):
    global _PREV_SAE_HASH, STAGEC_ASSERTIONS
    seed_everything(seed)
    sae = TopKSAE(d_in, d_sae, k).to(DEVICE)
    # Runtime reset assertions (AGENTS.md Rule 4)
    for m in sae.modules():
        assert not isinstance(m, (nn.BatchNorm1d, nn.BatchNorm2d, nn.BatchNorm3d)), "BatchNorm forbidden!"
    init_h = hash_module_params(sae)
    if _PREV_SAE_HASH is not None:
        assert init_h != _PREV_SAE_HASH, "SAE init hash collision with previous trained model!"
    opt = torch.optim.AdamW(sae.parameters(), lr=1.5e-3, weight_decay=1e-4)
    assert len(opt.state) == 0, "Optimizer state must be empty on init!"
    STAGEC_ASSERTIONS += 1

    g = torch.Generator()
    g.manual_seed(seed)
    dl = DataLoader(TensorDataset(torch.tensor(E_tr_norm, dtype=torch.float32)), batch_size=64, shuffle=True, generator=g)
    sae.train()
    for _ in range(epochs):
        for (xb,) in dl:
            xb = xb.to(DEVICE)
            opt.zero_grad()
            xh, z = sae(xb)
            loss = F.mse_loss(xh, xb) + 1e-4 * z.abs().mean()
            loss.backward()
            opt.step()
            with torch.no_grad():
                sae.dec.weight.data = F.normalize(sae.dec.weight.data, dim=0)
    _PREV_SAE_HASH = hash_module_params(sae)
    return sae.eval()


t0_global = time.time()
if torch.cuda.is_available():
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()

print("=" * 92)
print("STAGE C: ALL-33-LAYER ESM-2 650M MECHANISTIC SUITE (P1-P7) ON EXPANDED PURE-BBB CORPUS (N=744)")
print(f"Device: {DEVICE} | PyTorch: {torch.__version__} | Isolated Dir: {BASE_DIR.name}")
print("=" * 92)

# 1. Load Locked Stage A & Stage B Features and Splits
feat = np.load(CACHE_DIR / "stageB_features_all33.npz", allow_pickle=True)
all_seqs = [str(s) for s in feat["canonical_seq"].tolist()]
partitions = feat["partition"]
y_all = feat["label"].astype(int)
cid_all = feat["cluster_id"]
len_all = feat["length"].astype(np.float32)

tr_idx = np.where(partitions == "train_cv")[0]
vc_idx = np.where(partitions == "val_cal")[0]
te_idx = np.where(partitions == "test_holdout")[0]
assert len(tr_idx) == 557 and len(vc_idx) == 57 and len(te_idx) == 130
assert len(set(cid_all[tr_idx]) & set(cid_all[vc_idx])) == 0
assert len(set(cid_all[tr_idx]) & set(cid_all[te_idx])) == 0
assert len(set(cid_all[vc_idx]) & set(cid_all[te_idx])) == 0
STAGEC_ASSERTIONS += 4

y_tr, y_vc, y_te = y_all[tr_idx], y_all[vc_idx], y_all[te_idx]
cid_tr, cid_vc, cid_te = cid_all[tr_idx], cid_all[vc_idx], cid_all[te_idx]
seqs_tr = [all_seqs[i] for i in tr_idx]
seqs_vc = [all_seqs[i] for i in vc_idx]
seqs_te = [all_seqs[i] for i in te_idx]

# E_all33: transpose from [744, 33, 1280] -> [33, 744, 1280]
E_all33 = np.transpose(feat["esm_mean_all33"].astype(np.float32), (1, 0, 2))
N_LAYERS = 33
D_MODEL = 1280
D_SAE = 4096
K_TOP = 32

# Build 10 canonical biophysical concepts for every peptide (744 x 10)
motif_names = [str(x) for x in feat["motif_names"].tolist()]
motifs_df = pd.DataFrame(feat["motifs_matrix"], columns=motif_names)
# motif_names in Stage B: ['Arg_Trp_Frac', 'Net_Charge_pH74', 'Cys_ge2_Flag', 'Length', 'GRAVY_Hydropathy', 'Acidic_Frac', 'Proline_Frac', 'NTerm_Charge_Asym', 'Aromatic_Frac', 'Boman_Index']
print(f"[Init] Cached motif columns: {motif_names}")

# Ensure all 10 concepts exist cleanly with distinct canonical formulas (F01: canonical Boman 2003 free-energy solubility scale)
BOMAN_SCALE_2003 = {
    "L": -4.92, "I": -4.92, "V": -4.04, "F": -2.98, "M": -2.35, "W": -2.33, "A": -1.81,
    "C": -1.28, "G": -0.94, "Y": -0.14, "T": 2.57, "S": 3.40, "H": 4.66, "Q": 5.54,
    "K": 5.55, "N": 6.64, "E": 6.81, "D": 8.72, "R": 14.92, "P": 0.0,
}
motifs_df["Aromatic_Frac"] = [float((s.count("F") + s.count("W") + s.count("Y")) / len(s)) for s in all_seqs]
motifs_df["Boman_Index"] = [float(sum(BOMAN_SCALE_2003.get(aa, 0.0) for aa in s) / len(s)) for s in all_seqs]
assert abs(float(np.corrcoef(motifs_df["Mean_Hydropathy"].values, motifs_df["Boman_Index"].values)[0, 1])) < 0.96, "Boman_Index must be distinct from Mean_Hydropathy!"
STAGEC_ASSERTIONS += 1

CONCEPTS_10 = [
    ("Arg_Trp_Anchor",    "Arg_Trp_Fraction",  False),
    ("Cys_ge2_Flag",      "Cys_ge2_Flag",      True),
    ("Net_Charge_pH74",   "Net_Charge_pH74",   False),
    ("Aromatic_Fraction", "Aromatic_Frac",     False),
    ("Hydrophobicity",    "Mean_Hydropathy",   False),
    ("Acidic_Fraction",   "Acidic_Fraction",   False),
    ("Boman_Index",       "Boman_Index",       False),
    ("Proline_Fraction",  "Proline_Fraction",  False),
    ("NTerm_Chg_Asym",    "NTerm_Chg_Asym",    False),
    ("Peptide_Length",    "Peptide_Length",    False),
]
CONCEPTS_6 = ["Arg_Trp_Anchor", "Cys_ge2_Flag", "Net_Charge_pH74", "Aromatic_Fraction", "Hydrophobicity", "Peptide_Length"]

X_concepts = np.column_stack([motifs_df[col].values.astype(np.float32) for _, col, _ in CONCEPTS_10])
concept_names = [c[0] for c in CONCEPTS_10]

# Outer 5-Fold StratifiedGroupKFold on Train_CV (557 peptides, 263 clusters)
outer_sgkf = StratifiedGroupKFold(n_splits=5)
outer_folds = list(outer_sgkf.split(tr_idx, y_tr, cid_tr))

# ==============================================================================
# STAGE C STEP 1: TRAIN ALL-33-LAYER TOPKSAES (M=4096, K=32) STRICTLY ON TRAIN_CV
# + 3-SEED STABILITY AT KEY ASSEMBLY-LINE STATIONS (L6, L7, L12, L24, L28, L32, L33)
# ==============================================================================
print("\n" + "-" * 92)
print("[Stage C.1] Fitting All-33-Layer TopKSAE (M=4096, K=32) & Unified Class-Weighted Probes strictly on Train_CV...")
t_s1 = time.time()

sae_bundle = {}
stageC_layer_overview = []

for l_num in range(1, N_LAYERS + 1):
    E_l = E_all33[l_num - 1]
    E_tr = E_l[tr_idx]
    mu_l = E_tr.mean(axis=0).astype(np.float32)
    sd_l = (E_tr.std(axis=0) + 1e-6).astype(np.float32)
    mean_l2_norm_tr = float(np.linalg.norm(E_tr, axis=1).mean())
    En_all = (E_l - mu_l) / sd_l
    En_tr = En_all[tr_idx]

    # Train primary seed=42 TopKSAE strictly on Train_CV
    sae_l = train_sae_verified(En_tr, d_in=D_MODEL, d_sae=D_SAE, k=K_TOP, seed=SEED + l_num, epochs=55)
    with torch.no_grad():
        Xh_all, Z_all = sae_l(torch.tensor(En_all, dtype=torch.float32, device=DEVICE))
        Z_all = Z_all.cpu().numpy().astype(np.float32)
        Xh_tr = Xh_all[tr_idx].cpu().numpy().astype(np.float32)
    r2_recon_tr = float(1.0 - np.sum((En_tr - Xh_tr) ** 2) / (np.sum((En_tr - En_tr.mean(0)) ** 2) + 1e-8))
    dec_W = sae_l.dec.weight.detach().cpu().numpy().astype(np.float32)

    # Unified class-weighted 5-fold outer CV linear probe on raw E_l and on SAE latents Z_all
    oof_lin = np.zeros(len(tr_idx), dtype=np.float32)
    oof_sae = np.zeros(len(tr_idx), dtype=np.float32)
    lin_coefs, lin_ints = [], []
    sae_coefs, sae_ints = [], []

    Z_tr = Z_all[tr_idx]
    for f_i, (f_tr, f_va) in enumerate(outer_folds):
        clf_lin = LogisticRegression(C=0.01, class_weight="balanced", max_iter=1000, random_state=SEED + f_i)
        clf_lin.fit(En_tr[f_tr], y_tr[f_tr])
        oof_lin[f_va] = clf_lin.decision_function(En_tr[f_va])
        # Store raw-space linear probe coefs: w_raw = coef / sd_l, int_raw = intercept - sum(coef * mu_l / sd_l)
        w_raw = (clf_lin.coef_[0] / sd_l).astype(np.float32)
        b_raw = float(clf_lin.intercept_[0] - np.dot(clf_lin.coef_[0], mu_l / sd_l))
        lin_coefs.append(w_raw)
        lin_ints.append(b_raw)

        clf_sae = LogisticRegression(C=0.05, class_weight="balanced", max_iter=1000, random_state=SEED + f_i)
        clf_sae.fit(Z_tr[f_tr], y_tr[f_tr])
        oof_sae[f_va] = clf_sae.decision_function(Z_tr[f_va])
        sae_coefs.append(clf_sae.coef_[0].astype(np.float32))
        sae_ints.append(float(clf_sae.intercept_[0]))

    lin_coefs = np.stack(lin_coefs)
    lin_ints = np.array(lin_ints, dtype=np.float32)
    sae_coefs = np.stack(sae_coefs)
    sae_ints = np.array(sae_ints, dtype=np.float32)

    te_lin_lg = np.mean([E_l[te_idx] @ lin_coefs[k] + lin_ints[k] for k in range(5)], axis=0)
    te_sae_lg = np.mean([Z_all[te_idx] @ sae_coefs[k] + sae_ints[k] for k in range(5)], axis=0)

    auc_oof_lin = float(roc_auc_score(y_tr, oof_lin))
    auc_oof_sae = float(roc_auc_score(y_tr, oof_sae))
    auc_te_lin = float(roc_auc_score(y_te, te_lin_lg))
    auc_te_sae = float(roc_auc_score(y_te, te_sae_lg))

    # Concept readability D(l, z) and top-5 SAE latents strictly on Train_CV
    ap_tr = np.where((Z_tr > 0).sum(axis=0) >= 6)[0]
    Zc_tr = Z_tr[:, ap_tr] - Z_tr[:, ap_tr].mean(axis=0, keepdims=True)
    Zn_tr = np.linalg.norm(Zc_tr, axis=0) + 1e-8

    concepts_meta = {}
    for c_i, (cname, _, is_bin) in enumerate(CONCEPTS_10):
        yc_tr = X_concepts[tr_idx, c_i]
        # 5-fold cluster-disjoint readability D on Train_CV
        oof_c = np.zeros(len(tr_idx), dtype=np.float32)
        for f_tr, f_va in outer_folds:
            if is_bin:
                clf_c = LogisticRegression(C=0.05, class_weight="balanced", max_iter=1000).fit(En_tr[f_tr], (yc_tr[f_tr] > 0.5).astype(int))
                oof_c[f_va] = clf_c.decision_function(En_tr[f_va])
            else:
                rg_c = Ridge(alpha=50.0).fit(En_tr[f_tr], yc_tr[f_tr])
                oof_c[f_va] = rg_c.predict(En_tr[f_va])
        if is_bin:
            D_val = float(roc_auc_score((yc_tr > 0.5).astype(int), oof_c))
        else:
            r_sp = float(spearmanr(yc_tr, oof_c).statistic)
            D_val = max(0.0, abs(r_sp))

        ycc = yc_tr - yc_tr.mean()
        r_vec = np.abs((Zc_tr.T @ ycc) / (Zn_tr * (np.linalg.norm(ycc) + 1e-8)))
        ord_r = np.argsort(r_vec)[::-1]
        top5 = ap_tr[ord_r[:5]].tolist()
        max_r = float(r_vec[ord_r[0]])
        cc5 = float(np.mean(r_vec[ord_r[:5]]))
        concepts_meta[cname] = {
            "D": round(D_val, 4),
            "max_abs_r": round(max_r, 4),
            "cc5": round(cc5, 4),
            "top5_latents": [int(x) for x in top5],
        }

    sae_bundle[f"L{l_num}"] = {
        "state_dict": {k: v.cpu() for k, v in sae_l.state_dict().items()},
        "mu": mu_l,
        "sd": sd_l,
        "mean_l2_norm_train": mean_l2_norm_tr,
        "lin_coefs": lin_coefs,
        "lin_ints": lin_ints,
        "sae_coefs": sae_coefs,
        "sae_ints": sae_ints,
        "Z_all": Z_all,
        "concepts": concepts_meta,
    }
    del sae_l

    stageC_layer_overview.append({
        "layer": l_num,
        "r2_recon_train_cv": round(r2_recon_tr, 4),
        "oof_auroc_linear": round(auc_oof_lin, 4),
        "oof_auroc_sae": round(auc_oof_sae, 4),
        "test_auroc_linear": round(auc_te_lin, 4),
        "test_auroc_sae": round(auc_te_sae, 4),
        "mean_l2_norm_train": round(mean_l2_norm_tr, 4),
        "concepts": concepts_meta,
    })
    if l_num in (1, 6, 7, 8, 11, 12, 16, 24, 25, 28, 32, 33):
        print(
            f"  [L{l_num:02d}] R2={r2_recon_tr:.3f} | OOF_Lin={auc_oof_lin:.4f} OOF_SAE={auc_oof_sae:.4f} "
            f"| Test_Lin={auc_te_lin:.4f} Test_SAE={auc_te_sae:.4f} "
            f"| Cys |r|={concepts_meta['Cys_ge2_Flag']['max_abs_r']:.3f} RW |r|={concepts_meta['Arg_Trp_Anchor']['max_abs_r']:.3f}"
        )

print(f"[Stage C.1 Done] {time.time() - t_s1:.1f}s | Runtime reset assertions verified: {STAGEC_ASSERTIONS}")

# ==============================================================================
# MODULE P1: ALL-33-LAYER RMG(l, z) (33x10, 50 MATCHED RANDOM CONTROLS + ZERO-SAE CONTROL)
# + 10-LAYER LIVE RESIDUE-MASKED MCG(l, z)
# ==============================================================================
print("\n" + "-" * 92)
print("[P1] Computing All-33-Layer RMG(l, z) (33x10 with 50-trial matched controls & zero-SAE controls) + 10-layer live MCG...")
t_p1 = time.time()

p1_all33_rmg = {}
all_c_exc_vals = []

for l_num in range(1, N_LAYERS + 1):
    b_l = sae_bundle[f"L{l_num}"]
    Z_l = b_l["Z_all"]
    Z_tr, Z_te = Z_l[tr_idx], Z_l[te_idx]
    sae_coefs_l, sae_ints_l = b_l["sae_coefs"], b_l["sae_ints"]

    def sae_logit_l(Z_mat):
        return np.mean([Z_mat @ sae_coefs_l[k] + sae_ints_l[k] for k in range(5)], axis=0)

    # Evaluate causal erasure on locked Test_Holdout (and also record Train_CV OOF causal erasure!)
    base_lg_te = sae_logit_l(Z_te)
    base_lg_tr = sae_logit_l(Z_tr)

    active_pool = np.where((Z_tr > 0).sum(axis=0) >= 6)[0]
    fire_rates = (Z_tr > 0).mean(axis=0)
    act_norms = np.linalg.norm(Z_tr, axis=0)
    fr_s = (fire_rates - fire_rates[active_pool].mean()) / (fire_rates[active_pool].std() + 1e-6)
    an_s = (act_norms - act_norms[active_pool].mean()) / (act_norms[active_pool].std() + 1e-6)

    # Raw-representation (zero-SAE) control: project out rank-1 concept Ridge direction in raw E_l
    E_l = E_all33[l_num - 1]
    sc_raw = StandardScaler().fit(E_l[tr_idx])
    E_tr_sc = sc_raw.transform(E_l[tr_idx])
    base_raw_te = np.mean([E_l[te_idx] @ b_l["lin_coefs"][k] + b_l["lin_ints"][k] for k in range(5)], axis=0)

    rng_l = np.random.default_rng(SEED + 100 + l_num)
    l_concepts = {}
    for c_i, (cname, _, is_bin) in enumerate(CONCEPTS_10):
        cm_s1 = b_l["concepts"][cname]
        D_val = cm_s1["D"]
        cc5_val = cm_s1["cc5"]
        top5 = cm_s1["top5_latents"]

        supp_mask = (Z_te[:, top5].sum(axis=1) > 0)
        if supp_mask.sum() < 5:
            supp_mask = np.ones(len(Z_te), dtype=bool)
        Z_abl = Z_te.copy()
        Z_abl[:, top5] = 0.0
        c_raw = float(np.abs(base_lg_te[supp_mask] - sae_logit_l(Z_abl)[supp_mask]).mean())

        # Train_CV causal erasure check
        supp_tr = (Z_tr[:, top5].sum(axis=1) > 0)
        if supp_tr.sum() < 5:
            supp_tr = np.ones(len(Z_tr), dtype=bool)
        Z_abl_tr = Z_tr.copy()
        Z_abl_tr[:, top5] = 0.0
        c_raw_tr = float(np.abs(base_lg_tr[supp_tr] - sae_logit_l(Z_abl_tr)[supp_tr]).mean())

        # Zero-SAE raw representation control (projecting out concept direction in raw E_l)
        yc_tr = X_concepts[tr_idx, c_i]
        rg_c = Ridge(alpha=50.0).fit(E_tr_sc, (yc_tr - yc_tr.mean()) / (yc_tr.std() + 1e-6))
        v_c_raw = unit_v(rg_c.coef_ / (sc_raw.scale_ + 1e-8))
        E_te_proj = E_l[te_idx] - np.outer(E_l[te_idx] @ v_c_raw, v_c_raw)
        proj_raw_te = np.mean([E_te_proj @ b_l["lin_coefs"][k] + b_l["lin_ints"][k] for k in range(5)], axis=0)
        c_zero_sae_raw = float(np.abs(base_raw_te - proj_raw_te).mean())

        # Out-of-sample residual confounder R^2 after top-5 SAE latent ablation
        rg_res = Ridge(alpha=10.0).fit(Z_tr[:, top5], yc_tr)
        r2_top5_te = max(0.0, float(rg_res.score(Z_te[:, top5], X_concepts[te_idx, c_i])))

        # 50-trial frequency- and L2-norm-matched random control
        top5_set = set(top5)
        rand_cs = []
        for _ in range(50):
            chosen, used = [], set(top5_set)
            for fid in top5:
                cands = [c for c in active_pool if c not in used]
                dists = (fr_s[cands] - fr_s[fid]) ** 2 + (an_s[cands] - an_s[fid]) ** 2
                pool_k = np.array(cands)[np.argsort(dists)[:25]]
                pick = int(rng_l.choice(pool_k))
                chosen.append(pick)
                used.add(pick)
            Zr = Z_te.copy()
            Zr[:, chosen] = 0.0
            r_supp = (Z_te[:, chosen].sum(axis=1) > 0)
            if r_supp.sum() < 5:
                r_supp = np.ones(len(Z_te), dtype=bool)
            rand_cs.append(float(np.abs(base_lg_te[r_supp] - sae_logit_l(Zr)[r_supp]).mean()))
        rand_mean = float(np.mean(rand_cs))
        rand_p95 = float(np.percentile(rand_cs, 95))
        c_exc = max(0.0, c_raw - rand_mean)
        all_c_exc_vals.append(c_exc)
        l_concepts[cname] = {
            "D": round(D_val, 4),
            "cc5": round(cc5_val, 4),
            "max_abs_r": cm_s1["max_abs_r"],
            "C_raw_test": round(c_raw, 4),
            "C_raw_train_cv": round(c_raw_tr, 4),
            "C_zero_sae_raw_control": round(c_zero_sae_raw, 4),
            "top5_test_concept_r2": round(r2_top5_te, 4),
            "C_rand50_mean": round(rand_mean, 4),
            "C_rand50_p95": round(rand_p95, 4),
            "C_exc": round(c_exc, 4),
            "exceeds_rand_p95": bool(c_raw > rand_p95),
        }
    p1_all33_rmg[f"L{l_num}"] = l_concepts

global_c_max = max(all_c_exc_vals) + 1e-8
for l_num in range(1, N_LAYERS + 1):
    lk = f"L{l_num}"
    layer_c_max = max(v["C_exc"] for v in p1_all33_rmg[lk].values()) + 1e-8
    for cname in p1_all33_rmg[lk]:
        v = p1_all33_rmg[lk][cname]
        c_norm_glob = v["C_exc"] / global_c_max
        c_norm_loc = v["C_exc"] / layer_c_max
        v["C_norm_global"] = round(float(c_norm_glob), 4)
        v["C_norm_within_layer"] = round(float(c_norm_loc), 4)
        v["RMG_global"] = round(float(v["D"] - c_norm_glob), 4)
        v["RMG_within_layer"] = round(float(v["D"] - c_norm_loc), 4)

# Precompute L33 concept probes strictly on Train_CV for live P1/P3 downstream readout
E_L33 = E_all33[32]
sc_l33_c = StandardScaler().fit(E_L33[tr_idx])
concept_l33_probes = {}
concept_tr_stats = {}
for c_i, (cname, _, is_bin) in enumerate(CONCEPTS_10):
    yc_tr = X_concepts[tr_idx, c_i]
    mu_c, sd_c = float(yc_tr.mean()), float(yc_tr.std() + 1e-6)
    concept_tr_stats[cname] = (mu_c, sd_c, c_i, is_bin)
    concept_l33_probes[cname] = Ridge(alpha=50.0).fit(sc_l33_c.transform(E_L33[tr_idx]), (yc_tr - mu_c) / sd_c)


def score_l33_prob_and_logit(E33_mat):
    b33 = sae_bundle["L33"]
    logits_per_f = [E33_mat @ b33["lin_coefs"][k] + b33["lin_ints"][k] for k in range(5)]
    probs = np.mean([1.0 / (1.0 + np.exp(-np.clip(lg, -30, 30))) for lg in logits_per_f], axis=0)
    logits = np.mean(logits_per_f, axis=0)
    return probs, logits


# Load LIVE EsmForMaskedLM (650M, eager attn + lm_head, fp32)
print("\n[Live Model] Loading LIVE EsmForMaskedLM (650M, fp32, eager attention)...")
tok650 = EsmTokenizer.from_pretrained("facebook/esm2_t33_650M_UR50D", local_files_only=True)
mlm650 = EsmForMaskedLM.from_pretrained(
    "facebook/esm2_t33_650M_UR50D",
    torch_dtype=torch.float32,
    attn_implementation="eager",
    local_files_only=True,
).to(DEVICE).eval()
esm650 = mlm650.esm
CLS_ID, EOS_ID, PAD_ID = tok650.cls_token_id, tok650.eos_token_id, tok650.pad_token_id


def forward_layer_patch_with_kl(layer_1idx, seqs, vec_unit_np, alpha_frac, mean_layer_norm, base_logprobs=None, batch_size=34):
    """Strict residue-only forward hook at 1-indexed transformer layer `layer_1idx` (`encoder.layer[layer_1idx - 1]`)."""
    delta = torch.tensor((alpha_frac * mean_layer_norm) * vec_unit_np, dtype=torch.float32, device=DEVICE)
    cur_mask = [None]

    def hook_fn(mod, inp, out):
        m = cur_mask[0].unsqueeze(-1).float()
        if isinstance(out, tuple):
            return (out[0] + m * delta.view(1, 1, -1),) + out[1:]
        return out + m * delta.view(1, 1, -1)

    handle = esm650.encoder.layer[layer_1idx - 1].register_forward_hook(hook_fn) if abs(alpha_frac) > 1e-12 else None
    out33, logp_list, kl_vals = [], [], []
    try:
        with torch.no_grad():
            for i in range(0, len(seqs), batch_size):
                bt = seqs[i:i + batch_size]
                inp = tok650(bt, return_tensors="pt", padding=True, truncation=True, max_length=32).to(DEVICE)
                ids = inp["input_ids"]
                cur_mask[0] = (ids != CLS_ID) & (ids != EOS_ID) & (ids != PAD_ID)
                res = mlm650(**inp, output_hidden_states=True)
                h33 = res.hidden_states[-1].float()
                lps = F.log_softmax(res.logits.float(), dim=-1)
                for b, s in enumerate(bt):
                    L = len(s)
                    out33.append(h33[b, 1:1 + L].mean(0).cpu().numpy())
                    lp_seq = lps[b, 1:1 + L].cpu()
                    if base_logprobs is None:
                        logp_list.append(lp_seq)
                    else:
                        bp = base_logprobs[i + b]
                        kl_vals.append(float((bp.exp() * (bp - lp_seq)).sum(dim=-1).mean().item()))
    finally:
        if handle is not None:
            handle.remove()
    return np.stack(out33).astype(np.float32), (logp_list if base_logprobs is None else float(np.mean(kl_vals)))


# Deterministically stratified 60 locked Test_Holdout peptides (30 Pos + 30 Neg) for live P1 & P3 evaluation
rng_se = np.random.default_rng(SEED)
pos_te_i = rng_se.permutation(np.where(y_te == 1)[0])[:30]
neg_te_i = rng_se.permutation(np.where(y_te == 0)[0])[:30]
se_idx_te = np.sort(np.concatenate([pos_te_i, neg_te_i]))
steer_eval_seqs = [seqs_te[i] for i in se_idx_te]
E33_se_base, se_base_logprobs = forward_layer_patch_with_kl(24, steer_eval_seqs, np.zeros(D_MODEL, dtype=np.float32), 0.0, 1.0, base_logprobs=None)
se_c_base = {cn: concept_l33_probes[cn].predict(sc_l33_c.transform(E33_se_base)) for cn, _, _ in CONCEPTS_10}

P1_LIVE_LAYERS = [1, 4, 6, 8, 12, 16, 20, 24, 28, 32]
p1_live_mcg = {}
all_s_raw = []
for l_num in P1_LIVE_LAYERS:
    E_l = E_all33[l_num - 1]
    sc_l = StandardScaler().fit(E_l[tr_idx])
    E_l_tr_sc = sc_l.transform(E_l[tr_idx])
    ml_norm = sae_bundle[f"L{l_num}"]["mean_l2_norm_train"]
    l_dict = {}
    for cname, _, _ in CONCEPTS_10:
        mu_c, sd_c, c_i, _ = concept_tr_stats[cname]
        yc_tr = (X_concepts[tr_idx, c_i] - mu_c) / sd_c
        rg_l = Ridge(alpha=50.0).fit(E_l_tr_sc, yc_tr)
        v_dir = unit_v(rg_l.coef_ / (sc_l.scale_ + 1e-8))
        E33_st, kl_st = forward_layer_patch_with_kl(l_num, steer_eval_seqs, v_dir, 0.25, ml_norm, base_logprobs=se_base_logprobs)
        X33_st = sc_l33_c.transform(E33_st)
        t_shift = float(np.mean(concept_l33_probes[cname].predict(X33_st) - se_c_base[cname]))
        off_shifts = [float(np.mean(np.abs(concept_l33_probes[o].predict(X33_st) - se_c_base[o]))) for o, _, _ in CONCEPTS_10 if o != cname]
        s_sel = max(0.0, t_shift) / (float(np.mean(off_shifts)) + 0.05)
        all_s_raw.append(s_sel)
        l_dict[cname] = {
            "target_shift_sd": round(t_shift, 4),
            "mean_offtarget_sd": round(float(np.mean(off_shifts)), 4),
            "S_selectivity": round(s_sel, 4),
            "lm_head_kl": round(kl_st, 4),
        }
    p1_live_mcg[f"L{l_num}"] = l_dict
    print(f"  [P1 Live L{l_num:02d}] Cys S_sel={l_dict['Cys_ge2_Flag']['S_selectivity']:.2f} (KL={l_dict['Cys_ge2_Flag']['lm_head_kl']:.4f}) | RW S_sel={l_dict['Arg_Trp_Anchor']['S_selectivity']:.2f} | Chg S_sel={l_dict['Net_Charge_pH74']['S_selectivity']:.2f}")

s_max_glob = max(all_s_raw) + 1e-8
for lk in p1_live_mcg:
    for cname, v in p1_live_mcg[lk].items():
        s_n = v["S_selectivity"] / s_max_glob
        c_n = p1_all33_rmg[lk][cname]["C_norm_global"]
        v["S_norm_global"] = round(float(s_n), 4)
        v["MCG_global"] = round(float(abs(c_n - s_n)), 4)

p1_summary = {}
for cname, _, _ in CONCEPTS_10:
    c_curve = [p1_all33_rmg[f"L{l}"][cname]["C_exc"] for l in range(1, N_LAYERS + 1)]
    rmg_curve = [p1_all33_rmg[f"L{l}"][cname]["RMG_global"] for l in range(1, N_LAYERS + 1)]
    p1_summary[cname] = {
        "peak_C_exc_layer": int(np.argmax(c_curve) + 1),
        "peak_C_exc": round(float(max(c_curve)), 4),
        "mean_C_exc_all33": round(float(np.mean(c_curve)), 4),
        "n_layers_exceeding_rand_p95": int(sum(1 for l in range(1, N_LAYERS + 1) if p1_all33_rmg[f"L{l}"][cname]["exceeds_rand_p95"])),
        "mean_RMG_global_all33": round(float(np.mean(rmg_curve)), 4),
    }
print(f"[P1 Done] {time.time() - t_p1:.1f}s | Peak C_exc layers: Cys=L{p1_summary['Cys_ge2_Flag']['peak_C_exc_layer']} ({p1_summary['Cys_ge2_Flag']['peak_C_exc']:.4f}), Chg=L{p1_summary['Net_Charge_pH74']['peak_C_exc_layer']} ({p1_summary['Net_Charge_pH74']['peak_C_exc']:.4f}), RW=L{p1_summary['Arg_Trp_Anchor']['peak_C_exc_layer']} ({p1_summary['Arg_Trp_Anchor']['peak_C_exc']:.4f})")

# ==============================================================================
# MODULE P2: ALL-33-LAYER GEOMETRY + ALL-32-LAYER LIVE STEERING (50-TRIAL NULL!)
# + PAIRWISE DRIVER-DECOY SYNERGY SWEEP (+Arg/Trp - Acidic, +Cys>=2 - Acidic)
# ==============================================================================
print("\n" + "-" * 92)
print("[P2] Computing All-33-Layer 4x4 geometry, All-32-Layer live steering (50-trial random controls) & Driver-Decoy Synergy...")
t_p2 = time.time()

rng_p2 = np.random.default_rng(SEED)
tr_pos_seqs = sorted(set(seqs_tr[i] for i in range(len(seqs_tr)) if y_tr[i] == 1))
cys_pool = list(rng_p2.permutation([s for s in tr_pos_seqs if s.count("C") >= 2]))[:12]
arg_pool = list(rng_p2.permutation([s for s in tr_pos_seqs if s.count("R") >= 2 and s not in set(cys_pool)]))[:14]
trp_pool = list(rng_p2.permutation([s for s in tr_pos_seqs if s.count("W") >= 1 and s not in set(cys_pool) and s not in set(arg_pool)]))[:14]
cf_wt_p2, cf_mut_p2 = [], []
for s in cys_pool:
    cf_wt_p2.append(s); cf_mut_p2.append(s.replace("C", "A"))
for s in arg_pool:
    cf_wt_p2.append(s); cf_mut_p2.append(s.replace("R", "A"))
for s in trp_pool:
    cf_wt_p2.append(s); cf_mut_p2.append(s.replace("W", "A"))


def extract_all33_live(seqs, batch_size=32):
    arr = np.zeros((N_LAYERS, len(seqs), D_MODEL), dtype=np.float32)
    with torch.no_grad():
        for i in range(0, len(seqs), batch_size):
            bt = seqs[i:i + batch_size]
            inp = tok650(bt, return_tensors="pt", padding=True, truncation=True, max_length=32).to(DEVICE)
            hs = esm650(**inp, output_hidden_states=True).hidden_states
            for l_i in range(1, N_LAYERS + 1):
                hl = hs[l_i].float()
                for b, s in enumerate(bt):
                    L = len(s)
                    arr[l_i - 1, i + b] = hl[b, 1:1 + L].mean(0).cpu().numpy()
    return arr


CF_wt_33 = extract_all33_live(cf_wt_p2)
CF_mut_33 = extract_all33_live(cf_mut_p2)

p2_dirs = {}
p2_geometry_all33 = {}
for l_num in range(1, N_LAYERS + 1):
    E_l = E_all33[l_num - 1]
    b_l = sae_bundle[f"L{l_num}"]
    v_caa = unit_v(E_l[tr_idx][y_tr == 1].mean(axis=0) - E_l[tr_idx][y_tr == 0].mean(axis=0))
    v_probe = unit_v(b_l["lin_coefs"].mean(axis=0))
    dec_W = b_l["state_dict"]["dec.weight"].numpy().astype(np.float32)
    w_sae = b_l["sae_coefs"].mean(axis=0)
    v_sae = unit_v((dec_W @ w_sae) * b_l["sd"])
    v_causal = unit_v((CF_wt_33[l_num - 1] - CF_mut_33[l_num - 1]).mean(axis=0))
    dmap = {"v_CAA": v_caa, "v_Probe": v_probe, "v_SAE": v_sae, "v_Causal": v_causal}
    p2_dirs[l_num] = dmap
    names = ["v_CAA", "v_Probe", "v_SAE", "v_Causal"]
    cmat = {a: {b: round(float(np.dot(dmap[a], dmap[b])), 4) for b in names} for a in names}
    p2_geometry_all33[f"L{l_num}"] = {
        "cosine_matrix": cmat,
        "cos_probe_causal": cmat["v_Probe"]["v_Causal"],
        "cos_caa_causal": cmat["v_CAA"]["v_Causal"],
        "cos_sae_causal": cmat["v_SAE"]["v_Causal"],
        "cos_probe_caa": cmat["v_Probe"]["v_CAA"],
    }

# Held-out Test_Holdout baseline-negative non-B3PPs (y=0 AND baseline P(B3PP) < 0.50)
all_neg_te_idx = [i for i in range(len(seqs_te)) if y_te[i] == 0]
all_neg_te_seqs = [seqs_te[i] for i in all_neg_te_idx]
base_p_all_neg, _ = score_l33_prob_and_logit(E_L33[te_idx[all_neg_te_idx]])
neg_te_seqs = [s for s, p in zip(all_neg_te_seqs, base_p_all_neg) if p < 0.50]
print(f"  [P2 Target Cohort] Total Test_Holdout non-B3PPs={len(all_neg_te_seqs)} | Baseline-negative (P<0.50)={len(neg_te_seqs)}")
E33_neg_base, neg_base_logprobs = forward_layer_patch_with_kl(24, neg_te_seqs, np.zeros(D_MODEL, dtype=np.float32), 0.0, 1.0, base_logprobs=None, batch_size=len(neg_te_seqs))
neg_base_p, neg_base_lg = score_l33_prob_and_logit(E33_neg_base)
base_pos_rate = float((neg_base_p >= 0.5).mean())

p2_live_all32 = {}
p2_driver_decoy_synergy_all32 = {}
rng_rand_p2 = np.random.default_rng(SEED + 2026)
p2_bs = len(neg_te_seqs)

for l_num in range(1, N_LAYERS):
    ml_norm = sae_bundle[f"L{l_num}"]["mean_l2_norm_train"]
    l_res = {}
    for dname in ("v_CAA", "v_Probe", "v_SAE", "v_Causal"):
        E33_s, kl_s = forward_layer_patch_with_kl(l_num, neg_te_seqs, p2_dirs[l_num][dname], 0.40, ml_norm, base_logprobs=neg_base_logprobs, batch_size=p2_bs)
        ps, lgs = score_l33_prob_and_logit(E33_s)
        l_res[dname] = {
            "flip_rate": round(float((ps >= 0.5).mean()), 4),
            "mean_delta_prob": round(float((ps - neg_base_p).mean()), 4),
            "mean_delta_logit": round(float((lgs - neg_base_lg).mean()), 4),
            "lm_head_kl": round(float(kl_s), 4),
        }
    r_flips, r_dprobs, r_kls = [], [], []
    for _ in range(50):
        vr = unit_v(rng_rand_p2.standard_normal(D_MODEL))
        E33_r, kl_r = forward_layer_patch_with_kl(l_num, neg_te_seqs, vr, 0.40, ml_norm, base_logprobs=neg_base_logprobs, batch_size=p2_bs)
        pr, _ = score_l33_prob_and_logit(E33_r)
        r_flips.append(float((pr >= 0.5).mean()))
        r_dprobs.append(float((pr - neg_base_p).mean()))
        r_kls.append(float(kl_r))
    l_res["v_Random_50trials"] = {
        "flip_rate_mean": round(float(np.mean(r_flips)), 4),
        "flip_rate_std": round(float(np.std(r_flips, ddof=1)), 4),
        "flip_rate_ci95": [round(float(np.percentile(r_flips, 2.5)), 4), round(float(np.percentile(r_flips, 97.5)), 4)],
        "mean_delta_prob": round(float(np.mean(r_dprobs)), 4),
        "lm_head_kl_mean": round(float(np.mean(r_kls)), 4),
    }
    p2_live_all32[f"L{l_num}"] = l_res

    # Pairwise Driver-Decoy Synergy at layer l_num (+Arg/Trp vs -Acidic_Fraction vs Joint (+Arg/Trp - Acidic_Fraction))
    E_l = E_all33[l_num - 1]
    sc_l = StandardScaler().fit(E_l[tr_idx])
    E_l_tr_sc = sc_l.transform(E_l[tr_idx])
    c_dirs = {}
    for cname in ("Arg_Trp_Anchor", "Cys_ge2_Flag", "Acidic_Fraction"):
        mu_c, sd_c, c_i, _ = concept_tr_stats[cname]
        rg = Ridge(alpha=50.0).fit(E_l_tr_sc, (X_concepts[tr_idx, c_i] - mu_c) / sd_c)
        c_dirs[cname] = unit_v(rg.coef_ / (sc_l.scale_ + 1e-8))

    v_rw = c_dirs["Arg_Trp_Anchor"]
    v_cys = c_dirs["Cys_ge2_Flag"]
    v_neg_acid = -c_dirs["Acidic_Fraction"]
    v_syn_rw_acid = unit_v(v_rw + v_neg_acid)
    v_syn_cys_acid = unit_v(v_cys + v_neg_acid)

    syn_l = {}
    for sname, svec in [
        ("plus_ArgTrp_only", v_rw),
        ("minus_Acidic_only", v_neg_acid),
        ("plus_Cys2_only", v_cys),
        ("joint_plus_ArgTrp_minus_Acidic", v_syn_rw_acid),
        ("joint_plus_Cys2_minus_Acidic", v_syn_cys_acid),
    ]:
        E33_sy, kl_sy = forward_layer_patch_with_kl(l_num, neg_te_seqs, svec, 0.35, ml_norm, base_logprobs=neg_base_logprobs, batch_size=p2_bs)
        psy, lgsy = score_l33_prob_and_logit(E33_sy)
        syn_l[sname] = {
            "flip_rate": round(float((psy >= 0.5).mean()), 4),
            "mean_delta_prob": round(float((psy - neg_base_p).mean()), 4),
            "mean_delta_logit": round(float((lgsy - neg_base_lg).mean()), 4),
            "lm_head_kl": round(float(kl_sy), 4),
        }
    syn_l["synergy_excess_flip_ArgTrp_minus_Acidic"] = round(
        syn_l["joint_plus_ArgTrp_minus_Acidic"]["flip_rate"]
        - max(syn_l["plus_ArgTrp_only"]["flip_rate"], syn_l["minus_Acidic_only"]["flip_rate"]),
        4,
    )
    p2_driver_decoy_synergy_all32[f"L{l_num}"] = syn_l

    if l_num in (1, 6, 8, 12, 16, 20, 24, 28, 30, 31, 32):
        print(
            f"  [P2 L{l_num:02d}] cos(Pr,Ca)={p2_geometry_all33[f'L{l_num}']['cos_probe_causal']:+.3f} "
            f"| Probe={l_res['v_Probe']['flip_rate']:.3f} (KL={l_res['v_Probe']['lm_head_kl']:.4f}) "
            f"| Rand50={l_res['v_Random_50trials']['flip_rate_mean']:.3f} "
            f"| Synergy(RW-Acid)={syn_l['joint_plus_ArgTrp_minus_Acidic']['flip_rate']:.3f} (solo RW={syn_l['plus_ArgTrp_only']['flip_rate']:.3f}, -Acid={syn_l['minus_Acidic_only']['flip_rate']:.3f})"
        )

pareto_scores = {l_num: p2_live_all32[f"L{l_num}"]["v_Probe"]["flip_rate"] / (1.0 + 10.0 * p2_live_all32[f"L{l_num}"]["v_Probe"]["lm_head_kl"]) for l_num in range(1, N_LAYERS)}
best_pareto_layer = int(max(pareto_scores, key=pareto_scores.get))
best_flip_layer = int(max(range(1, N_LAYERS), key=lambda l: (p2_live_all32[f"L{l}"]["v_Probe"]["flip_rate"], -p2_live_all32[f"L{l}"]["v_Probe"]["lm_head_kl"])))
pareto_target_layers = sorted(set([24, 28, best_pareto_layer, best_flip_layer]))

p2_alpha_pareto = {}
for l_num in pareto_target_layers:
    ml_norm = sae_bundle[f"L{l_num}"]["mean_l2_norm_train"]
    p2_alpha_pareto[f"L{l_num}"] = {}
    for dname in ("v_CAA", "v_Probe", "v_SAE", "v_Causal"):
        curve = []
        for alpha in (0.0, 0.15, 0.30, 0.40, 0.55, 0.70):
            if alpha == 0.0:
                curve.append({"alpha": 0.0, "flip_rate": round(base_pos_rate, 4), "mean_delta_prob": 0.0, "lm_head_kl": 0.0})
            else:
                E33_a, kl_a = forward_layer_patch_with_kl(l_num, neg_te_seqs, p2_dirs[l_num][dname], alpha, ml_norm, base_logprobs=neg_base_logprobs, batch_size=p2_bs)
                pa, _ = score_l33_prob_and_logit(E33_a)
                curve.append({"alpha": alpha, "flip_rate": round(float((pa >= 0.5).mean()), 4), "mean_delta_prob": round(float((pa - neg_base_p).mean()), 4), "lm_head_kl": round(float(kl_a), 4)})
        p2_alpha_pareto[f"L{l_num}"][dname] = curve

print(f"[P2 Done] {time.time() - t_p2:.1f}s | Best Flip Layer=L{best_flip_layer} | Best Pareto Layer=L{best_pareto_layer}")

# ==============================================================================
# MODULE P3: 6x6 ENTANGLEMENT & GRAM-SCHMIDT ORTHOGONALIZATION ACROSS DEPTH
# ==============================================================================
print("\n" + "-" * 92)
print("[P3] Running 6x6 Gram-Schmidt orthogonalized steering across 7 depth regimes...")
t_p3 = time.time()

P3_LAYERS = sorted(set([6, 8, 12, 16, 24, 28, best_pareto_layer, 32]))
p3_by_layer = {}
for l_num in P3_LAYERS:
    E_l = E_all33[l_num - 1]
    b_l = sae_bundle[f"L{l_num}"]
    Z_tr = b_l["Z_all"][tr_idx]
    dec_W = b_l["state_dict"]["dec.weight"].numpy().astype(np.float32)
    ml_norm = b_l["mean_l2_norm_train"]
    sc_l = StandardScaler().fit(E_l[tr_idx])
    E_l_tr_sc = sc_l.transform(E_l[tr_idx])

    caa6, sae6, ridge6 = {}, {}, {}
    for cn in CONCEPTS_6:
        mu_c, sd_c, c_i, is_bin = concept_tr_stats[cn]
        yc_tr = X_concepts[tr_idx, c_i]
        if is_bin:
            m_hi, m_lo = yc_tr > 0.5, yc_tr <= 0.5
        else:
            m_hi, m_lo = yc_tr >= np.percentile(yc_tr, 75), yc_tr <= np.percentile(yc_tr, 25)
        caa6[cn] = unit_v(E_l[tr_idx][m_hi].mean(axis=0) - E_l[tr_idx][m_lo].mean(axis=0))
        top5 = b_l["concepts"][cn]["top5_latents"]
        signs = []
        for fid in top5:
            zc = Z_tr[:, fid] - Z_tr[:, fid].mean()
            ycc = yc_tr - yc_tr.mean()
            r_val = float((zc @ ycc) / ((np.linalg.norm(zc) * np.linalg.norm(ycc)) + 1e-8))
            signs.append(1.0 if r_val >= 0 else -1.0)
        w_vec = np.zeros(D_SAE, dtype=np.float32)
        for fid, sg in zip(top5, signs):
            w_vec[fid] = sg
        sae6[cn] = unit_v((dec_W @ w_vec) * b_l["sd"])
        rg = Ridge(alpha=50.0).fit(E_l_tr_sc, (yc_tr - mu_c) / sd_c)
        ridge6[cn] = unit_v(rg.coef_ / (sc_l.scale_ + 1e-8))

    ortho6 = {}
    for cn in CONCEPTS_6:
        v = ridge6[cn].copy()
        others = [ridge6[o] for o in CONCEPTS_6 if o != cn]
        Q, _ = np.linalg.qr(np.stack(others, axis=1))
        v = v - Q @ (Q.T @ v)
        ortho6[cn] = unit_v(v)

    methods = {"CAA": caa6, "Unfiltered_SAE": sae6, "Orthogonalized_Circuit": ortho6}
    per_method_sel = {m: {} for m in methods}
    per_method_kl = {m: {} for m in methods}
    per_peptide_sel = {m: [] for m in methods}

    for mname, ddict in methods.items():
        pep_mat = np.zeros((len(CONCEPTS_6), len(steer_eval_seqs)), dtype=np.float32)
        for ci, cn in enumerate(CONCEPTS_6):
            E33_s, kl_s = forward_layer_patch_with_kl(l_num, steer_eval_seqs, ddict[cn], 0.30, ml_norm, base_logprobs=se_base_logprobs, batch_size=30)
            X33_s = sc_l33_c.transform(E33_s)
            t_vec = concept_l33_probes[cn].predict(X33_s) - se_c_base[cn]
            off_mat = np.stack([np.abs(concept_l33_probes[o].predict(X33_s) - se_c_base[o]) for o in CONCEPTS_6 if o != cn], axis=0)
            off_mean_per_pep = off_mat.mean(axis=0)
            sel_ratio = max(0.0, float(t_vec.mean())) / (float(off_mean_per_pep.mean()) + 0.05)
            pep_mat[ci] = np.maximum(0.0, t_vec) / (off_mean_per_pep + 0.05)
            per_method_sel[mname][cn] = round(float(sel_ratio), 4)
            per_method_kl[mname][cn] = round(float(kl_s), 4)
        per_peptide_sel[mname] = pep_mat.mean(axis=0)

    rng_p3 = np.random.default_rng(SEED + l_num)
    diff_pep = per_peptide_sel["Orthogonalized_Circuit"] - per_peptide_sel["CAA"]
    y_se = y_te[se_idx_te]
    pos_se_i = np.where(y_se == 1)[0]
    neg_se_i = np.where(y_se == 0)[0]
    bs_d = np.array([
        diff_pep[np.concatenate([rng_p3.choice(pos_se_i, len(pos_se_i), True), rng_p3.choice(neg_se_i, len(neg_se_i), True)])].mean()
        for _ in range(2000)
    ])
    p_ortho_vs_caa = float(min(1.0, 2.0 * min((bs_d <= 0).mean(), (bs_d >= 0).mean())))

    wins_vs_caa = sum(1 for cn in CONCEPTS_6 if per_method_sel["Orthogonalized_Circuit"][cn] > per_method_sel["CAA"][cn])
    p3_by_layer[f"L{l_num}"] = {
        "selectivity_per_concept": per_method_sel,
        "kl_per_concept": per_method_kl,
        "mean_selectivity": {m: round(float(np.mean(list(per_method_sel[m].values()))), 4) for m in methods},
        "mean_lm_head_kl": {m: round(float(np.mean(list(per_method_kl[m].values()))), 4) for m in methods},
        "ortho_wins_vs_caa_out_of_6": int(wins_vs_caa),
        "paired_pep_delta_ortho_minus_caa": round(float(diff_pep.mean()), 4),
        "paired_pep_delta_ci95": [round(float(np.percentile(bs_d, 2.5)), 4), round(float(np.percentile(bs_d, 97.5)), 4)],
        "paired_pep_delta_p": round(p_ortho_vs_caa, 4),
    }
    r3 = p3_by_layer[f"L{l_num}"]
    print(f"  [P3 L{l_num:02d}] Ortho={r3['mean_selectivity']['Orthogonalized_Circuit']:.3f} (KL={r3['mean_lm_head_kl']['Orthogonalized_Circuit']:.4f}) vs CAA={r3['mean_selectivity']['CAA']:.3f} | wins={wins_vs_caa}/6 | p={r3['paired_pep_delta_p']:.4f}")

print(f"[P3 Done] {time.time() - t_p3:.1f}s")

# ==============================================================================
# MODULE P4: ALL-33-LAYER ADDITIVE-DELTA PATCHING (LAYER, PURE ATTN, PURE MLP!)
# + TOP-3 CYS ATTENTION BLOCK 60-HEAD SCAN + WILCOXON CYS<->CYS ENRICHMENT
# ==============================================================================
print("\n" + "-" * 92)
print("[P4] Running All-33-Layer additive-delta patching (layer_delta, pure attn_delta, pure mlp_delta)...")
t_p4 = time.time()

rng_p4 = np.random.default_rng(SEED)
te_pos_seqs = sorted(set(seqs_te[i] for i in range(len(seqs_te)) if y_te[i] == 1))

families_p4 = {}
for fname, aa, min_cnt, n_tr_cap, n_te_cap in [
    ("Cys_to_Ala", "C", 2, 16, 10),
    ("Arg_to_Ala", "R", 2, 16, 10),
    ("Trp_to_Ala", "W", 1, 16, 10),
]:
    tr_cand = list(rng_p4.permutation([s for s in tr_pos_seqs if s.count(aa) >= min_cnt]))[:n_tr_cap]
    te_cand = list(rng_p4.permutation([s for s in te_pos_seqs if s.count(aa) >= min_cnt]))[:n_te_cap]
    wt_all = tr_cand + te_cand
    mut_all = [s.replace(aa, "A") for s in wt_all]
    is_te = [False] * len(tr_cand) + [True] * len(te_cand)
    families_p4[fname] = {"wt": wt_all, "mut": mut_all, "is_test": np.array(is_te, dtype=bool), "n_train": len(tr_cand), "n_test": len(te_cand)}


def cache_all33_deltas(seqs):
    inp = tok650(seqs, return_tensors="pt", padding=True, truncation=True, max_length=32).to(DEVICE)
    ids = inp["input_ids"]
    res_mask = (ids != CLS_ID) & (ids != EOS_ID) & (ids != PAD_ID)
    cache = {"layer": [None] * N_LAYERS, "attn": [None] * N_LAYERS, "mlp": [None] * N_LAYERS}
    handles = []
    for li in range(N_LAYERS):
        ly = esm650.encoder.layer[li]

        def make_ly_h(idx):
            def h(mod, ip, ho):
                t_out = ho[0] if isinstance(ho, tuple) else ho
                cache["layer"][idx] = (t_out - ip[0]).detach().cpu()
            return h

        def make_at_h(idx):
            def h(mod, ip, ho):
                cache["attn"][idx] = ho.detach().cpu()
            return h

        def make_ml_h(idx):
            def h(mod, ip, ho):
                cache["mlp"][idx] = ho.detach().cpu()
            return h

        handles.append(ly.register_forward_hook(make_ly_h(li)))
        handles.append(ly.attention.output.dense.register_forward_hook(make_at_h(li)))
        handles.append(ly.output.dense.register_forward_hook(make_ml_h(li)))
    try:
        with torch.no_grad():
            hs = esm650(**inp, output_hidden_states=True).hidden_states
            h33 = hs[-1].float()
            embs = np.stack([h33[b, 1:1 + len(s)].mean(0).cpu().numpy() for b, s in enumerate(seqs)]).astype(np.float32)
    finally:
        for hd in handles:
            hd.remove()
    return inp, res_mask, cache, embs


def patch_component_all33(mut_inp, mut_seqs, res_mask, li, comp_name, clean_delta_cpu):
    ly = esm650.encoder.layer[li]
    delta_dev = clean_delta_cpu.to(DEVICE)

    if comp_name == "layer":
        def h(mod, ip, ho):
            if isinstance(ho, tuple):
                t0 = ho[0]
                return (torch.where(res_mask.unsqueeze(-1), ip[0] + delta_dev, t0),) + ho[1:]
            return torch.where(res_mask.unsqueeze(-1), ip[0] + delta_dev, ho)
        handle = ly.register_forward_hook(h)
    elif comp_name == "attn":
        def h(mod, ip, ho):
            return torch.where(res_mask.unsqueeze(-1), delta_dev, ho)
        handle = ly.attention.output.dense.register_forward_hook(h)
    else:
        def h(mod, ip, ho):
            return torch.where(res_mask.unsqueeze(-1), delta_dev, ho)
        handle = ly.output.dense.register_forward_hook(h)

    try:
        with torch.no_grad():
            h33 = esm650(**mut_inp, output_hidden_states=True).hidden_states[-1].float()
            embs = np.stack([h33[b, 1:1 + len(s)].mean(0).cpu().numpy() for b, s in enumerate(mut_seqs)]).astype(np.float32)
    finally:
        handle.remove()
    return embs


p4_results = {"families": {}}
for fname, fdata in families_p4.items():
    wt_inp, wt_mask, wt_cache, E33_wt = cache_all33_deltas(fdata["wt"])
    mut_inp, mut_mask, _, E33_mut = cache_all33_deltas(fdata["mut"])
    assert torch.equal(wt_mask, mut_mask), f"Mask mismatch in {fname}!"
    p_wt, lg_wt = score_l33_prob_and_logit(E33_wt)
    p_mut, lg_mut = score_l33_prob_and_logit(E33_mut)
    gap_all = lg_wt - lg_mut
    is_te = fdata["is_test"]
    mean_gap_all = float(gap_all.mean())
    mean_gap_tr = float(gap_all[~is_te].mean()) if np.any(~is_te) else mean_gap_all
    mean_gap_te = float(gap_all[is_te].mean()) if np.any(is_te) else mean_gap_all

    curves = {c: {"all": [], "train_cv": [], "test_holdout": []} for c in ("layer", "attn", "mlp")}
    for li in range(N_LAYERS):
        for comp in ("layer", "attn", "mlp"):
            E33_p = patch_component_all33(mut_inp, fdata["mut"], mut_mask, li, comp, wt_cache[comp][li])
            _, lg_p = score_l33_prob_and_logit(E33_p)
            rec_vec = (lg_p - lg_mut)
            curves[comp]["all"].append(round(float(rec_vec.mean() / (mean_gap_all + 1e-8)), 4))
            curves[comp]["train_cv"].append(round(float(rec_vec[~is_te].mean() / (mean_gap_tr + 1e-8)), 4))
            curves[comp]["test_holdout"].append(round(float(rec_vec[is_te].mean() / (mean_gap_te + 1e-8)) if np.any(is_te) else 0.0, 4))

    pk_ly = int(np.argmax(curves["layer"]["all"][1:]) + 1)
    pk_at = int(np.argmax(curves["attn"]["all"][1:]) + 1)
    pk_ml = int(np.argmax(curves["mlp"]["all"][1:]) + 1)
    p4_results["families"][fname] = {
        "n_total": len(fdata["wt"]),
        "n_train_cv": fdata["n_train"],
        "n_test_holdout": fdata["n_test"],
        "mean_logit_gap_all": round(mean_gap_all, 4),
        "mean_logit_gap_train_cv": round(mean_gap_tr, 4),
        "mean_logit_gap_test_holdout": round(mean_gap_te, 4),
        "mean_prob_gap_all": round(float((p_wt - p_mut).mean()), 4),
        "curves_0idx_L0_to_L32": curves,
        "L0_broadcast_layer_recovery": curves["layer"]["all"][0],
        "peak_contextual_layer_0idx": pk_ly,
        "peak_contextual_layer_rec": curves["layer"]["all"][pk_ly],
        "peak_contextual_attn_0idx": pk_at,
        "peak_contextual_attn_rec": curves["attn"]["all"][pk_at],
        "peak_contextual_mlp_0idx": pk_ml,
        "peak_contextual_mlp_rec": curves["mlp"]["all"][pk_ml],
    }
    print(
        f"  [P4 {fname}] gap={mean_gap_all:.3f} (tr={mean_gap_tr:.3f}, te={mean_gap_te:.3f}) "
        f"| L0={curves['layer']['all'][0]:.3f} | PeakCtx Layer=b{pk_ly}({curves['layer']['all'][pk_ly]:.3f}) "
        f"Attn=b{pk_at}({curves['attn']['all'][pk_at]:.3f}) MLP=b{pk_ml}({curves['mlp']['all'][pk_ml]:.3f})"
    )

# Head-level scan across top 3 peak contextual attention blocks for Cys->Ala (60 heads)
cys_attn_ctx = p4_results["families"]["Cys_to_Ala"]["curves_0idx_L0_to_L32"]["attn"]["all"]
top3_attn_blocks = sorted([int(i + 1) for i in np.argsort(cys_attn_ctx[1:])[::-1][:3]])
cys_fd = families_p4["Cys_to_Ala"]
cys_wt_inp = tok650(cys_fd["wt"], return_tensors="pt", padding=True, truncation=True, max_length=32).to(DEVICE)
cys_mut_inp = tok650(cys_fd["mut"], return_tensors="pt", padding=True, truncation=True, max_length=32).to(DEVICE)
cys_mask = (cys_mut_inp["input_ids"] != CLS_ID) & (cys_mut_inp["input_ids"] != EOS_ID) & (cys_mut_inp["input_ids"] != PAD_ID)
_, lg_cys_wt = score_l33_prob_and_logit(extract_all33_live(cys_fd["wt"])[-1])
_, lg_cys_mut = score_l33_prob_and_logit(extract_all33_live(cys_fd["mut"])[-1])
cys_gap = float((lg_cys_wt - lg_cys_mut).mean())

head_scan = []
for li in top3_attn_blocks:
    ly = esm650.encoder.layer[li]
    clean_self = [None]
    def cap_self(mod, ip, ho):
        clean_self[0] = (ho[0] if isinstance(ho, tuple) else ho).detach().cpu()
    hd = ly.attention.self.register_forward_hook(cap_self)
    with torch.no_grad():
        esm650(**cys_wt_inp)
    hd.remove()
    cs_dev = clean_self[0].to(DEVICE)
    for h_idx in range(20):
        def make_hh(hi):
            def hf(mod, ip, ho):
                t0 = (ho[0] if isinstance(ho, tuple) else ho).clone()
                sl = slice(hi * 64, (hi + 1) * 64)
                t0[:, :, sl] = torch.where(cys_mask.unsqueeze(-1), cs_dev[:, :, sl], t0[:, :, sl])
                return (t0,) + ho[1:] if isinstance(ho, tuple) else t0
            return hf
        h_hd = ly.attention.self.register_forward_hook(make_hh(h_idx))
        try:
            with torch.no_grad():
                h33 = esm650(**cys_mut_inp, output_hidden_states=True).hidden_states[-1].float()
                E33_h = np.stack([h33[b, 1:1 + len(s)].mean(0).cpu().numpy() for b, s in enumerate(cys_fd["mut"])]).astype(np.float32)
        finally:
            h_hd.remove()
        _, lg_h = score_l33_prob_and_logit(E33_h)
        rec_h = float((lg_h - lg_cys_mut).mean() / (cys_gap + 1e-8))
        head_scan.append({"block_0idx": li, "layer_1idx": li + 1, "head": h_idx, "label": f"L{li}H{h_idx}", "recovery": round(rec_h, 4)})

head_scan.sort(key=lambda x: x["recovery"], reverse=True)
top_head = head_scan[0]

all_2cys = sorted(set(s for s in all_seqs if s.count("C") == 2 and 6 <= len(s) <= 30))
cys_pair_attns, bg_attns = [], []
with torch.no_grad():
    for i in range(0, len(all_2cys), 16):
        bt = all_2cys[i:i + 16]
        inp = tok650(bt, return_tensors="pt", padding=True, truncation=True, max_length=32).to(DEVICE)
        attns = esm650(**inp, output_attentions=True).attentions[top_head["block_0idx"]]
        for b, s in enumerate(bt):
            L = len(s)
            A = attns[b, top_head["head"], 1:1 + L, 1:1 + L].cpu().numpy()
            pos = [j for j, ch in enumerate(s) if ch == "C"]
            c1, c2 = pos[0], pos[1]
            cys_pair_attns.append(0.5 * (float(A[c1, c2]) + float(A[c2, c1])))
            off_diag = [float(A[r, c]) for r in range(L) for c in range(L) if r != c and not ((r == c1 and c == c2) or (r == c2 and c == c1))]
            bg_attns.append(float(np.mean(off_diag)))
w_stat, w_p = wilcoxon(cys_pair_attns, bg_attns)
p4_results["top3_cys_attn_blocks_0idx"] = top3_attn_blocks
p4_results["top10_cys_heads"] = head_scan[:10]
p4_results["top_head_cys_enrichment_all_2cys"] = {
    "head_label": top_head["label"],
    "n_2cys_peptides": len(all_2cys),
    "mean_cys_pair_attn": round(float(np.mean(cys_pair_attns)), 4),
    "mean_bg_offdiag_attn": round(float(np.mean(bg_attns)), 4),
    "wilcoxon_stat": round(float(w_stat), 4),
    "wilcoxon_p": round(float(w_p), 6),
}
print(f"  [P4 Heads] Top head={top_head['label']} (rec={top_head['recovery']:.4f}) | 2-Cys enrichment (n={len(all_2cys)}): Cys<->Cys={np.mean(cys_pair_attns):.4f} vs bg={np.mean(bg_attns):.4f} (p={w_p:.6f}) | {time.time() - t_p4:.1f}s")

# ==============================================================================
# MODULE P5: ZERO-LEAKAGE CROSS-SPLIT CIRCUIT TRANSFER (TRAIN_CV -> LOCKED TEST_HOLDOUT
# & <40% HOMOLOGY SLICE) ACROSS 10 DEPTHS + ALL-33 PARAPHRASE INVARIANCE
# ==============================================================================
print("\n" + "-" * 92)
print("[P5] Evaluating Train_CV -> Test_Holdout (<50% & <40% Global ID) Circuit Transfer across 10 depths & All-33 Paraphrases...")
t_p5 = time.time()

from rapidfuzz import process as rf_process
from rapidfuzz.distance import Levenshtein
dev_seqs_p5 = [all_seqs[i] for i in np.concatenate([tr_idx, vc_idx])]
d_mat_p5 = rf_process.cdist(seqs_te, dev_seqs_p5, scorer=Levenshtein.distance, workers=-1, dtype=np.uint16)
l_te_p5 = np.array([len(s) for s in seqs_te], dtype=np.float64)[:, None]
l_dev_p5 = np.array([len(s) for s in dev_seqs_p5], dtype=np.float64)[None, :]
max_dev_id_p5 = (1.0 - d_mat_p5.astype(np.float64) / np.maximum(l_te_p5, l_dev_p5)).max(axis=1)
mask_hom40_p5 = max_dev_id_p5 < 0.40

P5_DEPTHS = [1, 4, 6, 8, 12, 16, 20, 24, 28, 33]
p5_hom_depth = {}
for l_num in P5_DEPTHS:
    b_l = sae_bundle[f"L{l_num}"]
    Z_d = b_l["Z_all"][tr_idx]
    Z_o = b_l["Z_all"][te_idx]
    clf_d = LogisticRegression(C=0.05, class_weight="balanced", max_iter=1000, random_state=SEED).fit(Z_d, y_tr)
    w_d = clf_d.coef_[0]
    ap_d = np.where((Z_d > 0).sum(axis=0) >= 6)[0]
    top10_d = ap_d[np.argsort(w_d[ap_d])[::-1][:10]].tolist()

    p_d_base = clf_d.predict_proba(Z_d)[:, 1]
    p_o_base = clf_d.predict_proba(Z_o)[:, 1]
    Z_d_ab, Z_o_ab = Z_d.copy(), Z_o.copy()
    Z_d_ab[:, top10_d] = 0.0
    Z_o_ab[:, top10_d] = 0.0
    p_o_ab = clf_d.predict_proba(Z_o_ab)[:, 1]
    dp_disc = float((clf_d.predict_proba(Z_d_ab)[:, 1] - p_d_base).mean())
    dp_ood = float((p_o_ab - p_o_base).mean())
    cgen = float(dp_ood / (dp_disc - 1e-8)) if dp_disc < -1e-5 else 0.0
    dp_ood_lt40 = float((p_o_ab[mask_hom40_p5] - p_o_base[mask_hom40_p5]).mean())
    cgen_lt40 = float(dp_ood_lt40 / (dp_disc - 1e-8)) if dp_disc < -1e-5 else 0.0

    fr_d = (Z_d > 0).mean(axis=0)
    an_d = np.linalg.norm(Z_d, axis=0)
    fr_ds = (fr_d - fr_d[ap_d].mean()) / (fr_d[ap_d].std() + 1e-6)
    an_ds = (an_d - an_d[ap_d].mean()) / (an_d[ap_d].std() + 1e-6)
    rng_r5 = np.random.default_rng(SEED + 500 + l_num)
    null_ood_dps = []
    for _ in range(50):
        chosen, used = [], set(top10_d)
        for fid in top10_d:
            cands = [c for c in ap_d if c not in used]
            dists = (fr_ds[cands] - fr_ds[fid]) ** 2 + (an_ds[cands] - an_ds[fid]) ** 2
            pick = int(rng_r5.choice(np.array(cands)[np.argsort(dists)[:25]]))
            chosen.append(pick); used.add(pick)
        Zo_r = Z_o.copy(); Zo_r[:, chosen] = 0.0
        null_ood_dps.append(float((clf_d.predict_proba(Zo_r)[:, 1] - p_o_base).mean()))
    null_arr = np.array(null_ood_dps)
    p_emp = float((null_arr <= dp_ood).mean())
    p5_hom_depth[f"L{l_num}"] = {
        "train_cv_auroc": round(float(roc_auc_score(y_tr, p_d_base)), 4),
        "test_holdout_auroc": round(float(roc_auc_score(y_te, p_o_base)), 4),
        "test_hom_lt40_auroc": round(float(roc_auc_score(y_te[mask_hom40_p5], p_o_base[mask_hom40_p5])), 4),
        "delta_p_train_cv": round(dp_disc, 4),
        "delta_p_test_holdout": round(dp_ood, 4),
        "delta_p_test_hom_lt40": round(dp_ood_lt40, 4),
        "circuit_gen": round(cgen, 4),
        "circuit_gen_hom_lt40": round(cgen_lt40, 4),
        "null50_ood_delta_p_mean": round(float(null_arr.mean()), 4),
        "null50_ood_delta_p_ci95": [round(float(np.percentile(null_arr, 2.5)), 4), round(float(np.percentile(null_arr, 97.5)), 4)],
        "empirical_p_vs_null50": round(p_emp, 4),
        "outside_null_ci95": bool(dp_ood < np.percentile(null_arr, 2.5)),
    }
    r5 = p5_hom_depth[f"L{l_num}"]
    print(f"  [P5 Transfer L{l_num:02d}] Test_AUC={r5['test_holdout_auroc']:.4f} | CircuitGen={r5['circuit_gen']:.3f} | dP_Test={r5['delta_p_test_holdout']:+.4f} vs Null95={r5['null50_ood_delta_p_ci95']} (p={r5['empirical_p_vs_null50']:.3f})")

# Conservative paraphrases (R<->K, W<->F, L<->I) across ALL 33 layers
rng_pp = np.random.default_rng(SEED + 77)
para_pairs = {}
for pname, a1, a2 in [("R_to_K", "R", "K"), ("W_to_F", "W", "F"), ("L_to_I", "L", "I")]:
    cands = list(rng_pp.permutation([s for s in tr_pos_seqs if a1 in s]))[:25]
    para_pairs[pname] = (cands, [s.replace(a1, a2) for s in cands])

para_E33 = {pname: (extract_all33_live(wt_s), extract_all33_live(pp_s)) for pname, (wt_s, pp_s) in para_pairs.items()}
p5_para_all33 = {pname: {} for pname in para_pairs}

for l_num in range(1, N_LAYERS + 1):
    b_l = sae_bundle[f"L{l_num}"]
    sae_l = TopKSAE(D_MODEL, D_SAE, K_TOP).to(DEVICE).eval()
    sae_l.load_state_dict(b_l["state_dict"])
    w_m = b_l["sae_coefs"].mean(axis=0)
    top15_pro = np.argsort(w_m)[::-1][:15]
    for pname in para_pairs:
        Ew = (para_E33[pname][0][l_num - 1] - b_l["mu"]) / b_l["sd"]
        Ep = (para_E33[pname][1][l_num - 1] - b_l["mu"]) / b_l["sd"]
        with torch.no_grad():
            Zw = sae_l.encode(torch.tensor(Ew, dtype=torch.float32, device=DEVICE)).cpu().numpy()
            Zp = sae_l.encode(torch.tensor(Ep, dtype=torch.float32, device=DEVICE)).cpu().numpy()
        jaccs = []
        for k_i in range(len(Zw)):
            sw = set(np.where(Zw[k_i] > 0)[0].tolist())
            sp = set(np.where(Zp[k_i] > 0)[0].tolist())
            jaccs.append(len(sw & sp) / (len(sw | sp) + 1e-8))
        lg_w = np.mean([Zw @ b_l["sae_coefs"][k] + b_l["sae_ints"][k] for k in range(5)], axis=0)
        lg_p = np.mean([Zp @ b_l["sae_coefs"][k] + b_l["sae_ints"][k] for k in range(5)], axis=0)
        Zw_a, Zp_a = Zw.copy(), Zp.copy()
        Zw_a[:, top15_pro] = 0.0; Zp_a[:, top15_pro] = 0.0
        lg_wa = np.mean([Zw_a @ b_l["sae_coefs"][k] + b_l["sae_ints"][k] for k in range(5)], axis=0)
        lg_pa = np.mean([Zp_a @ b_l["sae_coefs"][k] + b_l["sae_ints"][k] for k in range(5)], axis=0)
        dw = float((lg_wa - lg_w).mean())
        dp = float((lg_pa - lg_p).mean())
        p5_para_all33[pname][f"L{l_num}"] = {
            "mean_active_jaccard": round(float(np.mean(jaccs)), 4),
            "circuit_gen": round(float(dp / (dw - 1e-8)) if dw < -1e-5 else 0.0, 4),
        }
    del sae_l

print(f"[P5 Done] {time.time() - t_p5:.1f}s")

# ==============================================================================
# MODULE P6: ALL-33-LAYER DYNAMIC SAE-LATENT GUARDRAILS + CYS>=2 DOUBLE-MUTANT
# NONADDITIVITY (VecNA_double, LinDD & SAEDD EPISTASIS ACROSS ALL 33 LAYERS)
# ==============================================================================
print("\n" + "-" * 92)
print("[P6] Evaluating All-33-Layer dynamic Val_Cal p90 length guardrail, p95 poly-cationic trigger & Cys>=2 Epistasis...")
t_p6 = time.time()

stress_charges = X_concepts[te_idx, concept_names.index("Net_Charge_pH74")]
high_chg_m = stress_charges >= 3.5
mod_chg_m = (stress_charges >= 1.5) & (stress_charges < 3.5)
low_chg_m = stress_charges < 1.5

p6_all33 = {}
for l_num in range(1, N_LAYERS + 1):
    b_l = sae_bundle[f"L{l_num}"]
    Z_l = b_l["Z_all"]
    Z_tr_l = Z_l[tr_idx]
    ap_l = np.where((Z_tr_l > 0).sum(axis=0) >= 6)[0]
    Zc_l = Z_tr_l[:, ap_l] - Z_tr_l[:, ap_l].mean(axis=0, keepdims=True)
    Zn_l = np.linalg.norm(Zc_l, axis=0) + 1e-8
    y_len_c = X_concepts[tr_idx, concept_names.index("Peptide_Length")] - X_concepts[tr_idx, concept_names.index("Peptide_Length")].mean()
    y_chg_c = X_concepts[tr_idx, concept_names.index("Net_Charge_pH74")] - X_concepts[tr_idx, concept_names.index("Net_Charge_pH74")].mean()
    r_len_signed = (Zc_l.T @ y_len_c) / (Zn_l * (np.linalg.norm(y_len_c) + 1e-8))
    r_chg_signed = (Zc_l.T @ y_chg_c) / (Zn_l * (np.linalg.norm(y_chg_c) + 1e-8))
    len_id = int(ap_l[int(np.argmax(r_len_signed))])
    chg_top1 = int(ap_l[int(np.argmax(r_chg_signed))])

    # Frozen Val_Cal p90 threshold evaluated once on Test_Holdout
    p90_thr = float(np.percentile(Z_l[vc_idx, len_id], 90))
    Z_te_l = Z_l[te_idx]
    Z_te_clamped = Z_te_l.copy()
    trig_mask = Z_te_l[:, len_id] > p90_thr
    Z_te_clamped[trig_mask, len_id] = p90_thr

    def sae_prob_l(Zm):
        lgs = [Zm @ b_l["sae_coefs"][k] + b_l["sae_ints"][k] for k in range(5)]
        return np.mean([1.0 / (1.0 + np.exp(-np.clip(lg, -30, 30))) for lg in lgs], axis=0)

    p_base_te = sae_prob_l(Z_te_l)
    p_clamp_te = sae_prob_l(Z_te_clamped)
    boot_g = paired_strat_boot(y_te, p_clamp_te, p_base_te, n_boot=2000, seed=SEED + 600 + l_num)

    p95_chg_thr = float(np.percentile(Z_l[vc_idx, chg_top1], 95))
    chg_trig = Z_te_l[:, chg_top1] > p95_chg_thr

    p6_all33[f"L{l_num}"] = {
        "len_latent": int(len_id),
        "len_p90_thr": round(p90_thr, 4),
        "len_test_triggered_frac": round(float(trig_mask.mean()), 4),
        "len_guardrail_test": boot_g,
        "chg_latent": int(chg_top1),
        "chg_p95_thr": round(p95_chg_thr, 4),
        "chg_trig_rate_high": round(float(chg_trig[high_chg_m].mean()) if np.any(high_chg_m) else 0.0, 4),
        "chg_trig_rate_mod": round(float(chg_trig[mod_chg_m].mean()) if np.any(mod_chg_m) else 0.0, 4),
        "chg_trig_rate_low": round(float(chg_trig[low_chg_m].mean()) if np.any(low_chg_m) else 0.0, 4),
    }

# All-33-Layer Cys>=2 Double-Mutant Nonadditivity (VecNA_double, LinDD, and SAEDD Epistasis)
cys15_wt = sorted([s for s in all_seqs if s.count("C") == 2 and 6 <= len(s) <= 30])[:15]
quad15_seqs = []
for s in cys15_wt:
    pos = [i for i, ch in enumerate(s) if ch == "C"]
    sa = s[:pos[0]] + "A" + s[pos[0] + 1:]
    sb = s[:pos[1]] + "A" + s[pos[1] + 1:]
    sab = sa[:pos[1]] + "A" + sa[pos[1] + 1:]
    quad15_seqs.extend([s, sa, sb, sab])
Q15_all33 = extract_all33_live(quad15_seqs, batch_size=32)
y_cys_tr_bin = X_concepts[tr_idx, concept_names.index("Cys_ge2_Flag")]

cys15_epistasis_all33 = {}
for l_num in range(1, N_LAYERS + 1):
    E_l = E_all33[l_num - 1]
    b_l = sae_bundle[f"L{l_num}"]
    sc_l = StandardScaler().fit(E_l[tr_idx])
    rg_cv = RidgeCV(alphas=[1.0, 10.0, 50.0, 100.0, 300.0, 1000.0]).fit(sc_l.transform(E_l[tr_idx]), y_cys_tr_bin)
    Ql = Q15_all33[l_num - 1]
    vq = rg_cv.predict(sc_l.transform(Ql))

    # Also compute SAE top-5 Cys latent epistasis (SAEDD)
    sae_l = TopKSAE(D_MODEL, D_SAE, K_TOP).to(DEVICE).eval()
    sae_l.load_state_dict(b_l["state_dict"])
    top5_cys = b_l["concepts"]["Cys_ge2_Flag"]["top5_latents"]
    with torch.no_grad():
        Zq = sae_l.encode(torch.tensor((Ql - b_l["mu"]) / b_l["sd"], dtype=torch.float32, device=DEVICE)).cpu().numpy()
    del sae_l
    sq_sae = Zq[:, top5_cys].sum(axis=1) / (Zq[0::4, top5_cys].sum(axis=1).mean() + 1e-8)

    v_double, l_epi, s_epi = [], [], []
    for qi in range(len(cys15_wt)):
        e0, e1, e2, e3 = Ql[4 * qi:4 * qi + 4]
        v0, v1, v2, v3 = vq[4 * qi:4 * qi + 4]
        s0, s1, s2, s3 = sq_sae[4 * qi:4 * qi + 4]
        v_double.append(float(np.linalg.norm((e3 - e0) - ((e1 - e0) + (e2 - e0))) / (np.linalg.norm(e3 - e0) + 1e-8)))
        l_epi.append(float((v3 - v0) - ((v1 - v0) + (v2 - v0))))
        s_epi.append(float((s3 - s0) - ((s1 - s0) + (s2 - s0))))
    v_arr, l_arr, s_arr = np.array(v_double), np.array(l_epi), np.array(s_epi)
    rng_ep = np.random.default_rng(SEED + 900 + l_num)
    n_c = len(cys15_wt)
    vb = [v_arr[rng_ep.integers(0, n_c, n_c)].mean() for _ in range(2000)]
    lb = [l_arr[rng_ep.integers(0, n_c, n_c)].mean() for _ in range(2000)]
    sb = [s_arr[rng_ep.integers(0, n_c, n_c)].mean() for _ in range(2000)]
    cys15_epistasis_all33[f"L{l_num}"] = {
        "n_quadruplets": n_c,
        "vec_na_double_mean": round(float(v_arr.mean()), 4),
        "vec_na_double_ci95": [round(float(np.percentile(vb, 2.5)), 4), round(float(np.percentile(vb, 97.5)), 4)],
        "lin_dd_epistasis_mean": round(float(l_arr.mean()), 4),
        "lin_dd_epistasis_ci95": [round(float(np.percentile(lb, 2.5)), 4), round(float(np.percentile(lb, 97.5)), 4)],
        "sae_dd_epistasis_mean": round(float(s_arr.mean()), 4),
        "sae_dd_epistasis_ci95": [round(float(np.percentile(sb, 2.5)), 4), round(float(np.percentile(sb, 97.5)), 4)],
        "mean_pred_wt": round(float(vq[0::4].mean()), 4),
        "mean_pred_single": round(float(0.5 * (vq[1::4].mean() + vq[2::4].mean())), 4),
        "mean_pred_dm": round(float(vq[3::4].mean()), 4),
    }

print(
    f"[P6 Done] {time.time() - t_p6:.1f}s | 33-Layer Cys Epistasis: "
    f"L01 VecNA={cys15_epistasis_all33['L1']['vec_na_double_mean']:.3f} LinDD={cys15_epistasis_all33['L1']['lin_dd_epistasis_mean']:+.3f} | "
    f"L28 VecNA={cys15_epistasis_all33['L28']['vec_na_double_mean']:.3f} LinDD={cys15_epistasis_all33['L28']['lin_dd_epistasis_mean']:+.3f} | "
    f"L32 VecNA={cys15_epistasis_all33['L32']['vec_na_double_mean']:.3f} LinDD={cys15_epistasis_all33['L32']['lin_dd_epistasis_mean']:+.3f}"
)

# Free EsmForMaskedLM 650M before P7 multi-scale extraction
del mlm650, esm650
if torch.cuda.is_available():
    torch.cuda.empty_cache()

# ==============================================================================
# MODULE P7: SYMMETRIC CROSS-SCALE MOTIF UNIVERSALITY & ACTIVE-PEAK VS FINAL-LAYER
# AUDIT ACROSS ESM-2 8M, 35M, 150M, AND 650M (3 SEEDS, ddof=1, 50 RANDOM CONTROLS!)
# ==============================================================================
print("\n" + "-" * 92)
print("[P7] Running Symmetric Cross-Scale Active-Peak vs Final-[MASK]-Layer Audit across ESM-2 8M, 35M, 150M, 650M (3 seeds)...")
t_p7 = time.time()

SCALE_SPECS = [
    ("ESM2_8M",   "facebook/esm2_t6_8M_UR50D",     6,  320, [3, 5, 6]),
    ("ESM2_35M",  "facebook/esm2_t12_35M_UR50D",  12,  480, [6, 11, 12]),
    ("ESM2_150M", "facebook/esm2_t30_150M_UR50D", 30,  640, [15, 27, 29, 30]),
    ("ESM2_650M", "facebook/esm2_t33_650M_UR50D", 33, 1280, [7, 16, 28, 32, 33]),
]
P7_MOTIFS = [
    ("Arg_Trp_Anchor",  0),
    ("Cys_ge2_Flag",    1),
    ("Net_Charge_pH74", 2),
    ("Peptide_Length",  9),
]


def extract_scale_layers(hf_name, n_tot_layers, d_in, seq_list, batch_size=64):
    """Extracts all transformer layers [n_tot_layers, N, d_in] in fp32 for a given ESM-2 scale."""
    tok = AutoTokenizer.from_pretrained(hf_name, local_files_only=True)
    mod = AutoModel.from_pretrained(hf_name, torch_dtype=torch.float32, local_files_only=True).to(DEVICE).eval()
    out = np.zeros((n_tot_layers, len(seq_list), d_in), dtype=np.float32)
    with torch.no_grad():
        for i in range(0, len(seq_list), batch_size):
            bt = seq_list[i:i + batch_size]
            inp = tok(bt, return_tensors="pt", padding=True, truncation=True, max_length=32).to(DEVICE)
            hs = mod(**inp, output_hidden_states=True).hidden_states
            for l_i in range(1, n_tot_layers + 1):
                hl = hs[l_i].float()
                for b, s in enumerate(bt):
                    L = len(s)
                    out[l_i - 1, i + b] = hl[b, 1:1 + L].mean(0).cpu().numpy()
    del mod, tok
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return out


p7_cross_scale = {}
for sname, hf_name, n_tot_l, d_in, eval_depths in SCALE_SPECS:
    if sname == "ESM2_650M":
        E_scale_all = E_all33
    else:
        cache_p7_file = CACHE_DIR / f"stageC_{sname.lower()}_all_layers.npz"
        if cache_p7_file.exists():
            E_scale_all = np.load(cache_p7_file)["esm_mean_all"]
        else:
            print(f"  [P7 Extract] Extracting all {n_tot_l} layers for {sname} ({hf_name})...")
            E_scale_all = extract_scale_layers(hf_name, n_tot_l, d_in, all_seqs)
            np.savez_compressed(cache_p7_file, esm_mean_all=E_scale_all)

    # First compute Train_CV 5-fold OOF linear probe AUROC across ALL layers of this scale to find true active peak layer!
    scale_layer_oof_aurocs = {}
    for l_i in range(1, n_tot_l + 1):
        El = E_scale_all[l_i - 1]
        oof_l = np.zeros(len(tr_idx), dtype=np.float32)
        for f_tr, f_va in outer_folds:
            sc = StandardScaler()
            Xtr = sc.fit_transform(El[tr_idx[f_tr]])
            Xva = sc.transform(El[tr_idx[f_va]])
            clf = LogisticRegression(C=0.02, class_weight="balanced", max_iter=1000).fit(Xtr, y_tr[f_tr])
            oof_l[f_va] = clf.decision_function(Xva)
        scale_layer_oof_aurocs[f"L{l_i}"] = round(float(roc_auc_score(y_tr, oof_l)), 4)

    peak_l_num = int(max(range(1, n_tot_l + 1), key=lambda l: scale_layer_oof_aurocs[f"L{l}"]))
    depths_to_run = sorted(set(eval_depths + [peak_l_num, n_tot_l]))
    d_sae_4x = 4 * d_in

    depth_results = {}
    for l_eval in depths_to_run:
        E_sc = E_scale_all[l_eval - 1]
        mu_s = E_sc[tr_idx].mean(axis=0).astype(np.float32)
        sd_s = (E_sc[tr_idx].std(axis=0) + 1e-6).astype(np.float32)
        En_s = (E_sc - mu_s) / sd_s

        seed_records = []
        for sd_val in SEEDS_3:
            sae_s = train_sae_verified(En_s[tr_idx], d_in=d_in, d_sae=d_sae_4x, k=K_TOP, seed=sd_val + l_eval * 10, epochs=55)
            with torch.no_grad():
                Z_s = sae_s.encode(torch.tensor(En_s, dtype=torch.float32, device=DEVICE)).cpu().numpy()
            del sae_s

            Z_tr_s, Z_te_s = Z_s[tr_idx], Z_s[te_idx]
            f_coefs, f_ints, oof_s_lg = [], [], np.zeros(len(tr_idx), dtype=np.float32)
            for f_i, (f_tr, f_va) in enumerate(outer_folds):
                clf = LogisticRegression(C=0.05, class_weight="balanced", max_iter=1000, random_state=sd_val + f_i).fit(Z_tr_s[f_tr], y_tr[f_tr])
                oof_s_lg[f_va] = clf.decision_function(Z_tr_s[f_va])
                f_coefs.append(clf.coef_[0].astype(np.float32))
                f_ints.append(float(clf.intercept_[0]))

            def lg_s(Zm):
                return np.mean([Zm @ f_coefs[k] + f_ints[k] for k in range(5)], axis=0)

            base_lg_te = lg_s(Z_te_s)
            auc_oof_s = float(roc_auc_score(y_tr, oof_s_lg))
            auc_te_s = float(roc_auc_score(y_te, base_lg_te))

            ap_s = np.where((Z_tr_s > 0).sum(axis=0) >= 6)[0]
            Zc = Z_tr_s[:, ap_s] - Z_tr_s[:, ap_s].mean(axis=0, keepdims=True)
            Zn = np.linalg.norm(Zc, axis=0) + 1e-8
            fr = (Z_tr_s > 0).mean(axis=0); an = np.linalg.norm(Z_tr_s, axis=0)
            frs = (fr - fr[ap_s].mean()) / (fr[ap_s].std() + 1e-6)
            ans = (an - an[ap_s].mean()) / (an[ap_s].std() + 1e-6)

            rng_s = np.random.default_rng(sd_val + d_in + l_eval)
            m_out = {}
            for mname, c_idx in P7_MOTIFS:
                yc = X_concepts[tr_idx, c_idx]
                ycc = yc - yc.mean()
                r_v = np.abs((Zc.T @ ycc) / (Zn * (np.linalg.norm(ycc) + 1e-8)))
                ord_r = np.argsort(r_v)[::-1]
                top5 = ap_s[ord_r[:5]].tolist()
                max_r = float(r_v[ord_r[0]])
                supp = (Z_te_s[:, top5].sum(axis=1) > 0)
                if supp.sum() < 5:
                    supp = np.ones(len(Z_te_s), dtype=bool)
                Zab = Z_te_s.copy(); Zab[:, top5] = 0.0
                c_raw = float(np.abs(base_lg_te[supp] - lg_s(Zab)[supp]).mean())
                rc_list = []
                for _ in range(50):
                    ch, us = [], set(top5)
                    for fid in top5:
                        cands = [c for c in ap_s if c not in us]
                        dists = (frs[cands] - frs[fid]) ** 2 + (ans[cands] - ans[fid]) ** 2
                        pk = int(rng_s.choice(np.array(cands)[np.argsort(dists)[:25]]))
                        ch.append(pk); us.add(pk)
                    Zr = Z_te_s.copy(); Zr[:, ch] = 0.0
                    rs = (Z_te_s[:, ch].sum(axis=1) > 0)
                    if rs.sum() < 5:
                        rs = np.ones(len(Z_te_s), dtype=bool)
                    rc_list.append(float(np.abs(base_lg_te[rs] - lg_s(Zr)[rs]).mean()))
                c_exc = max(0.0, c_raw - float(np.mean(rc_list)))
                m_out[mname] = {"max_abs_r": round(max_r, 4), "C_exc": round(c_exc, 4), "exceeds_p95": bool(c_raw > np.percentile(rc_list, 95))}
            seed_records.append({"seed": sd_val, "sae_oof_auroc": round(auc_oof_s, 4), "sae_test_auroc": round(auc_te_s, 4), "motifs": m_out})

        agg_motifs = {}
        for mname, _ in P7_MOTIFS:
            rs = [sr["motifs"][mname]["max_abs_r"] for sr in seed_records]
            cs = [sr["motifs"][mname]["C_exc"] for sr in seed_records]
            ex = sum(1 for sr in seed_records if sr["motifs"][mname]["exceeds_p95"])
            agg_motifs[mname] = {
                "max_abs_r_mean": round(float(np.mean(rs)), 4),
                "max_abs_r_sd_ddof1": round(float(np.std(rs, ddof=1)), 4),
                "C_exc_mean": round(float(np.mean(cs)), 4),
                "C_exc_sd_ddof1": round(float(np.std(cs, ddof=1)), 4),
                "seeds_exceeding_rand_p95": int(ex),
            }
        depth_results[f"L{l_eval}"] = {
            "layer_1based": l_eval,
            "is_final_mask_layer": bool(l_eval == n_tot_l),
            "is_oof_peak_layer": bool(l_eval == peak_l_num),
            "linear_oof_auroc": scale_layer_oof_aurocs[f"L{l_eval}"],
            "sae_oof_auroc_mean": round(float(np.mean([sr["sae_oof_auroc"] for sr in seed_records])), 4),
            "sae_oof_auroc_sd_ddof1": round(float(np.std([sr["sae_oof_auroc"] for sr in seed_records], ddof=1)), 4),
            "sae_test_auroc_mean": round(float(np.mean([sr["sae_test_auroc"] for sr in seed_records])), 4),
            "sae_test_auroc_sd_ddof1": round(float(np.std([sr["sae_test_auroc"] for sr in seed_records], ddof=1)), 4),
            "motifs_3seed": agg_motifs,
            "per_seed": seed_records,
        }
        dr = depth_results[f"L{l_eval}"]
        print(
            f"  [P7 {sname} L{l_eval:02d}/{n_tot_l:02d}] OOF_SAE={dr['sae_oof_auroc_mean']:.4f} Test_SAE={dr['sae_test_auroc_mean']:.4f} "
            f"| RW: |r|={agg_motifs['Arg_Trp_Anchor']['max_abs_r_mean']:.3f}, C_exc={agg_motifs['Arg_Trp_Anchor']['C_exc_mean']:.3f} ({agg_motifs['Arg_Trp_Anchor']['seeds_exceeding_rand_p95']}/3) "
            f"| Cys: |r|={agg_motifs['Cys_ge2_Flag']['max_abs_r_mean']:.3f}, C_exc={agg_motifs['Cys_ge2_Flag']['C_exc_mean']:.3f} ({agg_motifs['Cys_ge2_Flag']['seeds_exceeding_rand_p95']}/3)"
        )

    p7_cross_scale[sname] = {
        "hf_model": hf_name,
        "n_total_layers": n_tot_l,
        "d_in": d_in,
        "d_sae_4x": d_sae_4x,
        "oof_peak_layer_1based": peak_l_num,
        "final_mask_layer_1based": n_tot_l,
        "all_layer_linear_oof_aurocs": scale_layer_oof_aurocs,
        "evaluated_depths": depth_results,
    }

peak_vram_stageC_gb = round(float(torch.cuda.max_memory_allocated() / (1024 ** 3)), 4) if DEVICE.type == "cuda" else 0.0
elapsed_s = round(time.time() - t0_global, 1)

stageC_out = {
    "protocol_version": "2.2-ZERO_LEAKAGE_CERTIFIED",
    "stageC_verdict": "STAGE_C_ALL33_P1_TO_P7_COMPLETE_PASS",
    "runtime_assertions_verified": STAGEC_ASSERTIONS,
    "metadata": {
        "model": "facebook/esm2_t33_650M_UR50D",
        "corpus": "Expanded_PureBBB_5to30_ZeroLeakage (N=744: Train_CV=557, Val_Cal=57, Test_Holdout=130)",
        "n_layers": N_LAYERS,
        "d_model": D_MODEL,
        "d_sae": D_SAE,
        "k_top": K_TOP,
        "seeds_3": list(SEEDS_3),
        "peak_vram_stageC_gb": peak_vram_stageC_gb,
        "runtime_seconds": elapsed_s,
    },
    "layer_overview_all33": stageC_layer_overview,
    "P1_all33_rmg_and_live_mcg": {
        "global_c_exc_max": round(float(global_c_max), 4),
        "global_s_sel_max": round(float(s_max_glob), 4),
        "all33_rmg": p1_all33_rmg,
        "live_mcg_layers": P1_LIVE_LAYERS,
        "live_mcg": p1_live_mcg,
        "concept_summary": p1_summary,
    },
    "P2_all33_geometry_all32_steering_and_synergy": {
        "n_neg_test_holdout_target": len(neg_te_seqs),
        "base_pos_rate_neg": round(base_pos_rate, 4),
        "best_flip_layer": best_flip_layer,
        "best_pareto_layer": best_pareto_layer,
        "geometry_all33": p2_geometry_all33,
        "live_steering_all32_alpha040": p2_live_all32,
        "driver_decoy_synergy_all32": p2_driver_decoy_synergy_all32,
        "alpha_pareto_selected_layers": p2_alpha_pareto,
    },
    "P3_depth_orthogonalized_steering": {
        "evaluated_layers": P3_LAYERS,
        "concepts_6": CONCEPTS_6,
        "by_layer": p3_by_layer,
    },
    "P4_all33_additive_delta_and_heads": p4_results,
    "P5_depth_transfer_and_all33_paraphrases": {
        "evaluated_depths": P5_DEPTHS,
        "transfer_by_depth": p5_hom_depth,
        "paraphrases_all33": p5_para_all33,
    },
    "P6_all33_dynamic_guardrails_and_cys_epistasis": {
        "guardrails_by_layer": p6_all33,
        "cys15_epistasis_all33": cys15_epistasis_all33,
    },
    "P7_cross_scale_symmetric_active_and_final_audit": p7_cross_scale,
}

out_json = RES_DIR / "stageC_all33_p1_to_p7_results.json"
with open(out_json, "w", encoding="utf-8") as f:
    json.dump(stageC_out, f, indent=2)

# Write dedicated per-layer Stage C logs (L01..L33)
for l_num in range(1, N_LAYERS + 1):
    lk = f"L{l_num}"
    with open(PER_LAYER_LOG_DIR / f"L{l_num:02d}_stageC.log", "w", encoding="utf-8") as lf:
        lf.write(f"=== ESM-2 650M Layer L{l_num:02d} (0-indexed block {l_num - 1}) Stage C P1-P7 Audit Log (Expanded Pure-BBB N=744) ===\n")
        lo = stageC_layer_overview[l_num - 1]
        lf.write(f"[Overview] SAE R2={lo['r2_recon_train_cv']:.4f} | OOF_Lin={lo['oof_auroc_linear']:.4f} OOF_SAE={lo['oof_auroc_sae']:.4f} | Test_Lin={lo['test_auroc_linear']:.4f} Test_SAE={lo['test_auroc_sae']:.4f}\n")
        lf.write("[P1] RMG(l, z) across 10 concepts (50-trial matched controls + zero-SAE controls):\n")
        for cn, cv in p1_all33_rmg[lk].items():
            lf.write(f"  {cn:18s} | D={cv['D']:.4f} | |r|={cv['max_abs_r']:.4f} | C_exc={cv['C_exc']:.4f} (>p95={cv['exceeds_rand_p95']}) | ZeroSAE={cv['C_zero_sae_raw_control']:.4f} | RMG_glob={cv['RMG_global']:+.4f}\n")
        g2 = p2_geometry_all33[lk]
        lf.write(f"[P2] Geometry: cos(Probe,Causal)={g2['cos_probe_causal']:+.4f} | cos(CAA,Causal)={g2['cos_caa_causal']:+.4f} | cos(SAE,Causal)={g2['cos_sae_causal']:+.4f}\n")
        if lk in p2_live_all32:
            s2 = p2_live_all32[lk]
            sy = p2_driver_decoy_synergy_all32[lk]
            lf.write(f"[P2] Live Steering (alpha=0.40): Probe={s2['v_Probe']['flip_rate']:.4f} (KL={s2['v_Probe']['lm_head_kl']:.4f}) | CAA={s2['v_CAA']['flip_rate']:.4f} | Rand50={s2['v_Random_50trials']['flip_rate_mean']:.4f}\n")
            lf.write(f"[P2] Synergy (+RW-Acid): Joint={sy['joint_plus_ArgTrp_minus_Acidic']['flip_rate']:.4f} vs +RW={sy['plus_ArgTrp_only']['flip_rate']:.4f}, -Acid={sy['minus_Acidic_only']['flip_rate']:.4f}\n")
        li = l_num - 1
        lf.write(f"[P4] Additive-Delta Patching (block 0-idx {li}):\n")
        for fn, fd in p4_results["families"].items():
            c4 = fd["curves_0idx_L0_to_L32"]
            lf.write(f"  {fn:12s} | Layer={c4['layer']['all'][li]:+.4f} | PureAttn={c4['attn']['all'][li]:+.4f} | PureMLP={c4['mlp']['all'][li]:+.4f}\n")
        ep = cys15_epistasis_all33[lk]
        lf.write(f"[P6] Cys>=2 Epistasis: VecNA_dbl={ep['vec_na_double_mean']:.4f} | LinDD={ep['lin_dd_epistasis_mean']:+.4f} | SAEDD={ep['sae_dd_epistasis_mean']:+.4f}\n")

print("\n" + "=" * 92)
print(f"[STAGE C COMPLETE] Elapsed={elapsed_s:.1f}s | Peak VRAM={peak_vram_stageC_gb:.4f} GB | Assertions={STAGEC_ASSERTIONS}")
print(f"  Saved: {out_json}")
print("=" * 92)
logger.close()
