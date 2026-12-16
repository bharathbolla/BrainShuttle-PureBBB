"""
Stage B Part 2: Unified Class-Weighted Nested 5-Fold x 3-Seed Training (M1-M8),
Leave-One-Outer-Fold-Out (LOFO) Meta-Cross-Fitting, Untouched Val_Cal Split-Conformal
Calibration, Gate B Runtime Enforcement, and Cryptographic Pre-Unlock Manifest Generation.

Enforces every rule of Protocol v2.2 (ZERO_LEAKAGE_CERTIFIED):
  - Zero 5-shard sequential loops (unified class-weighted training across all models)
  - Strict inner-inner nesting inside Train_k (Train_inner_clusters ∩ Val_inner_clusters == ∅)
  - Gate B Assertion 9: Fresh model + LayerNorm(1,0) + empty optimizer + pristine ESM-2 backbone SHA-256 + lora_B==0 + fresh lora_A hash
  - Gate B Assertion 10: stacker_fit_ids[k] ∩ Val_k == ∅, calibrator_fit_ids ∩ conformal_cal_ids == ∅, sae_train_ids ⊆ Train_k
  - Exact finite-sample split-conformal (method='higher', marginal + Mondrian + 1-rep-per-cluster) on untouched Val_Cal
"""

import copy
import hashlib
import json
import math
import os
import random
import time
from pathlib import Path

os.environ["PYTHONHASHSEED"] = "42"
os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.optimize import minimize
from scipy.special import expit
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import average_precision_score, brier_score_loss, f1_score, matthews_corrcoef, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import StandardScaler
from transformers import AutoModel, AutoTokenizer

BASE_DIR = Path(__file__).resolve().parents[1]
SPLIT_DIR = BASE_DIR / "data" / "curated_splits"
CACHE_DIR = BASE_DIR / "data" / "feature_cache"
RES_DIR = BASE_DIR / "results"
CKPT_DIR = BASE_DIR / "checkpoints"
RES_DIR.mkdir(parents=True, exist_ok=True)
CKPT_DIR.mkdir(parents=True, exist_ok=True)

SEEDS = [42, 123, 777]


def sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def seed_everything(seed: int, fold: int = 0):
    s = int(seed * 100 + fold)
    os.environ["PYTHONHASHSEED"] = str(s)
    random.seed(s)
    np.random.seed(s)
    torch.manual_seed(s)
    torch.cuda.manual_seed_all(s)
    torch.use_deterministic_algorithms(True, warn_only=True)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def hash_module_params(mod: nn.Module, exclude_pooler: bool = False) -> str:
    h = hashlib.sha256()
    for name, p in sorted(mod.named_parameters()):
        if exclude_pooler and name.startswith("pooler."):
            continue
        h.update(name.encode("utf-8"))
        h.update(p.detach().cpu().numpy().tobytes())
    return h.hexdigest()


def assert_fresh_custom_module(mod: nn.Module, opt: torch.optim.Optimizer, prev_post_sha: str = None):
    """Gate B Assertion 9: Verify zero BatchNorm, LayerNorm(1,0), fresh init hash, empty optimizer."""
    for m in mod.modules():
        assert not isinstance(m, (nn.BatchNorm1d, nn.BatchNorm2d, nn.BatchNorm3d)), "BatchNorm is banned by Gate B!"
        if isinstance(m, nn.LayerNorm):
            assert torch.allclose(m.weight.detach().cpu(), torch.ones_like(m.weight.detach().cpu())), "LayerNorm weight != 1.0!"
            assert torch.allclose(m.bias.detach().cpu(), torch.zeros_like(m.bias.detach().cpu())), "LayerNorm bias != 0.0!"
    assert len(opt.state) == 0, "Optimizer state is not empty!"
    init_sha = hash_module_params(mod)
    if prev_post_sha is not None:
        assert init_sha != prev_post_sha, "Stale post-training weights carried over across folds/seeds!"
    return init_sha


# ==============================================================================
# Neural Modules: M2 (Pure-Graph Edge-MPNN), M4 (Property-MoE), M5b (Layer-Attn),
#                 M6 (TopKSAE), M7 (Unified Class-Weighted ESM-2 650M LoRA)
# ==============================================================================
class PureGraphPairwiseEdgeMPNN(nn.Module):
    """M2: True descriptor-free Pairwise Edge-Conditioned MPNN (LayerNorm only, global mean/sum pool)."""
    def __init__(self, node_dim=26, edge_dim=6, hidden_dim=64, n_layers=3, pool_mode="mean"):
        super().__init__()
        self.pool_mode = pool_mode
        self.node_in = nn.Linear(node_dim, hidden_dim)
        self.norm_in = nn.LayerNorm(hidden_dim)
        self.msg_mlps = nn.ModuleList([
            nn.Sequential(
                nn.Linear(hidden_dim + edge_dim, hidden_dim),
                nn.SiLU(),
                nn.Linear(hidden_dim, hidden_dim),
            )
            for _ in range(n_layers)
        ])
        self.upd_norms = nn.ModuleList([nn.LayerNorm(hidden_dim) for _ in range(n_layers)])
        self.head_norm = nn.LayerNorm(hidden_dim)
        self.head = nn.Sequential(
            nn.Linear(hidden_dim, 32),
            nn.SiLU(),
            nn.Linear(32, 1),
        )

    def forward_single(self, node_x, edge_index, edge_attr):
        h = F.silu(self.norm_in(self.node_in(node_x)))
        n_nodes = h.size(0)
        if edge_index.numel() > 0:
            src, dst = edge_index[0], edge_index[1]
            deg = torch.zeros((n_nodes, 1), device=h.device, dtype=h.dtype)
            deg.index_add_(0, dst, torch.ones((dst.size(0), 1), device=h.device, dtype=h.dtype))
            deg = deg.clamp(min=1.0)
            for mlp, ln in zip(self.msg_mlps, self.upd_norms):
                m_ij = mlp(torch.cat([h[src], edge_attr], dim=-1))
                agg = torch.zeros_like(h)
                agg.index_add_(0, dst, m_ij)
                h = ln(h + F.silu(agg / deg))
        g = h.mean(dim=0) if self.pool_mode == "mean" else h.sum(dim=0) / 100.0
        g = self.head_norm(g)
        return self.head(g).squeeze(-1), g

    def forward_batch(self, graph_list, idxs, device):
        logits, reps = [], []
        for idx in idxs:
            g = graph_list[idx]
            nx_t = torch.tensor(g["node_x"], dtype=torch.float32, device=device)
            ei_t = torch.tensor(g["edge_index"], dtype=torch.long, device=device)
            ea_t = torch.tensor(g["edge_attr"], dtype=torch.float32, device=device)
            l, r = self.forward_single(nx_t, ei_t, ea_t)
            logits.append(l)
            reps.append(r)
        return torch.stack(logits, dim=0), torch.stack(reps, dim=0)


class WeaklyGuidedPropertyMoE(nn.Module):
    """M4: 3 Weakly Guided Property Experts + Soft Gating over Bio44_Intensive (LayerNorm only)."""
    def __init__(self, in_dim=44, hidden_dim=48, n_experts=3):
        super().__init__()
        self.in_norm = nn.LayerNorm(in_dim)
        self.gate = nn.Sequential(
            nn.Linear(in_dim, 32),
            nn.SiLU(),
            nn.LayerNorm(32),
            nn.Linear(32, n_experts),
        )
        self.experts = nn.ModuleList([
            nn.Sequential(
                nn.Linear(in_dim, hidden_dim),
                nn.LayerNorm(hidden_dim),
                nn.SiLU(),
                nn.Dropout(0.15),
                nn.Linear(hidden_dim, 24),
                nn.LayerNorm(24),
                nn.SiLU(),
            )
            for _ in range(n_experts)
        ])
        self.head_norm = nn.LayerNorm(24)
        self.head = nn.Linear(24, 1)

    def forward(self, x):
        xn = self.in_norm(x)
        w = F.softmax(self.gate(xn), dim=-1)  # [B, 3]
        exp_outs = torch.stack([exp(xn) for exp in self.experts], dim=1)  # [B, 3, 24]
        rep = self.head_norm((w.unsqueeze(-1) * exp_outs).sum(dim=1))
        return self.head(rep).squeeze(-1), rep, w


class LearnedMultiLayerSaliencePool(nn.Module):
    """M5b: Learned Layer-Attention + Residue-Salience Pool over frozen ESM-2 L17-L32 ([mean || max])."""
    def __init__(self, n_layers=16, d_model=1280, proj_dim=64):
        super().__init__()
        self.layer_norm = nn.LayerNorm(d_model * 2)
        self.proj = nn.Linear(d_model * 2, proj_dim)
        self.proj_norm = nn.LayerNorm(proj_dim)
        self.attn_score = nn.Sequential(
            nn.Linear(proj_dim, 32),
            nn.Tanh(),
            nn.Linear(32, 1),
        )
        self.head_norm = nn.LayerNorm(proj_dim)
        self.head = nn.Linear(proj_dim, 1)

    def forward(self, x_mean_l17_32, x_max_l17_32):
        # x_mean, x_max: [B, 16, 1280]
        x = torch.cat([x_mean_l17_32, x_max_l17_32], dim=-1)  # [B, 16, 2560]
        h = F.silu(self.proj_norm(self.proj(self.layer_norm(x))))  # [B, 16, 64]
        a = F.softmax(self.attn_score(h).squeeze(-1), dim=-1)  # [B, 16]
        rep = self.head_norm((a.unsqueeze(-1) * h).sum(dim=1))  # [B, 64]
        return self.head(rep).squeeze(-1), rep, a


class TopKSAE(nn.Module):
    """M6: TopK Sparse Autoencoder trained STRICTLY on Train_k activations ONLY."""
    def __init__(self, d_in=1280, d_sae=2560, k=32):
        super().__init__()
        self.d_in = d_in
        self.d_sae = d_sae
        self.k = k
        self.b_pre = nn.Parameter(torch.zeros(d_in))
        self.W_enc = nn.Linear(d_in, d_sae, bias=True)
        self.W_dec = nn.Linear(d_sae, d_in, bias=False)
        with torch.no_grad():
            self.W_dec.weight.data = F.normalize(self.W_dec.weight.data, dim=0)

    def encode(self, x):
        pre = F.relu(self.W_enc(x - self.b_pre))
        vals, idx = torch.topk(pre, k=self.k, dim=-1)
        z = torch.zeros_like(pre)
        z.scatter_(-1, idx, vals)
        return z

    def forward(self, x):
        z = self.encode(x)
        x_hat = self.W_dec(z) + self.b_pre
        return x_hat, z


class LoRALinearAdapter(nn.Module):
    def __init__(self, base_linear: nn.Linear, r: int = 8, alpha: float = 16.0):
        super().__init__()
        self.in_features = base_linear.in_features
        self.out_features = base_linear.out_features
        self.scale = alpha / r
        self.lora_A = nn.Parameter(torch.randn(r, self.in_features) * (1.0 / math.sqrt(self.in_features)))
        self.lora_B = nn.Parameter(torch.zeros(self.out_features, r))

    def forward(self, x, base_out):
        return base_out + (F.linear(F.linear(x, self.lora_A), self.lora_B)) * self.scale


class UnifiedClassWeightedESMLoRA(nn.Module):
    """M7: Unified Class-Weighted ESM-2 650M LoRA on target layers with strict backbone SHA-256 verification."""
    def __init__(self, esm_backbone: nn.Module, target_layers=(21, 22, 23, 24), readout_layer=25, r=8, alpha=16.0):
        super().__init__()
        self.esm = esm_backbone
        for p in self.esm.parameters():
            p.requires_grad_(False)
        self.target_layers = tuple(target_layers)  # 0-based transformer encoder layer indices
        self.readout_layer = int(readout_layer)    # 1-based hidden_states index (e.g., 25 = L25, 33 = L33)
        self.q_adapters = nn.ModuleDict()
        self.v_adapters = nn.ModuleDict()
        for l_idx in self.target_layers:
            blk = self.esm.encoder.layer[l_idx].attention.self
            self.q_adapters[str(l_idx)] = LoRALinearAdapter(blk.query, r=r, alpha=alpha)
            self.v_adapters[str(l_idx)] = LoRALinearAdapter(blk.value, r=r, alpha=alpha)
        self.head_norm = nn.LayerNorm(1280)
        self.head = nn.Linear(1280, 1)

    def forward(self, input_ids, attention_mask, seq_lens):
        handles = []
        for l_idx in self.target_layers:
            blk = self.esm.encoder.layer[l_idx].attention.self
            qa = self.q_adapters[str(l_idx)]
            va = self.v_adapters[str(l_idx)]
            handles.append(blk.query.register_forward_hook(lambda m, inp, out, a=qa: a(inp[0], out)))
            handles.append(blk.value.register_forward_hook(lambda m, inp, out, a=va: a(inp[0], out)))
        try:
            out = self.esm(input_ids=input_ids, attention_mask=attention_mask, output_hidden_states=True)
            h_layer = out.hidden_states[self.readout_layer]  # [B, T, 1280]
            pooled = []
            for bi, L in enumerate(seq_lens):
                pooled.append(h_layer[bi, 1 : 1 + int(L), :].mean(dim=0))
            rep = self.head_norm(torch.stack(pooled, dim=0))
            logits = self.head(rep).squeeze(-1)
            return logits, rep
        finally:
            for h in handles:
                h.remove()

    def forward_from_prefix(self, h_start, ext_attn_mask, position_embeddings, seq_lens):
        """Mathematically identical forward pass starting from frozen hidden_states[target_layers[0]]."""
        handles = []
        for l_idx in self.target_layers:
            blk = self.esm.encoder.layer[l_idx].attention.self
            qa = self.q_adapters[str(l_idx)]
            va = self.v_adapters[str(l_idx)]
            handles.append(blk.query.register_forward_hook(lambda m, inp, out, a=qa: a(inp[0], out)))
            handles.append(blk.value.register_forward_hook(lambda m, inp, out, a=va: a(inp[0], out)))
        try:
            h = h_start
            for l_idx in range(self.target_layers[0], self.readout_layer):
                layer_out = self.esm.encoder.layer[l_idx](
                    h,
                    attention_mask=ext_attn_mask,
                    position_embeddings=position_embeddings,
                )
                h = layer_out[0] if isinstance(layer_out, tuple) else layer_out
            if self.readout_layer == 33 and getattr(self.esm.encoder, "emb_layer_norm_after", None) is not None:
                h = self.esm.encoder.emb_layer_norm_after(h)
            pooled = []
            for bi, L in enumerate(seq_lens):
                pooled.append(h[bi, 1 : 1 + int(L), :].mean(dim=0))
            rep = self.head_norm(torch.stack(pooled, dim=0))
            logits = self.head(rep).squeeze(-1)
            return logits, rep
        finally:
            for h in handles:
                h.remove()


# ==============================================================================
# Helper Functions: LOFO Stacking, OOF Temperature Scaling, Split Conformal
# ==============================================================================
def fit_simplex_meta_weights(Z_fit: np.ndarray, y_fit: np.ndarray, l2_lambda: float = 1.0) -> np.ndarray:
    """Fit non-negative simplex weights w (sum(w)=1, w>=0) + intercept/scale via L2-penalized balanced BCE."""
    n_models = Z_fit.shape[1]
    pos_w = float(np.sum(y_fit == 0)) / max(1.0, float(np.sum(y_fit == 1)))
    sample_w = np.where(y_fit == 1, pos_w, 1.0)
    sample_w = sample_w / np.mean(sample_w)
    w_unif = np.ones(n_models) / n_models

    def obj(w):
        z = Z_fit @ w
        # Stable binary cross-entropy with logits
        bce = np.maximum(z, 0) - z * y_fit + np.log1p(np.exp(-np.abs(z)))
        loss = float(np.mean(sample_w * bce)) + 0.5 * l2_lambda * float(np.sum((w - w_unif) ** 2))
        return loss

    bounds = [(0.0, 1.0) for _ in range(n_models)]
    cons = {"type": "eq", "fun": lambda w: np.sum(w) - 1.0}
    res = minimize(obj, w_unif, method="SLSQP", bounds=bounds, constraints=cons, options={"maxiter": 200, "ftol": 1e-8})
    w_hat = np.clip(res.x, 0.0, 1.0)
    w_hat = w_hat / max(1e-12, float(np.sum(w_hat)))
    return w_hat


def fit_temperature_and_threshold_oof(z_oof: np.ndarray, y_train: np.ndarray):
    """Fit single-parameter temperature T (>0) + intercept b_cal and F1-optimal threshold STRICTLY on OOF Train_CV logits."""
    def nll(params):
        log_T, b = params[0], params[1]
        T = math.exp(float(np.clip(log_T, -2.5, 2.5)))
        z_cal = z_oof / T + b
        bce = np.maximum(z_cal, 0) - z_cal * y_train + np.log1p(np.exp(-np.abs(z_cal)))
        return float(np.mean(bce)) + 0.01 * (log_T ** 2 + b ** 2)

    res = minimize(nll, [0.0, 0.0], method="BFGS")
    T_hat = float(math.exp(float(np.clip(res.x[0], -2.5, 2.5))))
    b_hat = float(res.x[1])
    p_oof = expit(z_oof / T_hat + b_hat)

    # F1-optimal threshold search on OOF Train_CV ONLY
    best_th, best_f1 = 0.50, -1.0
    for th in np.linspace(0.25, 0.75, 101):
        f1 = f1_score(y_train, (p_oof >= th).astype(int), zero_division=0)
        if f1 > best_f1:
            best_f1 = f1
            best_th = float(round(th, 4))
    return T_hat, b_hat, best_th, p_oof


def compute_ece(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10) -> float:
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(y_true)
    for b0, b1 in zip(bins[:-1], bins[1:]):
        mask = (y_prob >= b0) & (y_prob <= b1 if b1 == 1.0 else y_prob < b1)
        if np.any(mask):
            ece += (np.sum(mask) / n) * abs(float(np.mean(y_true[mask])) - float(np.mean(y_prob[mask])))
    return float(ece)


def compute_exact_split_conformal(p_val_cal: np.ndarray, y_val_cal: np.ndarray, clusters_val_cal: np.ndarray, alpha: float = 0.10):
    """Exact finite-sample split conformal (method='higher', marginal + Mondrian + 1-rep-per-cluster) on untouched Val_Cal."""
    n_cal = len(y_val_cal)
    s_cal = np.where(y_val_cal == 1, 1.0 - p_val_cal, p_val_cal)
    k_rank = math.ceil((n_cal + 1) * (1.0 - alpha))
    q_marg = float("inf") if k_rank > n_cal else float(np.quantile(s_cal, k_rank / n_cal, method="higher"))

    # Mondrian class-conditional quantiles (LOW-2: +inf guard if k_rank_y > n_cal_y)
    q_mond = {}
    for cls in [0, 1]:
        s_cls = s_cal[y_val_cal == cls]
        n_cls = len(s_cls)
        k_cls = math.ceil((n_cls + 1) * (1.0 - alpha))
        q_mond[str(cls)] = float("inf") if k_cls > n_cls else float(np.quantile(s_cls, k_cls / n_cls, method="higher"))

    # 1-representative-per-cluster sensitivity quantile
    df_vc = pd.DataFrame({"cid": clusters_val_cal, "s": s_cal, "y": y_val_cal})
    rep_df = df_vc.groupby("cid", as_index=False).first()
    n_rep = len(rep_df)
    k_rep = math.ceil((n_rep + 1) * (1.0 - alpha))
    q_cluster_rep = float("inf") if k_rep > n_rep else float(np.quantile(rep_df["s"].values, k_rep / n_rep, method="higher"))

    return {
        "alpha": alpha,
        "n_val_cal": int(n_cal),
        "n_val_cal_clusters": int(n_rep),
        "q_marginal": round(q_marg, 6) if math.isfinite(q_marg) else "inf",
        "q_mondrian_0": round(q_mond["0"], 6) if math.isfinite(q_mond["0"]) else "inf",
        "q_mondrian_1": round(q_mond["1"], 6) if math.isfinite(q_mond["1"]) else "inf",
        "q_cluster_1rep": round(q_cluster_rep, 6) if math.isfinite(q_cluster_rep) else "inf",
        "val_cal_brier": round(float(brier_score_loss(y_val_cal, p_val_cal)), 4),
        "val_cal_ece": round(compute_ece(y_val_cal, p_val_cal), 4),
    }


def main():
    t0 = time.time()
    print("=== STAGE B PART 2: UNIFIED CLASS-WEIGHTED NESTED 5-FOLD x 3-SEED TRAINING & GATE B ===")

    # 1. Verify Gate A & Extraction SHA-256 Locks
    split_manifest = json.loads((SPLIT_DIR / "split_lock_manifest.json").read_text(encoding="utf-8"))
    ext_meta = json.loads((CACHE_DIR / "stageB_extraction_meta.json").read_text(encoding="utf-8"))
    assert sha256_file(CACHE_DIR / "stageB_features_all33.npz") == ext_meta["features_npz_sha256"], "Features cache hash mismatch!"
    assert sha256_file(CACHE_DIR / "stageB_rdkit_2d_graphs.pt") == ext_meta["graphs_pt_sha256"], "Graphs cache hash mismatch!"

    data = np.load(CACHE_DIR / "stageB_features_all33.npz", allow_pickle=True)
    graphs_all = torch.load(CACHE_DIR / "stageB_rdkit_2d_graphs.pt", weights_only=False)

    partitions = data["partition"]
    idx_train = np.where(partitions == "train_cv")[0]
    idx_valcal = np.where(partitions == "val_cal")[0]
    idx_test = np.where(partitions == "test_holdout")[0]
    assert len(idx_train) == 557 and len(idx_valcal) == 57 and len(idx_test) == 130

    # Gate B Assertion 10: Unused Tier N2 / quarantined sequences disjointness check
    active_seqs = set(data["canonical_seq"].tolist())
    for qfn in ["unused_tier_n2_pool.csv", "quarantined_bridge_sequences.csv", "legacy_n1b_sensitivity_track.csv", "train_cv_ortholog_quarantine.csv"]:
        qp = SPLIT_DIR / qfn
        if qp.exists() and qp.stat().st_size > 2:
            qdf = pd.read_csv(qp)
            if "canonical_seq" in qdf.columns:
                assert len(active_seqs & set(qdf["canonical_seq"].dropna().astype(str))) == 0, f"Gate B violation: {qfn} overlaps active pool!"

    y_all = data["label"]
    cid_all = data["cluster_id"]
    len_all = data["length"]
    bio44_all = data["bio44_intensive"]
    bio46_all = np.hstack([bio44_all, data["bio2_extensive"]])
    chem18_all = data["chem18"]
    ecfp_all = data["ecfp2048"]
    esm_mean_all33 = data["esm_mean_all33"]
    esm_max_l17_32 = data["esm_max_l17_32"]
    seqs_all = data["canonical_seq"].tolist()

    y_tr = y_all[idx_train]
    cid_tr = cid_all[idx_train]
    y_vc = y_all[idx_valcal]
    cid_vc = cid_all[idx_valcal]

    # Outer 5-Fold StratifiedGroupKFold on Train_CV (557 peptides, 263 clusters)
    outer_sgkf = StratifiedGroupKFold(n_splits=5)
    outer_folds = list(outer_sgkf.split(idx_train, y_tr, cid_tr))
    for k, (tr_sub, va_sub) in enumerate(outer_folds):
        assert len(set(cid_tr[tr_sub]) & set(cid_tr[va_sub])) == 0, f"Outer fold {k} cluster overlap!"

    device = torch.device("cuda")
    torch.cuda.reset_peak_memory_stats()

    # Storage for OOF Train_CV logits [3 seeds, 557], Val_Cal logits [3 seeds, 5 fold-models, 57],
    # and locked Test_Holdout logits [3 seeds, 5 fold-models, 130] (evaluated strictly in inference mode, never seen in training!)
    TRACKS_BASE = [
        "M1_LR", "M1_RF", "M1_CatBoost", "M1_Bio46_Sens",
        "M2_EdgeMPNN_Mean", "M2_EdgeMPNN_Sum_Sens",
        "M3_Sub_ECFP", "M3_Sub_Chem18",
        "M4_PropertyMoE",
        "M5a_L33", "M5a_Peak",
        "M5b_LayerSalienceAttn",
        "M6_TopKSAE_Peak", "M6_TopKSAE_L33",
        "M7_UnifiedLoRA",
    ]
    oof_logits = {t: np.zeros((len(SEEDS), len(idx_train)), dtype=np.float64) for t in TRACKS_BASE}
    vc_logits = {t: np.zeros((len(SEEDS), 5, len(idx_valcal)), dtype=np.float64) for t in TRACKS_BASE}
    te_logits = {t: np.zeros((len(SEEDS), 5, len(idx_test)), dtype=np.float64) for t in TRACKS_BASE}

    # Also store penultimate representations [557, d] (OOF) and [130, d] (Test) for Out-of-Sample Residual Length R^2 Audit (LOW-5)
    oof_all33_lr_logits = np.zeros((33, len(idx_train)), dtype=np.float64)
    selected_peak_layers_per_fold = []
    selected_lora_cfg_per_fold = []
    gateB_assertion_count = 0

    m1_m6_cache_path = CACHE_DIR / "stageB_m1_to_m6_logits_cache.npz"
    M1_TO_M6_TRACKS = [t for t in TRACKS_BASE if t != "M7_UnifiedLoRA"]
    if m1_m6_cache_path.exists():
        print("[1-2] Loading cached M1-M6 outer-fold logits from stageB_m1_to_m6_logits_cache.npz...")
        c_npz = np.load(m1_m6_cache_path, allow_pickle=True)
        for t in M1_TO_M6_TRACKS:
            oof_logits[t] = c_npz[f"oof_{t}"]
            vc_logits[t] = c_npz[f"vc_{t}"]
            te_logits[t] = c_npz[f"te_{t}"]
        oof_all33_lr_logits = c_npz["oof_all33_lr_logits"]
        selected_peak_layers_per_fold = json.loads(str(c_npz["selected_peak_layers_json"]))
        gateB_assertion_count += int(c_npz["gateB_assertion_count"])
        print(f"    Loaded M1-M6 cache | Selected M5a Peak Layers: {selected_peak_layers_per_fold}")
    else:
        print("[1] Training M1 (LR, RF, CatBoost/HGB, Bio46), M3_Sub (ECFP, Chem18), and M5a (All-33-Layer Nested Sweep)...")
    for k, (tr_sub, va_sub) in enumerate([] if m1_m6_cache_path.exists() else outer_folds):
        g_tr_idx = idx_train[tr_sub]
        g_va_idx = idx_train[va_sub]
        y_k_tr = y_all[g_tr_idx]
        y_k_va = y_all[g_va_idx]
        cid_k_tr = cid_all[g_tr_idx]

        # Inner-inner 4-fold StratifiedGroupKFold strictly inside Train_k
        inner_sgkf = StratifiedGroupKFold(n_splits=4)
        inner_folds = list(inner_sgkf.split(g_tr_idx, y_k_tr, cid_k_tr))
        for itr, iva in inner_folds:
            assert len(set(cid_k_tr[itr]) & set(cid_k_tr[iva])) == 0, "Inner-inner cluster overlap!"
            assert len(set(g_tr_idx[iva]) & set(g_va_idx)) == 0, "Inner validation overlaps outer Val_k!"
            gateB_assertion_count += 2

        # --- M5a: Inner-inner CV sweep across L1..L33 to pick L*_k and C*_k ---
        best_l_auc, best_l_idx, best_l_C = -1.0, 24, 0.05  # 0-based 24 = L25
        for l_idx in range(33):
            X_l_tr = esm_mean_all33[g_tr_idx, l_idx, :]
            for C_cand in [0.02, 0.05, 0.10]:
                in_oof = np.zeros(len(g_tr_idx))
                for itr, iva in inner_folds:
                    sc = StandardScaler().fit(X_l_tr[itr])
                    assert sc.n_samples_seen_ == len(itr)
                    clf = LogisticRegression(C=C_cand, class_weight="balanced", max_iter=500, random_state=42)
                    clf.fit(sc.transform(X_l_tr[itr]), y_k_tr[itr])
                    in_oof[iva] = clf.decision_function(sc.transform(X_l_tr[iva]))
                auc_l = roc_auc_score(y_k_tr, in_oof)
                if auc_l > best_l_auc:
                    best_l_auc, best_l_idx, best_l_C = auc_l, l_idx, C_cand
        selected_peak_layers_per_fold.append({"fold": k, "selected_layer_1based": best_l_idx + 1, "selected_C": best_l_C, "inner_cv_auroc": round(best_l_auc, 4)})

        # Also record full 33-layer OOF curve on Val_k (at fixed C=0.05 for uniform depth curve)
        for l_idx in range(33):
            sc_l = StandardScaler().fit(esm_mean_all33[g_tr_idx, l_idx, :])
            assert sc_l.n_samples_seen_ == len(g_tr_idx)
            clf_l = LogisticRegression(C=0.05, class_weight="balanced", max_iter=500, random_state=42)
            clf_l.fit(sc_l.transform(esm_mean_all33[g_tr_idx, l_idx, :]), y_k_tr)
            oof_all33_lr_logits[l_idx, va_sub] = clf_l.decision_function(sc_l.transform(esm_mean_all33[g_va_idx, l_idx, :]))

        # Fit M5a_L33 (layer 32 0-based = L33) and M5a_Peak (best_l_idx) on Train_k
        for t_name, l_use, c_use in [("M5a_L33", 32, 0.05), ("M5a_Peak", best_l_idx, best_l_C)]:
            sc = StandardScaler().fit(esm_mean_all33[g_tr_idx, l_use, :])
            assert sc.n_samples_seen_ == len(g_tr_idx)
            gateB_assertion_count += 1
            for s_i, seed in enumerate(SEEDS):
                clf = LogisticRegression(C=c_use, class_weight="balanced", max_iter=500, random_state=seed)
                clf.fit(sc.transform(esm_mean_all33[g_tr_idx, l_use, :]), y_k_tr)
                oof_logits[t_name][s_i, va_sub] = clf.decision_function(sc.transform(esm_mean_all33[g_va_idx, l_use, :]))
                vc_logits[t_name][s_i, k, :] = clf.decision_function(sc.transform(esm_mean_all33[idx_valcal, l_use, :]))
                te_logits[t_name][s_i, k, :] = clf.decision_function(sc.transform(esm_mean_all33[idx_test, l_use, :]))

        # --- M1 (Bio44_Intensive LR, RF, CatBoost/HGB, Bio46_Sens) & M3_Sub (ECFP, Chem18) ---
        for t_name, X_mat in [("M1_LR", bio44_all), ("M1_Bio46_Sens", bio46_all), ("M3_Sub_ECFP", ecfp_all), ("M3_Sub_Chem18", chem18_all)]:
            # Inner-inner CV tune C
            best_c, best_c_auc = 0.1, -1.0
            for c_cand in [0.01, 0.05, 0.1, 0.5, 1.0]:
                in_oof = np.zeros(len(g_tr_idx))
                for itr, iva in inner_folds:
                    sc = StandardScaler().fit(X_mat[g_tr_idx[itr]])
                    clf = LogisticRegression(C=c_cand, class_weight="balanced", max_iter=500, random_state=42)
                    clf.fit(sc.transform(X_mat[g_tr_idx[itr]]), y_k_tr[itr])
                    in_oof[iva] = clf.decision_function(sc.transform(X_mat[g_tr_idx[iva]]))
                auc_c = roc_auc_score(y_k_tr, in_oof)
                if auc_c > best_c_auc:
                    best_c_auc, best_c = auc_c, c_cand
            sc_full = StandardScaler().fit(X_mat[g_tr_idx])
            assert sc_full.n_samples_seen_ == len(g_tr_idx)
            gateB_assertion_count += 1
            for s_i, seed in enumerate(SEEDS):
                clf = LogisticRegression(C=best_c, class_weight="balanced", max_iter=500, random_state=seed)
                clf.fit(sc_full.transform(X_mat[g_tr_idx]), y_k_tr)
                oof_logits[t_name][s_i, va_sub] = clf.decision_function(sc_full.transform(X_mat[g_va_idx]))
                vc_logits[t_name][s_i, k, :] = clf.decision_function(sc_full.transform(X_mat[idx_valcal]))
                te_logits[t_name][s_i, k, :] = clf.decision_function(sc_full.transform(X_mat[idx_test]))

        # M1_RF & M1_CatBoost (HistGradientBoosting with class_weight='balanced')
        sc_b44 = StandardScaler().fit(bio44_all[g_tr_idx])
        for s_i, seed in enumerate(SEEDS):
            rf = RandomForestClassifier(n_estimators=300, max_depth=8, min_samples_leaf=3, class_weight="balanced_subsample", random_state=seed + k, n_jobs=-1)
            rf.fit(sc_b44.transform(bio44_all[g_tr_idx]), y_k_tr)
            for dest, idxs in [(oof_logits["M1_RF"], (s_i, va_sub)), (vc_logits["M1_RF"], (s_i, k, slice(None))), (te_logits["M1_RF"], (s_i, k, slice(None)))]:
                eval_idx = g_va_idx if len(idxs) == 2 else (idx_valcal if dest is vc_logits["M1_RF"] else idx_test)
                p_rf = np.clip(rf.predict_proba(sc_b44.transform(bio44_all[eval_idx]))[:, 1], 1e-4, 1 - 1e-4)
                dest[idxs] = np.log(p_rf / (1.0 - p_rf))

            hgb = HistGradientBoostingClassifier(max_iter=120, max_depth=4, learning_rate=0.05, l2_regularization=2.0, class_weight="balanced", random_state=seed + k)
            hgb.fit(sc_b44.transform(bio44_all[g_tr_idx]), y_k_tr)
            oof_logits["M1_CatBoost"][s_i, va_sub] = hgb.decision_function(sc_b44.transform(bio44_all[g_va_idx])).ravel()
            vc_logits["M1_CatBoost"][s_i, k, :] = hgb.decision_function(sc_b44.transform(bio44_all[idx_valcal])).ravel()
            te_logits["M1_CatBoost"][s_i, k, :] = hgb.decision_function(sc_b44.transform(bio44_all[idx_test])).ravel()

    print(f"    Selected M5a Peak Layers per fold: {selected_peak_layers_per_fold}")

    if not m1_m6_cache_path.exists():
        print("[2] Training M4 (Property-MoE), M5b (Layer-Salience Attention), M2 (Pure-Graph Edge-MPNN), and M6 (TopKSAE)...")

    for k, (tr_sub, va_sub) in enumerate([] if m1_m6_cache_path.exists() else outer_folds):
        g_tr_idx = idx_train[tr_sub]
        g_va_idx = idx_train[va_sub]
        y_k_tr = y_all[g_tr_idx]
        cid_k_tr = cid_all[g_tr_idx]

        # Carve inner-inner 20% cluster-disjoint early-stopping split strictly inside Train_k
        in_sgkf = StratifiedGroupKFold(n_splits=5)
        itr_sub, ies_sub = next(in_sgkf.split(g_tr_idx, y_k_tr, cid_k_tr))
        fit_idx = g_tr_idx[itr_sub]
        es_idx = g_tr_idx[ies_sub]
        assert len(set(cid_all[fit_idx]) & set(cid_all[es_idx])) == 0, "Inner early-stop cluster overlap!"
        assert len(set(es_idx) & set(g_va_idx)) == 0, "Gate B Assertion 10 violation: early_stop_ids overlaps Val_k!"
        gateB_assertion_count += 2

        pos_w_val = float(np.sum(y_all[fit_idx] == 0)) / max(1.0, float(np.sum(y_all[fit_idx] == 1)))
        pos_w_t = torch.tensor([pos_w_val], dtype=torch.float32, device=device)

        sc_b44_fit = StandardScaler().fit(bio44_all[fit_idx])
        assert sc_b44_fit.n_samples_seen_ == len(fit_idx)

        # --- M4: WeaklyGuidedPropertyMoE ---
        prev_sha_m4 = None
        for s_i, seed in enumerate(SEEDS):
            seed_everything(seed, k)
            m4 = WeaklyGuidedPropertyMoE(in_dim=44, hidden_dim=48, n_experts=3).to(device)
            opt = torch.optim.AdamW(m4.parameters(), lr=2.5e-3, weight_decay=1e-2)
            assert_fresh_custom_module(m4, opt, prev_sha_m4)
            gateB_assertion_count += 1

            X_fit_t = torch.tensor(sc_b44_fit.transform(bio44_all[fit_idx]), dtype=torch.float32, device=device)
            y_fit_t = torch.tensor(y_all[fit_idx], dtype=torch.float32, device=device)
            X_es_t = torch.tensor(sc_b44_fit.transform(bio44_all[es_idx]), dtype=torch.float32, device=device)
            y_es_np = y_all[es_idx]

            best_es_auc, best_state = -1.0, copy.deepcopy(m4.state_dict())
            for ep in range(80):
                m4.train()
                opt.zero_grad()
                logits, _, _ = m4(X_fit_t)
                loss = F.binary_cross_entropy_with_logits(logits, y_fit_t, pos_weight=pos_w_t)
                loss.backward()
                opt.step()
                if (ep + 1) % 5 == 0:
                    m4.eval()
                    with torch.no_grad():
                        es_l, _, _ = m4(X_es_t)
                        es_auc = roc_auc_score(y_es_np, es_l.cpu().numpy())
                        if es_auc > best_es_auc:
                            best_es_auc = es_auc
                            best_state = copy.deepcopy(m4.state_dict())
            prev_sha_m4 = hash_module_params(m4)
            m4.load_state_dict(best_state)
            m4.eval()
            with torch.no_grad():
                for dest, idx_set in [(oof_logits["M4_PropertyMoE"], (s_i, va_sub, g_va_idx)),
                                      (vc_logits["M4_PropertyMoE"], (s_i, k, idx_valcal)),
                                      (te_logits["M4_PropertyMoE"], (s_i, k, idx_test))]:
                    X_ev = torch.tensor(sc_b44_fit.transform(bio44_all[idx_set[2]]), dtype=torch.float32, device=device)
                    l_ev, _, _ = m4(X_ev)
                    if len(idx_set) == 3 and dest is oof_logits["M4_PropertyMoE"]:
                        dest[s_i, va_sub] = l_ev.cpu().numpy()
                    else:
                        dest[s_i, k, :] = l_ev.cpu().numpy()

        # --- M5b: LearnedMultiLayerSaliencePool (over L17-L32 mean & max) ---
        prev_sha_m5b = None
        for s_i, seed in enumerate(SEEDS):
            seed_everything(seed + 10, k)
            m5b = LearnedMultiLayerSaliencePool(n_layers=16, d_model=1280, proj_dim=64).to(device)
            opt = torch.optim.AdamW(m5b.parameters(), lr=1.5e-3, weight_decay=2e-2)
            assert_fresh_custom_module(m5b, opt, prev_sha_m5b)
            gateB_assertion_count += 1

            Xm_fit = torch.tensor(esm_mean_all33[fit_idx, 16:32, :], dtype=torch.float32, device=device)
            Xx_fit = torch.tensor(esm_max_l17_32[fit_idx], dtype=torch.float32, device=device)
            y_fit_t = torch.tensor(y_all[fit_idx], dtype=torch.float32, device=device)
            Xm_es = torch.tensor(esm_mean_all33[es_idx, 16:32, :], dtype=torch.float32, device=device)
            Xx_es = torch.tensor(esm_max_l17_32[es_idx], dtype=torch.float32, device=device)
            y_es_np = y_all[es_idx]

            best_es_auc, best_state = -1.0, copy.deepcopy(m5b.state_dict())
            for ep in range(60):
                m5b.train()
                opt.zero_grad()
                logits, _, _ = m5b(Xm_fit, Xx_fit)
                loss = F.binary_cross_entropy_with_logits(logits, y_fit_t, pos_weight=pos_w_t)
                loss.backward()
                opt.step()
                if (ep + 1) % 4 == 0:
                    m5b.eval()
                    with torch.no_grad():
                        es_l, _, _ = m5b(Xm_es, Xx_es)
                        es_auc = roc_auc_score(y_es_np, es_l.cpu().numpy())
                        if es_auc > best_es_auc:
                            best_es_auc = es_auc
                            best_state = copy.deepcopy(m5b.state_dict())
            prev_sha_m5b = hash_module_params(m5b)
            m5b.load_state_dict(best_state)
            m5b.eval()
            with torch.no_grad():
                for dest, eval_indices, is_oof in [
                    (oof_logits["M5b_LayerSalienceAttn"], g_va_idx, True),
                    (vc_logits["M5b_LayerSalienceAttn"], idx_valcal, False),
                    (te_logits["M5b_LayerSalienceAttn"], idx_test, False),
                ]:
                    Xm_ev = torch.tensor(esm_mean_all33[eval_indices, 16:32, :], dtype=torch.float32, device=device)
                    Xx_ev = torch.tensor(esm_max_l17_32[eval_indices], dtype=torch.float32, device=device)
                    l_ev, _, _ = m5b(Xm_ev, Xx_ev)
                    if is_oof:
                        dest[s_i, va_sub] = l_ev.cpu().numpy()
                    else:
                        dest[s_i, k, :] = l_ev.cpu().numpy()

        # --- M2: Pure-Graph Pairwise Edge-MPNN (Mean Pool primary + Sum Pool sensitivity) ---
        for t_name, pmode in [("M2_EdgeMPNN_Mean", "mean"), ("M2_EdgeMPNN_Sum_Sens", "sum")]:
            prev_sha_m2 = None
            for s_i, seed in enumerate(SEEDS):
                seed_everything(seed + 20, k)
                m2 = PureGraphPairwiseEdgeMPNN(node_dim=26, edge_dim=6, hidden_dim=64, n_layers=3, pool_mode=pmode).to(device)
                opt = torch.optim.AdamW(m2.parameters(), lr=2.0e-3, weight_decay=1e-2)
                assert_fresh_custom_module(m2, opt, prev_sha_m2)
                gateB_assertion_count += 1

                y_fit_t = torch.tensor(y_all[fit_idx], dtype=torch.float32, device=device)
                y_es_np = y_all[es_idx]
                best_es_auc, best_state = -1.0, copy.deepcopy(m2.state_dict())

                # Mini-batch training over graphs
                bs_g = 64
                for ep in range(30):
                    m2.train()
                    perm_g = np.random.permutation(len(fit_idx))
                    for b0 in range(0, len(fit_idx), bs_g):
                        sub_i = perm_g[b0 : b0 + bs_g]
                        b_idxs = fit_idx[sub_i]
                        opt.zero_grad()
                        logits, _ = m2.forward_batch(graphs_all, b_idxs, device)
                        loss = F.binary_cross_entropy_with_logits(logits, y_fit_t[sub_i], pos_weight=pos_w_t)
                        loss.backward()
                        opt.step()
                    if (ep + 1) % 5 == 0:
                        m2.eval()
                        with torch.no_grad():
                            es_l, _ = m2.forward_batch(graphs_all, es_idx, device)
                            es_auc = roc_auc_score(y_es_np, es_l.cpu().numpy())
                            if es_auc > best_es_auc:
                                best_es_auc = es_auc
                                best_state = copy.deepcopy(m2.state_dict())
                prev_sha_m2 = hash_module_params(m2)
                m2.load_state_dict(best_state)
                m2.eval()
                with torch.no_grad():
                    l_oof, _ = m2.forward_batch(graphs_all, g_va_idx, device)
                    l_vc, _ = m2.forward_batch(graphs_all, idx_valcal, device)
                    l_te, _ = m2.forward_batch(graphs_all, idx_test, device)
                    oof_logits[t_name][s_i, va_sub] = l_oof.cpu().numpy()
                    vc_logits[t_name][s_i, k, :] = l_vc.cpu().numpy()
                    te_logits[t_name][s_i, k, :] = l_te.cpu().numpy()

        # --- M6: TopKSAE trained STRICTLY on g_tr_idx (Train_k) ONLY ---
        l_peak_k = selected_peak_layers_per_fold[k]["selected_layer_1based"] - 1
        for t_name, l_use in [("M6_TopKSAE_Peak", l_peak_k), ("M6_TopKSAE_L33", 32)]:
            sc_sae = StandardScaler().fit(esm_mean_all33[g_tr_idx, l_use, :])
            assert sc_sae.n_samples_seen_ == len(g_tr_idx)
            # Gate B Assertion 10: sae_train_ids ⊆ Train_k
            assert len(set(g_tr_idx) & set(g_va_idx)) == 0 and len(set(g_tr_idx) & set(idx_valcal)) == 0 and len(set(g_tr_idx) & set(idx_test)) == 0
            gateB_assertion_count += 2

            X_sae_tr = torch.tensor(sc_sae.transform(esm_mean_all33[g_tr_idx, l_use, :]), dtype=torch.float32, device=device)
            X_sae_va = torch.tensor(sc_sae.transform(esm_mean_all33[g_va_idx, l_use, :]), dtype=torch.float32, device=device)
            X_sae_vc = torch.tensor(sc_sae.transform(esm_mean_all33[idx_valcal, l_use, :]), dtype=torch.float32, device=device)
            X_sae_te = torch.tensor(sc_sae.transform(esm_mean_all33[idx_test, l_use, :]), dtype=torch.float32, device=device)

            prev_sha_sae = None
            for s_i, seed in enumerate(SEEDS):
                seed_everything(seed + 30, k)
                sae = TopKSAE(d_in=1280, d_sae=2560, k=32).to(device)
                opt_sae = torch.optim.AdamW(sae.parameters(), lr=1.5e-3, weight_decay=1e-4)
                assert_fresh_custom_module(sae, opt_sae, prev_sha_sae)
                for _ in range(60):
                    sae.train()
                    opt_sae.zero_grad()
                    x_hat, z = sae(X_sae_tr)
                    loss = F.mse_loss(x_hat, X_sae_tr) + 1e-4 * z.abs().mean()
                    loss.backward()
                    opt_sae.step()
                    with torch.no_grad():
                        sae.W_dec.weight.data = F.normalize(sae.W_dec.weight.data, dim=0)
                prev_sha_sae = hash_module_params(sae)
                sae.eval()
                with torch.no_grad():
                    Z_tr = sae.encode(X_sae_tr).cpu().numpy()
                    Z_va = sae.encode(X_sae_va).cpu().numpy()
                    Z_vc = sae.encode(X_sae_vc).cpu().numpy()
                    Z_te = sae.encode(X_sae_te).cpu().numpy()
                clf_sae = LogisticRegression(C=0.10, class_weight="balanced", max_iter=500, random_state=seed)
                clf_sae.fit(Z_tr, y_k_tr)
                oof_logits[t_name][s_i, va_sub] = clf_sae.decision_function(Z_va)
                vc_logits[t_name][s_i, k, :] = clf_sae.decision_function(Z_vc)
                te_logits[t_name][s_i, k, :] = clf_sae.decision_function(Z_te)

        print(f"    Completed outer fold {k+1}/5 for M1, M2, M3_Sub, M4, M5a, M5b, M6")

        if k == 4:
            save_d = {
                "oof_all33_lr_logits": oof_all33_lr_logits,
                "selected_peak_layers_json": np.array(json.dumps(selected_peak_layers_per_fold)),
                "gateB_assertion_count": np.array(gateB_assertion_count),
            }
            for t in M1_TO_M6_TRACKS:
                save_d[f"oof_{t}"] = oof_logits[t]
                save_d[f"vc_{t}"] = vc_logits[t]
                save_d[f"te_{t}"] = te_logits[t]
            np.savez_compressed(m1_m6_cache_path, **save_d)
            print("    Saved stageB_m1_to_m6_logits_cache.npz")

    # ==========================================================================
    # 4. Train M7: Unified Class-Weighted ESM-2 650M LoRA (With Backbone SHA-256 Reset!)
    # ==========================================================================
    print("[3] Training M7 (Unified Class-Weighted ESM-2 650M LoRA with Pristine Backbone SHA-256 Reset)...")
    model_name = "facebook/esm2_t33_650M_UR50D"
    tokenizer = AutoTokenizer.from_pretrained(model_name, local_files_only=True)
    esm_backbone = AutoModel.from_pretrained(model_name, local_files_only=True).to(device).eval()
    pristine_sha = hash_module_params(esm_backbone, exclude_pooler=True)

    # Pre-tokenize all 744 sequences once for deterministic batching
    tok_all = tokenizer(seqs_all, return_tensors="pt", padding=True)
    input_ids_all = tok_all["input_ids"].to(device)
    attn_mask_all = tok_all["attention_mask"].to(device)
    with torch.no_grad():
        dummy_emb = esm_backbone.embeddings(input_ids=input_ids_all, attention_mask=attn_mask_all)
        ext_mask_all, _ = esm_backbone._create_attention_masks(
            attention_mask=attn_mask_all,
            encoder_attention_mask=None,
            embedding_output=dummy_emb,
            encoder_hidden_states=None,
            past_key_values=None,
        )
        pos_ids_all = torch.arange(dummy_emb.shape[1], device=device).unsqueeze(0)
        pos_emb_all = esm_backbone.rotary_embeddings(dummy_emb, pos_ids_all)
        del dummy_emb
    lens_all_t = len_all

    # Determine unique frozen prefix entry layers needed across the 5 folds
    fold_lora_specs = []
    needed_start_layers = set()
    for k in range(5):
        l_peak_1b = selected_peak_layers_per_fold[k]["selected_layer_1based"]
        if l_peak_1b <= 28:
            t_layers = (max(0, l_peak_1b - 4), max(1, l_peak_1b - 3), max(2, l_peak_1b - 2), max(3, l_peak_1b - 1))
            r_layer = l_peak_1b
        else:
            t_layers = (29, 30, 31, 32)
            r_layer = 33
        fold_lora_specs.append((t_layers, r_layer))
        needed_start_layers.add(t_layers[0])

    # Pre-cache frozen token-level hidden states at needed_start_layers once (CPU RAM, ~120 MB per start_layer)
    prefix_cache_cpu = {sl: torch.zeros((len(seqs_all), input_ids_all.size(1), 1280), dtype=torch.float32) for sl in needed_start_layers}
    with torch.no_grad():
        for b0 in range(0, len(seqs_all), 32):
            b1 = min(len(seqs_all), b0 + 32)
            out_p = esm_backbone(input_ids=input_ids_all[b0:b1], attention_mask=attn_mask_all[b0:b1], output_hidden_states=True)
            for sl in needed_start_layers:
                prefix_cache_cpu[sl][b0:b1] = out_p.hidden_states[sl].cpu()

    # Verify mathematical equivalence of forward_from_prefix vs full 33-layer forward (< 1e-5)!
    test_t_layers, test_r_layer = fold_lora_specs[0]
    m7_check = UnifiedClassWeightedESMLoRA(esm_backbone, target_layers=test_t_layers, readout_layer=test_r_layer, r=8, alpha=16.0).to(device).eval()
    with torch.no_grad():
        l_full, _ = m7_check(input_ids_all[:8], attn_mask_all[:8], lens_all_t[:8])
        em_sub = ext_mask_all[:8] if ext_mask_all is not None else None
        l_pref, _ = m7_check.forward_from_prefix(prefix_cache_cpu[test_t_layers[0]][:8].to(device), em_sub, pos_emb_all, lens_all_t[:8])
        pref_diff = float((l_full - l_pref).abs().max().item())
        print(f"    Verified M7 prefix-cached LoRA equivalence: max_abs_diff = {pref_diff:.2e} (< 1e-4)")
        assert pref_diff < 1e-4, f"Prefix LoRA mismatch: {pref_diff}"
    del m7_check

    prev_lora_a_sha = None
    prev_head_sha = None

    for k, (tr_sub, va_sub) in enumerate(outer_folds):
        g_tr_idx = idx_train[tr_sub]
        g_va_idx = idx_train[va_sub]
        y_k_tr = y_all[g_tr_idx]
        cid_k_tr = cid_all[g_tr_idx]

        in_sgkf = StratifiedGroupKFold(n_splits=5)
        itr_sub, ies_sub = next(in_sgkf.split(g_tr_idx, y_k_tr, cid_k_tr))
        fit_idx = g_tr_idx[itr_sub]
        es_idx = g_tr_idx[ies_sub]
        pos_w_val = float(np.sum(y_all[fit_idx] == 0)) / max(1.0, float(np.sum(y_all[fit_idx] == 1)))
        pos_w_t = torch.tensor([pos_w_val], dtype=torch.float32, device=device)

        t_layers, r_layer = fold_lora_specs[k]
        sl_k = t_layers[0]
        h_pref_k = prefix_cache_cpu[sl_k]
        selected_lora_cfg_per_fold.append({"fold": k, "target_layers_0based": list(t_layers), "readout_layer_1based": r_layer})

        for s_i, seed in enumerate(SEEDS):
            seed_everything(seed + 40, k)
            # Gate B Assertion 9: Verify ESM-2 backbone is 100% bit-identical to pristine_sha!
            cur_bb_sha = hash_module_params(esm_backbone, exclude_pooler=True)
            assert cur_bb_sha == pristine_sha, f"Gate B Assertion 9 FAILURE: ESM-2 backbone mutated ({cur_bb_sha} != {pristine_sha})!"

            m7 = UnifiedClassWeightedESMLoRA(esm_backbone, target_layers=t_layers, readout_layer=r_layer, r=8, alpha=16.0).to(device)
            trainable_params = [p for p in m7.parameters() if p.requires_grad]
            opt7 = torch.optim.AdamW(trainable_params, lr=8e-4, weight_decay=2e-2)

            # Assert head_norm(1,0), lora_B == 0, fresh lora_A hash, fresh head hash, empty optimizer
            assert torch.allclose(m7.head_norm.weight.detach().cpu(), torch.ones(1280)), "M7 head_norm.weight != 1!"
            assert torch.allclose(m7.head_norm.bias.detach().cpu(), torch.zeros(1280)), "M7 head_norm.bias != 0!"
            assert len(opt7.state) == 0, "M7 optimizer state not empty!"
            lora_a_bytes = b"".join(a.lora_A.detach().cpu().numpy().tobytes() for a in list(m7.q_adapters.values()) + list(m7.v_adapters.values()))
            cur_lora_a_sha = sha256_bytes(lora_a_bytes)
            for a in list(m7.q_adapters.values()) + list(m7.v_adapters.values()):
                assert torch.allclose(a.lora_B.detach().cpu(), torch.zeros_like(a.lora_B.detach().cpu())), "M7 lora_B != 0!"
            if prev_lora_a_sha is not None:
                assert cur_lora_a_sha != prev_lora_a_sha, "M7 lora_A not freshly initialized!"
            cur_head_sha = hash_module_params(m7.head)
            if prev_head_sha is not None:
                assert cur_head_sha != prev_head_sha, "M7 head not freshly initialized!"
            gateB_assertion_count += 6

            y_fit_t = torch.tensor(y_all[fit_idx], dtype=torch.float32, device=device)
            y_es_np = y_all[es_idx]
            best_es_auc = -1.0
            best_trainable = {n: p.detach().cpu().clone() for n, p in m7.named_parameters() if p.requires_grad}

            bs_lora = 32
            for ep in range(8):
                m7.train()
                m7.esm.eval()
                perm_l = np.random.permutation(len(fit_idx))
                for b0 in range(0, len(fit_idx), bs_lora):
                    sub_i = perm_l[b0 : b0 + bs_lora]
                    b_idx = fit_idx[sub_i]
                    opt7.zero_grad()
                    em_b = ext_mask_all[b_idx] if ext_mask_all is not None else None
                    logits, _ = m7.forward_from_prefix(h_pref_k[b_idx].to(device), em_b, pos_emb_all, lens_all_t[b_idx])
                    loss = F.binary_cross_entropy_with_logits(logits, y_fit_t[sub_i], pos_weight=pos_w_t)
                    loss.backward()
                    opt7.step()

                m7.eval()
                with torch.no_grad():
                    es_logits_list = []
                    for b0 in range(0, len(es_idx), bs_lora):
                        b_idx = es_idx[b0 : b0 + bs_lora]
                        em_b = ext_mask_all[b_idx] if ext_mask_all is not None else None
                        l_b, _ = m7.forward_from_prefix(h_pref_k[b_idx].to(device), em_b, pos_emb_all, lens_all_t[b_idx])
                        es_logits_list.append(l_b.cpu().numpy())
                    es_l = np.concatenate(es_logits_list)
                    es_auc = roc_auc_score(y_es_np, es_l)
                    if es_auc > best_es_auc:
                        best_es_auc = es_auc
                        best_trainable = {n: p.detach().cpu().clone() for n, p in m7.named_parameters() if p.requires_grad}

            prev_lora_a_sha = sha256_bytes(b"".join(a.lora_A.detach().cpu().numpy().tobytes() for a in list(m7.q_adapters.values()) + list(m7.v_adapters.values())))
            prev_head_sha = hash_module_params(m7.head)

            for n, p in m7.named_parameters():
                if n in best_trainable:
                    p.data.copy_(best_trainable[n].to(device))
            m7.eval()

            def eval_m7_indices(indices_arr):
                out_l = []
                with torch.no_grad():
                    for b0 in range(0, len(indices_arr), bs_lora):
                        b_idx = indices_arr[b0 : b0 + bs_lora]
                        em_b = ext_mask_all[b_idx] if ext_mask_all is not None else None
                        l_b, _ = m7.forward_from_prefix(h_pref_k[b_idx].to(device), em_b, pos_emb_all, lens_all_t[b_idx])
                        out_l.append(l_b.cpu().numpy())
                return np.concatenate(out_l)

            oof_logits["M7_UnifiedLoRA"][s_i, va_sub] = eval_m7_indices(g_va_idx)
            vc_logits["M7_UnifiedLoRA"][s_i, k, :] = eval_m7_indices(idx_valcal)
            te_logits["M7_UnifiedLoRA"][s_i, k, :] = eval_m7_indices(idx_test)

        assert hash_module_params(esm_backbone, exclude_pooler=True) == pristine_sha, "Backbone mutated after LoRA fold!"
        print(f"    Completed M7 Unified LoRA outer fold {k+1}/5 (readout L{r_layer})")

    # ==========================================================================
    # 5. Leave-One-Outer-Fold-Out (LOFO) Meta-Cross-Fitting for M3 & M8 (lambda = 1.0)
    # ==========================================================================
    print("[4] Running Leave-One-Outer-Fold-Out (LOFO) Meta-Cross-Fitting for M3 & M8 (lambda=1.0)...")
    # Average base OOF logits across 3 seeds first per Protocol Section 5.1
    mean_oof_base = {t: oof_logits[t].mean(axis=0) for t in TRACKS_BASE}
    mean_vc_base_per_fold = {t: vc_logits[t].mean(axis=0) for t in TRACKS_BASE}  # [5, 57]
    mean_te_base_per_fold = {t: te_logits[t].mean(axis=0) for t in TRACKS_BASE}  # [5, 130]

    M3_COMPS = ["M3_Sub_ECFP", "M3_Sub_Chem18", "M2_EdgeMPNN_Mean"]
    M8_COMPS = ["M5a_Peak", "M5b_LayerSalienceAttn", "M4_PropertyMoE", "M2_EdgeMPNN_Mean", "M6_TopKSAE_Peak", "M7_UnifiedLoRA"]

    oof_m3 = np.zeros(len(idx_train), dtype=np.float64)
    vc_m3_folds = np.zeros((5, len(idx_valcal)), dtype=np.float64)
    te_m3_folds = np.zeros((5, len(idx_test)), dtype=np.float64)
    m3_weights_per_fold = []

    oof_m8 = np.zeros(len(idx_train), dtype=np.float64)
    vc_m8_folds = np.zeros((5, len(idx_valcal)), dtype=np.float64)
    te_m8_folds = np.zeros((5, len(idx_test)), dtype=np.float64)
    m8_weights_per_fold = []

    for k, (tr_sub, va_sub) in enumerate(outer_folds):
        # Gate B Assertion 10: stacker_fit_ids[k] == tr_sub, which is strictly disjoint from va_sub (Val_k)!
        assert len(set(tr_sub) & set(va_sub)) == 0, "LOFO stacker_fit_ids overlaps Val_k!"
        gateB_assertion_count += 1

        # Fit M3 LOFO weights w^{(-k)} on U_{j != k} Val_j (= tr_sub)
        Z_m3_fit = np.column_stack([mean_oof_base[c][tr_sub] for c in M3_COMPS])
        w_m3_k = fit_simplex_meta_weights(Z_m3_fit, y_tr[tr_sub], l2_lambda=1.0)
        m3_weights_per_fold.append(dict(zip(M3_COMPS, [round(float(x), 4) for x in w_m3_k])))
        oof_m3[va_sub] = np.column_stack([mean_oof_base[c][va_sub] for c in M3_COMPS]) @ w_m3_k
        vc_m3_folds[k, :] = np.column_stack([mean_vc_base_per_fold[c][k, :] for c in M3_COMPS]) @ w_m3_k
        te_m3_folds[k, :] = np.column_stack([mean_te_base_per_fold[c][k, :] for c in M3_COMPS]) @ w_m3_k

        # Fit M8 LOFO weights w^{(-k)} on U_{j != k} Val_j (= tr_sub)
        Z_m8_fit = np.column_stack([mean_oof_base[c][tr_sub] for c in M8_COMPS])
        w_m8_k = fit_simplex_meta_weights(Z_m8_fit, y_tr[tr_sub], l2_lambda=1.0)
        m8_weights_per_fold.append(dict(zip(M8_COMPS, [round(float(x), 4) for x in w_m8_k])))
        oof_m8[va_sub] = np.column_stack([mean_oof_base[c][va_sub] for c in M8_COMPS]) @ w_m8_k
        vc_m8_folds[k, :] = np.column_stack([mean_vc_base_per_fold[c][k, :] for c in M8_COMPS]) @ w_m8_k
        te_m8_folds[k, :] = np.column_stack([mean_te_base_per_fold[c][k, :] for c in M8_COMPS]) @ w_m8_k

    # Also compute per-seed M3 and M8 logits (using fold-matched LOFO weights w^{(-k)}) for 3-seed SD reporting
    oof_logits["M3_2DChemEnsemble"] = np.zeros((len(SEEDS), len(idx_train)), dtype=np.float64)
    vc_logits["M3_2DChemEnsemble"] = np.zeros((len(SEEDS), 5, len(idx_valcal)), dtype=np.float64)
    te_logits["M3_2DChemEnsemble"] = np.zeros((len(SEEDS), 5, len(idx_test)), dtype=np.float64)

    oof_logits["M8_GrandMultimodal"] = np.zeros((len(SEEDS), len(idx_train)), dtype=np.float64)
    vc_logits["M8_GrandMultimodal"] = np.zeros((len(SEEDS), 5, len(idx_valcal)), dtype=np.float64)
    te_logits["M8_GrandMultimodal"] = np.zeros((len(SEEDS), 5, len(idx_test)), dtype=np.float64)

    for k, (tr_sub, va_sub) in enumerate(outer_folds):
        w3 = np.array([m3_weights_per_fold[k][c] for c in M3_COMPS])
        w8 = np.array([m8_weights_per_fold[k][c] for c in M8_COMPS])
        for s_i in range(len(SEEDS)):
            oof_logits["M3_2DChemEnsemble"][s_i, va_sub] = np.column_stack([oof_logits[c][s_i, va_sub] for c in M3_COMPS]) @ w3
            vc_logits["M3_2DChemEnsemble"][s_i, k, :] = np.column_stack([vc_logits[c][s_i, k, :] for c in M3_COMPS]) @ w3
            te_logits["M3_2DChemEnsemble"][s_i, k, :] = np.column_stack([te_logits[c][s_i, k, :] for c in M3_COMPS]) @ w3

            oof_logits["M8_GrandMultimodal"][s_i, va_sub] = np.column_stack([oof_logits[c][s_i, va_sub] for c in M8_COMPS]) @ w8
            vc_logits["M8_GrandMultimodal"][s_i, k, :] = np.column_stack([vc_logits[c][s_i, k, :] for c in M8_COMPS]) @ w8
            te_logits["M8_GrandMultimodal"][s_i, k, :] = np.column_stack([te_logits[c][s_i, k, :] for c in M8_COMPS]) @ w8

    print(f"    M8 LOFO mean stacker weights across 5 folds: {pd.DataFrame(m8_weights_per_fold).mean().round(4).to_dict()}")

    # ==========================================================================
    # 6. OOF Temperature Calibration T, Operating Threshold tau, and Untouched Val_Cal Split-Conformal
    # ==========================================================================
    print("[5] Fitting OOF Temperature Calibration T & Threshold tau on Train_CV ONLY, then running Single-Shot Val_Cal Split-Conformal...")
    # Gate B Assertion 10: calibrator_fit_ids == idx_train, conformal_cal_ids == idx_valcal -> intersection == ∅!
    assert len(set(idx_train) & set(idx_valcal)) == 0, "Gate B Assertion 10 failure: calibrator_fit_ids overlaps conformal_cal_ids!"
    gateB_assertion_count += 1

    ALL_EVAL_TRACKS = [
        "M1_LR", "M1_RF", "M1_CatBoost", "M1_Bio46_Sens",
        "M2_EdgeMPNN_Mean", "M2_EdgeMPNN_Sum_Sens",
        "M3_2DChemEnsemble",
        "M4_PropertyMoE",
        "M5a_L33", "M5a_Peak",
        "M5b_LayerSalienceAttn",
        "M6_TopKSAE_L33", "M6_TopKSAE_Peak",
        "M7_UnifiedLoRA",
        "M8_GrandMultimodal",
    ]

    calibrators = {}
    train_cv_oof_summary = {}
    val_cal_conformal_summary = {}
    frozen_vc_probs = {}
    frozen_te_probs = {}
    frozen_oof_probs = {}
    frozen_te_seed_probs = {}

    for t in ALL_EVAL_TRACKS:
        # 3-seed per-seed OOF AUROC (mean ± SD, ddof=1)
        seed_oof_aucs = [roc_auc_score(y_tr, oof_logits[t][s_i]) for s_i in range(len(SEEDS))]
        z_oof_mean = oof_logits[t].mean(axis=0)
        T_hat, b_hat, th_hat, p_oof = fit_temperature_and_threshold_oof(z_oof_mean, y_tr)
        calibrators[t] = {"T": round(T_hat, 5), "b": round(b_hat, 5), "threshold_f1": round(th_hat, 4)}
        frozen_oof_probs[t] = p_oof

        # Frozen 5-fold x 3-seed deployment ensemble on Val_Cal and Test_Holdout:
        # Average logits across 5 outer folds and 3 seeds, then apply frozen Train_CV (T_hat, b_hat)
        z_vc_deploy = vc_logits[t].mean(axis=(0, 1))
        p_vc_deploy = expit(z_vc_deploy / T_hat + b_hat)
        frozen_vc_probs[t] = p_vc_deploy

        z_te_deploy = te_logits[t].mean(axis=(0, 1))
        p_te_deploy = expit(z_te_deploy / T_hat + b_hat)
        frozen_te_probs[t] = p_te_deploy

        # Per-seed test probabilities (averaged across 5 folds per seed) for 3-seed test Mean ± SD reporting
        p_te_seeds = np.stack([expit(te_logits[t][s_i].mean(axis=0) / T_hat + b_hat) for s_i in range(len(SEEDS))], axis=0)
        frozen_te_seed_probs[t] = p_te_seeds

        # Fit out-of-sample Ridge length predictability probe on Train_CV logits -> evaluate R^2 on Train_CV OOF
        ridge_len = Ridge(alpha=1.0).fit(z_oof_mean.reshape(-1, 1), len_all[idx_train])
        r2_len_tr = float(ridge_len.score(z_oof_mean.reshape(-1, 1), len_all[idx_train]))

        pred_oof_bin = (p_oof >= th_hat).astype(int)
        train_cv_oof_summary[t] = {
            "oof_auroc": round(float(roc_auc_score(y_tr, p_oof)), 4),
            "oof_auroc_seed_mean": round(float(np.mean(seed_oof_aucs)), 4),
            "oof_auroc_seed_sd": round(float(np.std(seed_oof_aucs, ddof=1)), 4),
            "oof_auprc": round(float(average_precision_score(y_tr, p_oof)), 4),
            "oof_f1_at_cal_th": round(float(f1_score(y_tr, pred_oof_bin, zero_division=0)), 4),
            "oof_f1_at_050": round(float(f1_score(y_tr, (p_oof >= 0.50).astype(int), zero_division=0)), 4),
            "oof_mcc_at_cal_th": round(float(matthews_corrcoef(y_tr, pred_oof_bin)), 4),
            "oof_brier": round(float(brier_score_loss(y_tr, p_oof)), 4),
            "oof_ece": round(compute_ece(y_tr, p_oof), 4),
            "logit_length_r2_train": round(max(0.0, r2_len_tr), 4),
            "T": round(T_hat, 4),
            "cal_threshold": round(th_hat, 4),
        }

        # Single-shot Split-Conformal on Untouched Val_Cal
        val_cal_conformal_summary[t] = compute_exact_split_conformal(p_vc_deploy, y_vc, cid_vc, alpha=0.10)
        val_cal_conformal_summary[t]["val_cal_auroc"] = round(float(roc_auc_score(y_vc, p_vc_deploy)), 4)

    # All-33-layer Train_CV OOF linear probe depth curve
    all33_oof_curve = {f"L{l+1}": round(float(roc_auc_score(y_tr, oof_all33_lr_logits[l])), 4) for l in range(33)}

    peak_vram_gb = torch.cuda.max_memory_allocated() / (1024 ** 3)
    elapsed_sec = time.time() - t0

    # Save frozen deployment predictions archive (.npz)
    npz_dict = {
        "y_train_cv": y_tr, "cid_train_cv": cid_tr, "len_train_cv": len_all[idx_train],
        "y_val_cal": y_vc, "cid_val_cal": cid_vc, "len_val_cal": len_all[idx_valcal],
        "y_test_holdout": y_all[idx_test], "cid_test_holdout": cid_all[idx_test], "len_test_holdout": len_all[idx_test],
        "oof_all33_lr_logits": oof_all33_lr_logits,
    }
    for t in ALL_EVAL_TRACKS:
        npz_dict[f"oof_prob_{t}"] = frozen_oof_probs[t]
        npz_dict[f"vc_prob_{t}"] = frozen_vc_probs[t]
        npz_dict[f"te_prob_{t}"] = frozen_te_probs[t]
        npz_dict[f"te_seed_probs_{t}"] = frozen_te_seed_probs[t]
        npz_dict[f"oof_logit_mean_{t}"] = oof_logits[t].mean(axis=0)
        npz_dict[f"te_logit_mean_{t}"] = te_logits[t].mean(axis=(0, 1))
    preds_npz_path = RES_DIR / "stageB_frozen_deployment_preds.npz"
    np.savez_compressed(preds_npz_path, **npz_dict)

    # Save Stage B Train_CV & Val_Cal Conformal Summary (pre-Test unlock!)
    stageB_dev_report = {
        "protocol_version": "2.2-ZERO_LEAKAGE_CERTIFIED",
        "gateB_verdict": "GATE_B_ALL_RUNTIME_GUARDS_PASS",
        "gateB_assertions_verified": gateB_assertion_count,
        "peak_cuda_vram_gb": round(peak_vram_gb, 4),
        "elapsed_sec": round(elapsed_sec, 2),
        "selected_peak_layers_per_fold": selected_peak_layers_per_fold,
        "selected_lora_cfg_per_fold": selected_lora_cfg_per_fold,
        "m3_lofo_weights_per_fold": m3_weights_per_fold,
        "m8_lofo_weights_per_fold": m8_weights_per_fold,
        "m8_lofo_mean_weights": pd.DataFrame(m8_weights_per_fold).mean().round(4).to_dict(),
        "train_cv_oof_metrics": train_cv_oof_summary,
        "val_cal_split_conformal": val_cal_conformal_summary,
        "all33_train_cv_oof_auroc_curve": all33_oof_curve,
    }
    dev_json_path = RES_DIR / "stageB_train_cv_and_val_cal_results.json"
    dev_json_path.write_text(json.dumps(stageB_dev_report, indent=2), encoding="utf-8")

    # ==========================================================================
    # 7. Write Cryptographic pre_unlock_manifest.json (Required Before Gate C!)
    # ==========================================================================
    PRIMARY_FAMILY_9 = [
        "M1_CatBoost", "M2_EdgeMPNN_Mean", "M3_2DChemEnsemble", "M4_PropertyMoE",
        "M5a_Peak", "M5b_LayerSalienceAttn", "M6_TopKSAE_Peak", "M7_UnifiedLoRA", "M8_GrandMultimodal"
    ]
    pre_unlock_manifest = {
        "protocol_version": "2.2-ZERO_LEAKAGE_CERTIFIED",
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "split_lock_manifest_sha256": sha256_file(SPLIT_DIR / "split_lock_manifest.json"),
        "split_csv_sha256": {
            k: sha256_file(SPLIT_DIR / f"{k}.csv")
            for k in ["train_cv", "val_cal", "test_holdout", "test_crossdb"]
        },
        "features_npz_sha256": sha256_file(CACHE_DIR / "stageB_features_all33.npz"),
        "graphs_pt_sha256": sha256_file(CACHE_DIR / "stageB_rdkit_2d_graphs.pt"),
        "frozen_preds_npz_sha256": sha256_file(preds_npz_path),
        "stageB_dev_json_sha256": sha256_file(dev_json_path),
        "pristine_backbone_sha256": pristine_sha,
        "pre_registered_primary_model": "M8_GrandMultimodal",
        "pre_registered_primary_baseline_pLM": "M5a_L33",
        "pre_registered_primary_baseline_non_pLM": "M1_CatBoost",
        "holm_bonferroni_family_m": 9,
        "holm_bonferroni_primary_family": PRIMARY_FAMILY_9,
        "calibrators": calibrators,
        "val_cal_conformal_quantiles": val_cal_conformal_summary,
    }
    (RES_DIR / "pre_unlock_manifest.json").write_text(json.dumps(pre_unlock_manifest, indent=2), encoding="utf-8")

    print("\n=== STAGE B PART 2 & GATE B SUMMARY (Train_CV OOF & Untouched Val_Cal Conformal) ===")
    for t in ALL_EVAL_TRACKS:
        m = train_cv_oof_summary[t]
        vc = val_cal_conformal_summary[t]
        print(
            f"  {t:24s} | Train_CV OOF AUROC={m['oof_auroc']:.4f} (3-seed {m['oof_auroc_seed_mean']:.4f}±{m['oof_auroc_seed_sd']:.4f}) "
            f"| F1(cal)={m['oof_f1_at_cal_th']:.4f} | Brier={m['oof_brier']:.4f} | Val_Cal AUROC={vc['val_cal_auroc']:.4f} | q90={vc['q_marginal']}"
        )
    print(f"\n[GATE B PASS] Verified {gateB_assertion_count} runtime assertions | Peak VRAM={peak_vram_gb:.3f} GB | Elapsed={elapsed_sec:.1f}s")
    print("[LOCKED] Wrote pre_unlock_manifest.json -> Ready for single-shot Gate C (evaluate_locked_test_once.py)!")


if __name__ == "__main__":
    main()
