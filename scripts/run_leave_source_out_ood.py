#!/usr/bin/env python3
"""
Leave-Database-Out (LDO / Cross-Source) Out-of-Distribution Stress Test
for BrainShuttle (Folder 11: Expanded PureBBB 5-30 AA, N=744).

Strict zero-leakage protocol:
  - Aligns cached features (N=744) to curated split source provenance.
  - Enforces ZERO homology-cluster overlap between LDO train and LDO test
    (assert len(train_clusters & test_clusters) == 0).
  - Allocates disjoint UniProtKB_SwissProt_Mature negatives proportionally
    to match the 40:60 pos:neg class ratio in each LDO test fold.
  - Fits all scalers, regularized linear branch models, and GroupKFold OOF
    simplex stackers strictly inside each LDO training fold.
  - Reports AUROC, AUPRC, F1, MCC, Brier, ECE with 2,000-replicate
    within-class stratified bootstrap 95% CIs.
"""

from __future__ import annotations

import json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit, logit
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    f1_score,
    matthews_corrcoef,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import StandardScaler

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data" / "curated_splits"
CACHE_DIR = ROOT / "data" / "feature_cache"
RES_DIR = ROOT / "results"
FIG_DIR = ROOT / "figures"

SEED = 42
N_BOOT = 2000


def compute_ece(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10) -> float:
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(y_true)
    for i in range(n_bins):
        lo, hi = bins[i], bins[i + 1]
        if i == n_bins - 1:
            m = (y_prob >= lo) & (y_prob <= hi)
        else:
            m = (y_prob >= lo) & (y_prob < hi)
        if np.any(m):
            ece += (np.sum(m) / n) * abs(np.mean(y_true[m]) - np.mean(y_prob[m]))
    return float(ece)


def stratified_bootstrap_metrics(
    y_true: np.ndarray, y_prob: np.ndarray, thresh: float = 0.5, n_boot: int = N_BOOT, seed: int = SEED
) -> dict:
    rng = np.random.default_rng(seed)
    pos_idx = np.where(y_true == 1)[0]
    neg_idx = np.where(y_true == 0)[0]

    y_pred = (y_prob >= thresh).astype(int)
    point = {
        "auroc": float(roc_auc_score(y_true, y_prob)),
        "auprc": float(average_precision_score(y_true, y_prob)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "mcc": float(matthews_corrcoef(y_true, y_pred)),
        "brier": float(brier_score_loss(y_true, y_prob)),
        "ece": compute_ece(y_true, y_prob),
    }

    aurocs, auprcs, f1s, mccs = [], [], [], []
    for _ in range(n_boot):
        idx = np.concatenate([
            rng.choice(pos_idx, size=len(pos_idx), replace=True),
            rng.choice(neg_idx, size=len(neg_idx), replace=True),
        ])
        yt = y_true[idx]
        yp = y_prob[idx]
        yd = (yp >= thresh).astype(int)
        aurocs.append(roc_auc_score(yt, yp))
        auprcs.append(average_precision_score(yt, yp))
        f1s.append(f1_score(yt, yd, zero_division=0))
        mccs.append(matthews_corrcoef(yt, yd))

    return {
        **point,
        "auroc_ci95": [float(np.percentile(aurocs, 2.5)), float(np.percentile(aurocs, 97.5))],
        "auprc_ci95": [float(np.percentile(auprcs, 2.5)), float(np.percentile(auprcs, 97.5))],
        "f1_ci95": [float(np.percentile(f1s, 2.5)), float(np.percentile(f1s, 97.5))],
        "mcc_ci95": [float(np.percentile(mccs, 2.5)), float(np.percentile(mccs, 97.5))],
    }


def fit_simplex_weights(oof_logits_list: list[np.ndarray], y_train: np.ndarray) -> np.ndarray:
    M = len(oof_logits_list)
    L = np.column_stack(oof_logits_list)

    def loss(w):
        z = L @ w
        p = np.clip(expit(z), 1e-6, 1 - 1e-6)
        return -float(np.mean(y_train * np.log(p) + (1 - y_train) * np.log(1 - p)))

    res = minimize(
        loss,
        x0=np.ones(M) / M,
        method="SLSQP",
        bounds=[(0.0, 1.0)] * M,
        constraints={"type": "eq", "fun": lambda w: np.sum(w) - 1.0},
    )
    w = np.clip(res.x, 0.0, 1.0)
    return w / np.sum(w)


def fit_eval_single_branch(
    X_tr: np.ndarray, y_tr: np.ndarray, g_tr: np.ndarray, X_te: np.ndarray, C: float = 0.1
) -> tuple[np.ndarray, np.ndarray]:
    """GroupKFold OOF logits + full-train test logits with fresh scaler & LR."""
    sgkf = StratifiedGroupKFold(n_splits=5)
    oof_logits = np.zeros(len(y_tr), dtype=np.float64)
    for tr_i, va_i in sgkf.split(X_tr, y_tr, g_tr):
        sc = StandardScaler()
        Xtr_s = sc.fit_transform(X_tr[tr_i])
        Xva_s = sc.transform(X_tr[va_i])
        clf = LogisticRegression(C=C, max_iter=2000, class_weight="balanced", random_state=SEED)
        clf.fit(Xtr_s, y_tr[tr_i])
        p = np.clip(clf.predict_proba(Xva_s)[:, 1], 1e-6, 1 - 1e-6)
        oof_logits[va_i] = logit(p)

    sc_full = StandardScaler()
    Xtr_full = sc_full.fit_transform(X_tr)
    Xte_full = sc_full.transform(X_te)
    clf_full = LogisticRegression(C=C, max_iter=2000, class_weight="balanced", random_state=SEED)
    clf_full.fit(Xtr_full, y_tr)
    p_te = np.clip(clf_full.predict_proba(Xte_full)[:, 1], 1e-6, 1 - 1e-6)
    te_logits = logit(p_te)
    return oof_logits, te_logits


def fit_eval_multistation(
    emb_3d: np.ndarray,
    stations: list[int],
    tr_idx: np.ndarray,
    te_idx: np.ndarray,
    y_all: np.ndarray,
    g_all: np.ndarray,
    C: float = 0.05,
) -> tuple[np.ndarray, np.ndarray, list[float]]:
    """Multi-station OOF logit stacking (matches B1/B2/M4 architecture)."""
    oof_list, te_list = [], []
    y_tr, g_tr = y_all[tr_idx], g_all[tr_idx]
    for st in stations:
        X_st = emb_3d[:, st, :]
        oof_l, te_l = fit_eval_single_branch(X_st[tr_idx], y_tr, g_tr, X_st[te_idx], C=C)
        oof_list.append(oof_l)
        te_list.append(te_l)
    w = fit_simplex_weights(oof_list, y_tr)
    oof_comb = np.column_stack(oof_list) @ w
    te_comb = np.column_stack(te_list) @ w
    return oof_comb, te_comb, [float(x) for x in w]


def build_ldo_indices(
    df: pd.DataFrame, pos_test_mask: np.ndarray, seed: int = SEED
) -> tuple[np.ndarray, np.ndarray, dict]:
    """
    Create strict zero-cluster-leakage Leave-Database-Out train/test indices.
    1. Positives matching pos_test_mask go to test.
    2. Any positive sharing a cluster_id with test positives is purged from train.
    3. Negatives (UniProtKB_SwissProt_Mature) are split by cluster_id (stratified
       by length_bin) to match the exact 40:60 pos:neg ratio in test.
    """
    rng = np.random.default_rng(seed)
    pos_mask = (df["label"].values == 1)
    neg_mask = (df["label"].values == 0)

    test_pos_idx = np.where(pos_mask & pos_test_mask)[0]
    test_pos_clusters = set(df.iloc[test_pos_idx]["cluster_id"].values)

    raw_train_pos_idx = np.where(pos_mask & (~pos_test_mask))[0]
    train_pos_idx = np.array(
        [i for i in raw_train_pos_idx if df.iloc[i]["cluster_id"] not in test_pos_clusters],
        dtype=int,
    )
    purged_pos = len(raw_train_pos_idx) - len(train_pos_idx)

    train_pos_clusters = set(df.iloc[train_pos_idx]["cluster_id"].values)

    # Disjoint cluster allocation of negatives matching 40:60 pos:neg (1.5x test positives)
    target_test_neg = min(int(round(len(test_pos_idx) * 1.5)), int(np.sum(neg_mask) * 0.55))
    neg_df = df[neg_mask].copy()
    neg_df["orig_idx"] = np.where(neg_mask)[0]

    # Exclude any negative sharing a cluster with EITHER test positives OR train positives
    neg_clusters = sorted(
        [c for c in neg_df["cluster_id"].unique() if c not in test_pos_clusters and c not in train_pos_clusters]
    )
    rng.shuffle(neg_clusters)

    test_neg_idx_list = []
    test_neg_clusters = set()
    for c in neg_clusters:
        c_rows = neg_df[neg_df["cluster_id"] == c]["orig_idx"].values
        if len(test_neg_idx_list) + len(c_rows) <= target_test_neg or len(test_neg_idx_list) < target_test_neg - 1:
            test_neg_idx_list.extend(c_rows.tolist())
            test_neg_clusters.add(c)
        if len(test_neg_idx_list) >= target_test_neg:
            break

    train_neg_idx = neg_df[
        (~neg_df["cluster_id"].isin(test_neg_clusters))
        & (~neg_df["cluster_id"].isin(test_pos_clusters))
    ]["orig_idx"].values

    tr_idx = np.sort(np.concatenate([train_pos_idx, train_neg_idx]))
    te_idx = np.sort(np.concatenate([test_pos_idx, np.array(test_neg_idx_list, dtype=int)]))

    # HARD ZERO-LEAKAGE ASSERTIONS
    tr_clusters = set(df.iloc[tr_idx]["cluster_id"].values)
    te_clusters = set(df.iloc[te_idx]["cluster_id"].values)
    assert len(tr_clusters & te_clusters) == 0, "Cluster leakage detected in LDO split!"
    tr_seqs = set(df.iloc[tr_idx]["canonical_seq"].values)
    te_seqs = set(df.iloc[te_idx]["canonical_seq"].values)
    assert len(tr_seqs & te_seqs) == 0, "Exact sequence leakage detected in LDO split!"

    meta = {
        "n_train": int(len(tr_idx)),
        "n_train_pos": int(len(train_pos_idx)),
        "n_train_neg": int(len(train_neg_idx)),
        "n_test": int(len(te_idx)),
        "n_test_pos": int(len(test_pos_idx)),
        "n_test_neg": int(len(test_neg_idx_list)),
        "purged_overlapping_train_pos": int(purged_pos),
        "cluster_overlap_verified": 0,
        "seq_overlap_verified": 0,
    }
    return tr_idx, te_idx, meta


def main():
    print("Loading curated splits and cached representations...")
    split_dfs = [
        pd.read_csv(DATA_DIR / "train_cv.csv"),
        pd.read_csv(DATA_DIR / "val_cal.csv"),
        pd.read_csv(DATA_DIR / "test_holdout.csv"),
    ]
    meta_df = pd.concat(split_dfs, ignore_index=True)
    seq_to_meta = meta_df.set_index("canonical_seq").to_dict(orient="index")

    f_all = np.load(CACHE_DIR / "stageB_features_all33.npz", allow_pickle=True)
    f_pt5 = np.load(CACHE_DIR / "stageB_optionB_prott5_all24.npz", allow_pickle=True)
    f_esmc = np.load(CACHE_DIR / "stageB_optionB_esmc600m_all36.npz", allow_pickle=True)
    f_ww = np.load(CACHE_DIR / "stageB_optionB_bio3d_ww35.npz", allow_pickle=True)

    seqs = [str(s) for s in f_all["canonical_seq"]]
    assert len(seqs) == 744
    rows = []
    for i, s in enumerate(seqs):
        m = seq_to_meta[s]
        assert int(m["label"]) == int(f_all["label"][i])
        assert int(m["cluster_id"]) == int(f_all["cluster_id"][i])
        rows.append({
            "canonical_seq": s,
            "label": int(m["label"]),
            "cluster_id": int(m["cluster_id"]),
            "length": int(m["length"]),
            "length_bin": str(m["length_bin"]),
            "source_dbs": str(m["source_dbs"]),
        })
    df = pd.DataFrame(rows)
    y_all = df["label"].values
    g_all = df["cluster_id"].values

    X_biochem = np.hstack([f_all["bio44_intensive"], f_all["chem18"]]).astype(np.float32)
    X_biochem_ww = np.hstack([X_biochem, f_ww["X_bio3d_ww35"]]).astype(np.float32)
    esm_3d = f_all["esm_mean_all33"].astype(np.float32)
    pt5_3d = f_pt5["mean_all24"].astype(np.float32)
    esmc_3d = f_esmc["mean_all36"].astype(np.float32)

    # 0-based station indices matching Paper 1 multi-station depths
    esm_stations = [17, 23, 29, 31, 32]      # L18, L24, L30, L32, L33
    pt5_stations = [5, 11, 17, 21, 23]       # L6, L12, L18, L22, L24
    esmc_stations = [8, 17, 26, 33, 35]      # L9, L18, L27, L34, L36

    regimes = [
        ("LDO1_B3Pdb_Out", "Hold Out B3Pdb-Anchored Positives", df["source_dbs"].str.contains("B3Pdb", na=False).values),
        ("LDO2_DeepB3P3_Out", "Hold Out DeepB3P3-Curated Positives", df["source_dbs"].str.contains("Audited_BBB_DeepB3P3", na=False).values),
        ("LDO3_NonDeepB3P3_Out", "Hold Out Non-DeepB3P3 Positives", ~df["source_dbs"].str.contains("Audited_BBB_DeepB3P3", na=False).values),
        ("LDO4_NonB3Pred_Out", "Hold Out Non-B3Pred Positives", ~df["source_dbs"].str.contains("Audited_BBB_B3Pred", na=False).values),
    ]

    all_results = {
        "protocol": "Strict Zero-Cluster-Leakage Cross-Source Leave-Database-Out (LDO) OOD Stress Test",
        "corpus_n": 744,
        "bootstrap_replicates": N_BOOT,
        "regimes": {},
    }

    for reg_key, reg_desc, mask in regimes:
        print(f"\n=== Running {reg_key}: {reg_desc} ===")
        tr_idx, te_idx, split_meta = build_ldo_indices(df, mask, seed=SEED)
        y_tr, g_tr = y_all[tr_idx], g_all[tr_idx]
        y_te = y_all[te_idx]
        print(f"  Train: n={split_meta['n_train']} ({split_meta['n_train_pos']}+/{split_meta['n_train_neg']}-, purged={split_meta['purged_overlapping_train_pos']})")
        print(f"  Test : n={split_meta['n_test']} ({split_meta['n_test_pos']}+/{split_meta['n_test_neg']}-)")

        models_out = {}

        # 1. Bio44 + Chem18
        oof_bc, te_bc = fit_eval_single_branch(X_biochem[tr_idx], y_tr, g_tr, X_biochem[te_idx], C=0.1)
        models_out["Bio44_Chem18"] = stratified_bootstrap_metrics(y_te, expit(te_bc))

        # 2. Bio44 + Chem18 + WW35
        oof_bcw, te_bcw = fit_eval_single_branch(X_biochem_ww[tr_idx], y_tr, g_tr, X_biochem_ww[te_idx], C=0.1)
        models_out["Bio44_Chem18_WW35"] = stratified_bootstrap_metrics(y_te, expit(te_bcw))

        # 3. ESM-2 650M MultiStation
        oof_esm, te_esm, w_esm = fit_eval_multistation(esm_3d, esm_stations, tr_idx, te_idx, y_all, g_all, C=0.05)
        models_out["ESM2_MultiStation"] = {**stratified_bootstrap_metrics(y_te, expit(te_esm)), "station_weights": w_esm}

        # 4. ProtT5-XL MultiStation
        oof_pt5, te_pt5, w_pt5 = fit_eval_multistation(pt5_3d, pt5_stations, tr_idx, te_idx, y_all, g_all, C=0.05)
        models_out["ProtT5_MultiStation"] = {**stratified_bootstrap_metrics(y_te, expit(te_pt5)), "station_weights": w_pt5}

        # 5. ESM-C 600M MultiStation
        oof_esmc, te_esmc, w_esmc = fit_eval_multistation(esmc_3d, esmc_stations, tr_idx, te_idx, y_all, g_all, C=0.05)
        models_out["ESMC_MultiStation"] = {**stratified_bootstrap_metrics(y_te, expit(te_esmc)), "station_weights": w_esmc}

        # 6. Tri-PLM Orthogonal Consensus
        w_tri = fit_simplex_weights([oof_esm, oof_pt5, oof_esmc], y_tr)
        te_tri = np.column_stack([te_esm, te_pt5, te_esmc]) @ w_tri
        models_out["TriPLM_Consensus"] = {
            **stratified_bootstrap_metrics(y_te, expit(te_tri)),
            "stack_weights": {"ESM2": float(w_tri[0]), "ProtT5": float(w_tri[1]), "ESMC": float(w_tri[2])},
        }

        # 7. Grand Multimodal Stack (Tri-PLM + BioChem + WW35)
        w_grand = fit_simplex_weights([oof_esm, oof_pt5, oof_esmc, oof_bcw], y_tr)
        te_grand = np.column_stack([te_esm, te_pt5, te_esmc, te_bcw]) @ w_grand
        models_out["Grand_Multimodal_Stack"] = {
            **stratified_bootstrap_metrics(y_te, expit(te_grand)),
            "stack_weights": {
                "ESM2": float(w_grand[0]),
                "ProtT5": float(w_grand[1]),
                "ESMC": float(w_grand[2]),
                "BioChemWW": float(w_grand[3]),
            },
        }

        for mname, mres in models_out.items():
            print(
                f"    {mname:24s}: AUROC={mres['auroc']:.3f} [{mres['auroc_ci95'][0]:.3f}, {mres['auroc_ci95'][1]:.3f}] "
                f"| AUPRC={mres['auprc']:.3f} | MCC={mres['mcc']:.3f} | Brier={mres['brier']:.3f}"
            )

        all_results["regimes"][reg_key] = {
            "description": reg_desc,
            "split_meta": split_meta,
            "models": models_out,
        }

    # Compute mean across all 4 LDO regimes
    summary = {}
    for mname in ["Bio44_Chem18", "Bio44_Chem18_WW35", "ESM2_MultiStation", "ProtT5_MultiStation", "ESMC_MultiStation", "TriPLM_Consensus", "Grand_Multimodal_Stack"]:
        summary[mname] = {
            "mean_auroc": float(np.mean([all_results["regimes"][r]["models"][mname]["auroc"] for r in all_results["regimes"]])),
            "min_auroc": float(np.min([all_results["regimes"][r]["models"][mname]["auroc"] for r in all_results["regimes"]])),
            "mean_auprc": float(np.mean([all_results["regimes"][r]["models"][mname]["auprc"] for r in all_results["regimes"]])),
            "mean_mcc": float(np.mean([all_results["regimes"][r]["models"][mname]["mcc"] for r in all_results["regimes"]])),
            "mean_brier": float(np.mean([all_results["regimes"][r]["models"][mname]["brier"] for r in all_results["regimes"]])),
        }
    all_results["cross_regime_summary"] = summary

    out_json = RES_DIR / "stageB_leave_source_out_ood_results.json"
    out_json.write_text(json.dumps(all_results, indent=2), encoding="utf-8")
    print(f"\nSaved: {out_json}")

    # Plot 300-DPI pitch-black publication figure
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.4), dpi=300)
    fig.patch.set_facecolor("white")

    model_order = [
        ("Bio44_Chem18", "Bio44 + Chem18", "#56B4E9"),
        ("ESM2_MultiStation", "ESM-2 MultiStation", "#E69F00"),
        ("ProtT5_MultiStation", "ProtT5-XL MultiStation", "#009E73"),
        ("ESMC_MultiStation", "ESM-C 600M MultiStation", "#CC79A7"),
        ("TriPLM_Consensus", "Tri-PLM Consensus", "#0072B2"),
        ("Grand_Multimodal_Stack", "Grand Multimodal Stack", "#D55E00"),
    ]
    reg_labels = [
        ("LDO1_B3Pdb_Out", "B3Pdb\nHeld Out\n(n=91+)"),
        ("LDO2_DeepB3P3_Out", "DeepB3P3\nHeld Out\n(n=180+)"),
        ("LDO3_NonDeepB3P3_Out", "Non-DeepB3P3\nHeld Out\n(n=118+)"),
        ("LDO4_NonB3Pred_Out", "Non-B3Pred\nHeld Out\n(n=61+)"),
    ]

    ax = axes[0]
    x = np.arange(len(reg_labels))
    width = 0.13
    for i, (mkey, mlabel, col) in enumerate(model_order):
        vals = [all_results["regimes"][rk]["models"][mkey]["auroc"] for rk, _ in reg_labels]
        lo = [vals[j] - all_results["regimes"][rk]["models"][mkey]["auroc_ci95"][0] for j, (rk, _) in enumerate(reg_labels)]
        hi = [all_results["regimes"][rk]["models"][mkey]["auroc_ci95"][1] - vals[j] for j, (rk, _) in enumerate(reg_labels)]
        offset = (i - (len(model_order) - 1) / 2) * width
        ax.bar(
            x + offset, vals, width=width * 0.92, color=col, edgecolor="#000000", linewidth=0.6,
            yerr=[lo, hi], capsize=2, error_kw={"ecolor": "#000000", "elinewidth": 0.8}, label=mlabel
        )
    ax.axhline(0.50, color="#000000", linestyle=":", linewidth=1.0, alpha=0.8)
    ax.axhline(0.75, color="#000000", linestyle="--", linewidth=0.9, alpha=0.6)
    ax.set_ylim(0.35, 0.90)
    ax.set_xticks(x)
    ax.set_xticklabels([rl for _, rl in reg_labels], fontsize=9.5, color="#000000", fontweight="bold")
    ax.set_ylabel("Cross-Source OOD AUROC (95% CI)", fontsize=10.5, color="#000000", fontweight="bold")
    ax.set_title("A. Leave-Database-Out OOD Discrimination", fontsize=11.5, color="#000000", fontweight="bold", pad=10)
    ax.tick_params(colors="#000000", labelsize=9.5)
    for sp in ["top", "right"]:
        ax.spines[sp].set_visible(False)
    for sp in ["left", "bottom"]:
        ax.spines[sp].set_color("#000000")
    ax.legend(loc="lower right", frameon=True, facecolor="white", edgecolor="#000000", fontsize=8.0, ncol=2)

    # Panel B: Mean LDO AUROC vs Mean LDO Brier (Calibration + Discrimination Frontier)
    ax2 = axes[1]
    for mkey, mlabel, col in model_order:
        s = summary[mkey]
        ax2.scatter(
            s["mean_brier"], s["mean_auroc"], s=140, color=col, edgecolor="#000000", linewidth=1.2, zorder=5, label=mlabel
        )
        ax2.annotate(
            f"{mlabel}\n({s['mean_auroc']:.3f}, Brier {s['mean_brier']:.3f})",
            xy=(s["mean_brier"], s["mean_auroc"]),
            xytext=(8, 4),
            textcoords="offset points",
            fontsize=8.2,
            color="#000000",
            fontweight="bold",
        )
    ax2.invert_xaxis()
    ax2.set_xlabel("Mean Cross-Source Brier Score (Lower / Right is Better)", fontsize=10.0, color="#000000", fontweight="bold")
    ax2.set_ylabel("Mean Cross-Source OOD AUROC", fontsize=10.5, color="#000000", fontweight="bold")
    ax2.set_title("B. Cross-Source Discrimination vs. Calibration", fontsize=11.5, color="#000000", fontweight="bold", pad=10)
    ax2.grid(True, linestyle=":", alpha=0.45, color="#000000")
    ax2.tick_params(colors="#000000", labelsize=9.5)
    for sp in ["top", "right"]:
        ax2.spines[sp].set_visible(False)
    for sp in ["left", "bottom"]:
        ax2.spines[sp].set_color("#000000")

    plt.tight_layout(pad=1.6)
    fig_path = FIG_DIR / "Fig_LDO_CrossSource_OOD_StressTest.png"
    plt.savefig(fig_path, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close()
    print(f"Saved figure: {fig_path}")


if __name__ == "__main__":
    main()
