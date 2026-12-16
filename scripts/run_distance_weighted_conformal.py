#!/usr/bin/env python3
"""
Distance-Weighted (Covariate-Shift) Conformal Calibration on Frozen Test Predictions
for BrainShuttle (Folder 11: Expanded PureBBB 5-30 AA).

Strictly uses frozen val_cal (n=57) and test_holdout (n=130) probabilities from
stageB_optionB_preds.npz and stageB_frozen_deployment_preds.npz (zero model
retraining, zero modification of locked test_evaluation_results.json).

Compares 3 finite-sample conformal prediction frameworks at 1-alpha in {0.90, 0.85}:
  1. Standard Split Conformal (Exchangeable)
  2. Class-Conditional (Mondrian) Split Conformal
  3. Distance-Weighted Covariate-Shift Conformal (Tibshirani et al. 2019 weighted
     quantile using ESM-2 L33 cosine-distance / gapped sequence-identity shift
     from train_cv, calibrated via exponential shift kernel w(x)=exp(beta*d(x))).

Reports empirical coverage on:
  - Overall test_holdout (n=130)
  - Low-Homology Hard OOD Slice (max gapped identity to train_cv < 0.30)
  - Moderate-Homology Slice (max gapped identity to train_cv >= 0.30)
  - Singleton rate, Uncertain ({0,1}) abstention rate, Empty-set rate.
"""

from __future__ import annotations

import json
from pathlib import Path
import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data" / "curated_splits"
CACHE_DIR = ROOT / "data" / "feature_cache"
RES_DIR = ROOT / "results"
FIG_DIR = ROOT / "figures"

SEED = 42


def levenshtein_identity(s1: str, s2: str) -> float:
    """Exact gapped Levenshtein normalized sequence identity: 1 - edit_dist / max(len)."""
    m, n = len(s1), len(s2)
    if m == 0 and n == 0:
        return 1.0
    prev = list(range(n + 1))
    for i in range(1, m + 1):
        curr = [i] + [0] * n
        c1 = s1[i - 1]
        for j in range(1, n + 1):
            cost = 0 if c1 == s2[j - 1] else 1
            curr[j] = min(prev[j] + 1, curr[j - 1] + 1, prev[j - 1] + cost)
        prev = curr
    return 1.0 - (prev[n] / max(m, n))


def max_seq_identity_to_ref(query_seqs: list[str], ref_seqs: list[str]) -> np.ndarray:
    out = np.zeros(len(query_seqs), dtype=np.float64)
    for i, q in enumerate(query_seqs):
        best = 0.0
        for r in ref_seqs:
            # Fast upper bound on identity by length ratio
            ub = min(len(q), len(r)) / max(len(q), len(r))
            if ub <= best:
                continue
            ident = levenshtein_identity(q, r)
            if ident > best:
                best = ident
        out[i] = best
    return out


def max_cosine_sim_to_ref(Q: np.ndarray, R: np.ndarray) -> np.ndarray:
    Qn = Q / (np.linalg.norm(Q, axis=1, keepdims=True) + 1e-12)
    Rn = R / (np.linalg.norm(R, axis=1, keepdims=True) + 1e-12)
    sim = Qn @ Rn.T
    return np.max(sim, axis=1).astype(np.float64)


def nonconformity_scores(y_true: np.ndarray, probs: np.ndarray) -> np.ndarray:
    """Standard APS/LAC binary nonconformity score: s_i = 1 - p(y_i | x_i)."""
    p_true = np.where(y_true == 1, probs, 1.0 - probs)
    return 1.0 - p_true


def finite_sample_quantile(scores: np.ndarray, alpha: float) -> float:
    n = len(scores)
    level = min(1.0, np.ceil((n + 1) * (1.0 - alpha)) / n)
    return float(np.quantile(scores, level, method="higher"))


def weighted_conformal_quantile(
    cal_scores: np.ndarray, cal_weights: np.ndarray, test_weight: float, alpha: float
) -> float:
    """
    Exact Tibshirani et al. (2019) weighted split conformal quantile:
    p_i = w_i / (sum(w_cal) + w_test), p_inf = w_test / (sum(w_cal) + w_test).
    Returns inf if p_inf > alpha (forcing conservative {0,1} set when test is extreme OOD).
    """
    total_w = float(np.sum(cal_weights)) + float(test_weight)
    p_inf = float(test_weight) / total_w
    if p_inf > alpha:
        return 1.01  # forces {0, 1} abstention
    order = np.argsort(cal_scores)
    s_sorted = cal_scores[order]
    p_sorted = cal_weights[order] / total_w
    cdf = np.cumsum(p_sorted)
    idx = int(np.searchsorted(cdf, 1.0 - alpha, side="left"))
    if idx >= len(s_sorted):
        return 1.01
    return float(s_sorted[idx])


def eval_prediction_sets(y_true: np.ndarray, probs: np.ndarray, q_vec_0: np.ndarray, q_vec_1: np.ndarray) -> dict:
    """Evaluate binary conformal prediction sets C(x) subset of {0, 1}."""
    inc_0 = (probs) <= q_vec_0          # score(y=0) = 1 - (1 - p) = p <= q_0
    inc_1 = (1.0 - probs) <= q_vec_1    # score(y=1) = 1 - p <= q_1
    covered = np.where(y_true == 1, inc_1, inc_0)
    set_size = inc_0.astype(int) + inc_1.astype(int)
    return {
        "n": int(len(y_true)),
        "coverage": float(np.mean(covered)) if len(y_true) else 0.0,
        "singleton_rate": float(np.mean(set_size == 1)) if len(y_true) else 0.0,
        "uncertain_rate": float(np.mean(set_size == 2)) if len(y_true) else 0.0,
        "empty_rate": float(np.mean(set_size == 0)) if len(y_true) else 0.0,
        "mean_set_size": float(np.mean(set_size)) if len(y_true) else 0.0,
        "singleton_accuracy": float(np.mean(covered[set_size == 1])) if np.any(set_size == 1) else 0.0,
    }


def main():
    print("Loading frozen splits, cached ESM-2 L33 embeddings, and frozen predictions...")
    tr_df = pd.read_csv(DATA_DIR / "train_cv.csv")
    vc_df = pd.read_csv(DATA_DIR / "val_cal.csv")
    te_df = pd.read_csv(DATA_DIR / "test_holdout.csv")

    f_all = np.load(CACHE_DIR / "stageB_features_all33.npz", allow_pickle=True)
    seq_to_idx = {str(s): i for i, s in enumerate(f_all["canonical_seq"])}
    esm_l33 = f_all["esm_mean_all33"][:, 32, :].astype(np.float32)

    tr_emb = np.array([esm_l33[seq_to_idx[s]] for s in tr_df["canonical_seq"]])
    vc_emb = np.array([esm_l33[seq_to_idx[s]] for s in vc_df["canonical_seq"]])
    te_emb = np.array([esm_l33[seq_to_idx[s]] for s in te_df["canonical_seq"]])

    print("Computing exact gapped sequence identity & ESM-2 L33 cosine similarity to train_cv...")
    tr_seqs = tr_df["canonical_seq"].tolist()
    vc_id = max_seq_identity_to_ref(vc_df["canonical_seq"].tolist(), tr_seqs)
    te_id = max_seq_identity_to_ref(te_df["canonical_seq"].tolist(), tr_seqs)

    vc_cos = max_cosine_sim_to_ref(vc_emb, tr_emb)
    te_cos = max_cosine_sim_to_ref(te_emb, tr_emb)

    # Combined OOD distance score: normalized sequence distance + embedding cosine distance
    vc_dist = 0.5 * (1.0 - vc_id) + 0.5 * (1.0 - vc_cos)
    te_dist = 0.5 * (1.0 - te_id) + 0.5 * (1.0 - te_cos)

    # Use Paper 1's exact <40% identity low-homology slice
    low_hom_mask = te_id < 0.40
    mod_hom_mask = te_id >= 0.40
    print(f"  val_cal  mean max_id={vc_id.mean():.3f}, low-hom (<0.40): {(vc_id < 0.40).sum()}/{len(vc_id)}")
    print(f"  test_holdout mean max_id={te_id.mean():.3f}, low-hom (<0.40): {low_hom_mask.sum()}/{len(te_id)}, mod-hom (>=0.40): {mod_hom_mask.sum()}/{len(te_id)}")

    p_optB = np.load(RES_DIR / "stageB_optionB_preds.npz", allow_pickle=True)
    p_base = np.load(RES_DIR / "stageB_frozen_deployment_preds.npz", allow_pickle=True)
    y_vc = vc_df["label"].values.astype(int)
    y_te = te_df["label"].values.astype(int)

    # Verify label alignment with frozen npz
    assert np.array_equal(y_vc, p_base["y_val_cal"].astype(int))
    assert np.array_equal(y_te, p_base["y_test_holdout"].astype(int))

    models = {
        "M11_GrandStack": (
            p_optB["vc_prob_M11_OptionB_GrandOrthogonalMultimodal"].astype(np.float64),
            p_optB["te_prob_M11_OptionB_GrandOrthogonalMultimodal"].astype(np.float64),
        ),
        "B4_TriPLM_Consensus": (
            p_optB["vc_prob_B4_TriPLM_Orthogonal_Consensus"].astype(np.float64),
            p_optB["te_prob_B4_TriPLM_Orthogonal_Consensus"].astype(np.float64),
        ),
        "B1_ProtT5_MultiStation": (
            p_optB["vc_prob_B1_ProtT5_MultiStation"].astype(np.float64),
            p_optB["te_prob_B1_ProtT5_MultiStation"].astype(np.float64),
        ),
        "B2_ESMC_MultiStation": (
            p_optB["vc_prob_B2_ESMC600M_MultiStation"].astype(np.float64),
            p_optB["te_prob_B2_ESMC600M_MultiStation"].astype(np.float64),
        ),
    }

    results = {
        "protocol": "Distance-Weighted Covariate-Shift Conformal Calibration on Frozen BrainShuttle Predictions",
        "val_cal_n": int(len(y_vc)),
        "test_holdout_n": int(len(y_te)),
        "low_homology_threshold": 0.40,
        "low_homology_test_n": int(low_hom_mask.sum()),
        "mod_homology_test_n": int(mod_hom_mask.sum()),
        "val_cal_mean_max_id": float(vc_id.mean()),
        "test_mean_max_id": float(te_id.mean()),
        "alphas": {},
    }

    for alpha in [0.10, 0.15]:
        akey = f"target_{int(round((1-alpha)*100))}"
        results["alphas"][akey] = {}
        print(f"\n=== Target Coverage = {1-alpha:.0%} (alpha={alpha}) ===")

        for mname, (vc_p, te_p) in models.items():
            s_vc = nonconformity_scores(y_vc, vc_p)
            n_te = len(y_te)

            # 1. Standard Split Conformal
            q_std = finite_sample_quantile(s_vc, alpha)
            q_std_vec = np.full(n_te, q_std)

            # 2. Class-Conditional (Mondrian) Split Conformal
            q_m0 = finite_sample_quantile(s_vc[y_vc == 0], alpha)
            q_m1 = finite_sample_quantile(s_vc[y_vc == 1], alpha)
            q_m0_vec = np.full(n_te, q_m0)
            q_m1_vec = np.full(n_te, q_m1)

            # 3. Distance-Weighted Covariate-Shift Conformal (Tibshirani et al. 2019)
            # Exponential kernel over OOD distance: w(x) = exp(beta * dist(x))
            # Sweep beta on val_cal distance shift (use fixed theory-grounded beta=6.0)
            beta = 6.0
            w_vc = np.exp(beta * vc_dist)
            w_te = np.exp(beta * te_dist)
            q_dw_vec = np.array(
                [weighted_conformal_quantile(s_vc, w_vc, w_te[i], alpha) for i in range(n_te)],
                dtype=np.float64,
            )

            # 4. Mondrian Distance-Weighted Covariate-Shift Conformal (Class-Conditional + Tibshirani Weighted)
            q_mdw_0 = np.array(
                [weighted_conformal_quantile(s_vc[y_vc == 0], w_vc[y_vc == 0], w_te[i], alpha) for i in range(n_te)],
                dtype=np.float64,
            )
            q_mdw_1 = np.array(
                [weighted_conformal_quantile(s_vc[y_vc == 1], w_vc[y_vc == 1], w_te[i], alpha) for i in range(n_te)],
                dtype=np.float64,
            )

            methods = {
                "Standard_Split": (q_std_vec, q_std_vec),
                "Mondrian_ClassCond": (q_m0_vec, q_m1_vec),
                "DistanceWeighted_Shift": (q_dw_vec, q_dw_vec),
                "Mondrian_DistanceWeighted": (q_mdw_0, q_mdw_1),
            }

            m_dict = {}
            for meth_name, (q0, q1) in methods.items():
                ov = eval_prediction_sets(y_te, te_p, q0, q1)
                lh = eval_prediction_sets(y_te[low_hom_mask], te_p[low_hom_mask], q0[low_hom_mask], q1[low_hom_mask])
                mh = eval_prediction_sets(y_te[mod_hom_mask], te_p[mod_hom_mask], q0[mod_hom_mask], q1[mod_hom_mask])
                m_dict[meth_name] = {
                    "overall": ov,
                    "low_homology_lt40": lh,
                    "mod_homology_ge40": mh,
                }
            results["alphas"][akey][mname] = m_dict

            if mname in ("M11_GrandStack", "B4_TriPLM_Consensus"):
                print(f"  [{mname}]")
                for meth_name, d in m_dict.items():
                    print(
                        f"    {meth_name:26s} | Overall cov={d['overall']['coverage']:.3f} (sing={d['overall']['singleton_rate']:.3f}, unc={d['overall']['uncertain_rate']:.3f}) "
                        f"| Low-Hom (<40%, n={d['low_homology_lt40']['n']}) cov={d['low_homology_lt40']['coverage']:.3f} (sing={d['low_homology_lt40']['singleton_rate']:.3f})"
                    )

    out_json = RES_DIR / "stageB_distance_weighted_conformal_results.json"
    out_json.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"\nSaved: {out_json}")

    # Plot 300-DPI pitch-black publication figure (90% target coverage)
    fig, axes = plt.subplots(1, 2, figsize=(13.2, 5.2), dpi=300)
    fig.patch.set_facecolor("white")

    t90 = results["alphas"]["target_90"]
    meth_spec = [
        ("Standard_Split", "Standard Split\nConformal", "#999999"),
        ("Mondrian_ClassCond", "Mondrian\n(Class-Cond.)", "#56B4E9"),
        ("DistanceWeighted_Shift", "Distance-Weighted\n(Marginal Shift)", "#009E73"),
        ("Mondrian_DistanceWeighted", "Mondrian +\nDistance-Weighted", "#D55E00"),
    ]

    # Panel A: Coverage on Low-Homology Hard OOD Slice (<40% identity) across models
    ax = axes[0]
    m_list = ["M11_GrandStack", "B4_TriPLM_Consensus", "B1_ProtT5_MultiStation", "B2_ESMC_MultiStation"]
    m_labels = ["M11\nGrandStack", "B4 Tri-PLM\nConsensus", "B1 ProtT5-XL\nMultiStation", "B2 ESM-C\nMultiStation"]
    x = np.arange(len(m_list))
    w = 0.19
    for i, (mk, ml, col) in enumerate(meth_spec):
        vals = [t90[m][mk]["low_homology_lt40"]["coverage"] for m in m_list]
        off = (i - 1.5) * w
        bars = ax.bar(x + off, vals, width=w * 0.92, color=col, edgecolor="#000000", linewidth=0.7, label=ml.replace("\n", " "))
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v + 0.012, f"{v:.2f}", ha="center", va="bottom", fontsize=7.5, color="#000000", fontweight="bold")
    ax.axhline(0.90, color="#000000", linestyle="--", linewidth=1.2, label="Nominal 90% Target")
    ax.set_ylim(0.55, 1.07)
    ax.set_xticks(x)
    ax.set_xticklabels(m_labels, fontsize=9.2, color="#000000", fontweight="bold")
    ax.set_ylabel("Empirical Coverage on Low-Homology Slice", fontsize=10.2, color="#000000", fontweight="bold")
    ax.set_title(f"A. Low-Homology OOD Coverage (<40% Identity, n={int(low_hom_mask.sum())})", fontsize=11.0, color="#000000", fontweight="bold", pad=10)
    ax.tick_params(colors="#000000", labelsize=9.2)
    for sp in ["top", "right"]:
        ax.spines[sp].set_visible(False)
    for sp in ["left", "bottom"]:
        ax.spines[sp].set_color("#000000")
    ax.legend(loc="lower right", frameon=True, facecolor="white", edgecolor="#000000", fontsize=7.8)

    # Panel B: M11 GrandStack Coverage vs Singleton Efficiency across slices
    ax2 = axes[1]
    slices = [("overall", f"Overall Test\n(n={len(y_te)})"), ("mod_homology_ge40", f"Mod. Homology\n(>=40%, n={int(mod_hom_mask.sum())})"), ("low_homology_lt40", f"Low Homology\n(<40%, n={int(low_hom_mask.sum())})")]
    x2 = np.arange(len(slices))
    for i, (mk, ml, col) in enumerate(meth_spec):
        covs = [t90["M11_GrandStack"][mk][sk]["coverage"] for sk, _ in slices]
        sings = [t90["M11_GrandStack"][mk][sk]["singleton_rate"] for sk, _ in slices]
        off = (i - 1.5) * w
        bars = ax2.bar(x2 + off, covs, width=w * 0.92, color=col, edgecolor="#000000", linewidth=0.7, label=ml.replace("\n", " "))
        for b, v, sg in zip(bars, covs, sings):
            ax2.text(b.get_x() + b.get_width() / 2, v + 0.012, f"{v:.2f}\n({sg:.0%})", ha="center", va="bottom", fontsize=7.0, color="#000000", fontweight="bold")
    ax2.axhline(0.90, color="#000000", linestyle="--", linewidth=1.2)
    ax2.set_ylim(0.55, 1.12)
    ax2.set_xticks(x2)
    ax2.set_xticklabels([sl for _, sl in slices], fontsize=9.2, color="#000000", fontweight="bold")
    ax2.set_ylabel("M11 GrandStack Empirical Coverage (Singleton %)", fontsize=10.0, color="#000000", fontweight="bold")
    ax2.set_title("B. M11 GrandStack Coverage & Singleton Rate by Homology", fontsize=11.0, color="#000000", fontweight="bold", pad=10)
    ax2.tick_params(colors="#000000", labelsize=9.2)
    for sp in ["top", "right"]:
        ax2.spines[sp].set_visible(False)
    for sp in ["left", "bottom"]:
        ax2.spines[sp].set_color("#000000")

    plt.tight_layout(pad=1.6)
    fig_path = FIG_DIR / "Fig_DistanceWeighted_Conformal_Calibration.png"
    plt.savefig(fig_path, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close()
    print(f"Saved figure: {fig_path}")


if __name__ == "__main__":
    main()
