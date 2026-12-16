"""
Gate C — Single-Shot Cryptographically Locked Test Evaluation (evaluate_locked_test_once.py).

Enforces Gate C Assertion 12 (Protocol v2.2 ZERO_LEAKAGE_CERTIFIED):
  1. Non-overwrite lock: aborts if results/test_evaluation_results.json exists (unless --verify-reproducibility).
  2. Re-verifies SHA-256 hashes of all 4 split CSVs, feature caches, frozen deployment predictions,
     and stageB_train_cv_and_val_cal_results.json against pre_unlock_manifest.json.
  3. Evaluates all pre-registered tracks on Test_Holdout (n = 130: 52 Pos, 78 Neg, 97 clusters) using
     frozen 5-fold x 3-seed deployment probabilities, frozen Train_CV thresholds, and frozen Val_Cal
     exact split-conformal quantiles.
  4. Computes 2,000-replicate within-class stratified sequence bootstrap AND 2,000-replicate
     cluster-stratified block bootstrap, plus Holm-Bonferroni (m = 9) step-down adjusted p-values
     against both primary baselines (M5a_L33 and M1_CatBoost).
  5. Computes out-of-sample Train_CV-fit Ridge length predictability R^2 on Test_Holdout and full
     subgroup audits (<40% global ID slice, neutral/acidic positives, Cys>=2, hard cationic/Cys negatives).
"""

import hashlib
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from rapidfuzz import process as rf_process
from rapidfuzz.distance import Levenshtein
from sklearn.linear_model import Ridge
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    matthews_corrcoef,
    roc_auc_score,
)

BASE_DIR = Path(__file__).resolve().parents[1]
SPLIT_DIR = BASE_DIR / "data" / "curated_splits"
CACHE_DIR = BASE_DIR / "data" / "feature_cache"
RES_DIR = BASE_DIR / "results"


def sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def compute_ece(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10) -> float:
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(y_true)
    for b0, b1 in zip(bins[:-1], bins[1:]):
        mask = (y_prob >= b0) & (y_prob <= b1 if b1 == 1.0 else y_prob < b1)
        if np.any(mask):
            ece += (np.sum(mask) / n) * abs(float(np.mean(y_true[mask])) - float(np.mean(y_prob[mask])))
    return float(ece)


def stratified_bootstrap_ci_and_paired(
    y: np.ndarray, p_model: np.ndarray, p_base: np.ndarray, th_model: float, n_boot: int = 2000, seed: int = 42
):
    rng = np.random.default_rng(seed)
    pos_idx = np.where(y == 1)[0]
    neg_idx = np.where(y == 0)[0]
    n_pos, n_neg = len(pos_idx), len(neg_idx)

    aucs, f1s, deltas = np.zeros(n_boot), np.zeros(n_boot), np.zeros(n_boot)
    bin_pred = (p_model >= th_model).astype(int)

    for b in range(n_boot):
        sp = rng.choice(pos_idx, size=n_pos, replace=True)
        sn = rng.choice(neg_idx, size=n_neg, replace=True)
        idx = np.concatenate([sp, sn])
        yb = y[idx]
        pm = p_model[idx]
        pb = p_base[idx]
        aucs[b] = roc_auc_score(yb, pm)
        f1s[b] = f1_score(yb, bin_pred[idx], zero_division=0)
        deltas[b] = aucs[b] - roc_auc_score(yb, pb)

    # Two-sided paired bootstrap p-value
    p_le0 = float(np.mean(deltas <= 0.0))
    p_ge0 = float(np.mean(deltas >= 0.0))
    p_two = min(1.0, 2.0 * min(p_le0, p_ge0))
    return {
        "auc_ci95_strat": [round(float(np.quantile(aucs, 0.025)), 4), round(float(np.quantile(aucs, 0.975)), 4)],
        "f1_ci95_strat": [round(float(np.quantile(f1s, 0.025)), 4), round(float(np.quantile(f1s, 0.975)), 4)],
        "delta_auc": round(float(roc_auc_score(y, p_model) - roc_auc_score(y, p_base)), 4),
        "delta_auc_ci95_strat": [round(float(np.quantile(deltas, 0.025)), 4), round(float(np.quantile(deltas, 0.975)), 4)],
        "paired_p_raw": round(p_two, 4),
    }


def cluster_block_bootstrap_paired(
    y: np.ndarray, cids: np.ndarray, p_model: np.ndarray, p_base: np.ndarray, n_boot: int = 2000, seed: int = 123
):
    """L2: Cluster-stratified block bootstrap resampling whole positive and negative clusters."""
    rng = np.random.default_rng(seed)
    df = pd.DataFrame({"y": y, "cid": cids, "pm": p_model, "pb": p_base})
    pos_cids = df.groupby("cid")["y"].max()
    c_pos = pos_cids[pos_cids == 1].index.to_numpy()
    c_neg = pos_cids[pos_cids == 0].index.to_numpy()
    cid_to_rows = {c: df.index[df["cid"] == c].to_numpy() for c in pos_cids.index}

    aucs, deltas = [], []
    for _ in range(n_boot):
        sp = rng.choice(c_pos, size=len(c_pos), replace=True)
        sn = rng.choice(c_neg, size=len(c_neg), replace=True)
        idx = np.concatenate([cid_to_rows[c] for c in np.concatenate([sp, sn])])
        yb = y[idx]
        if len(np.unique(yb)) < 2:
            continue
        am = roc_auc_score(yb, p_model[idx])
        ab = roc_auc_score(yb, p_base[idx])
        aucs.append(am)
        deltas.append(am - ab)
    aucs = np.array(aucs)
    deltas = np.array(deltas)
    p_two = min(1.0, 2.0 * min(float(np.mean(deltas <= 0.0)), float(np.mean(deltas >= 0.0))))
    return {
        "auc_ci95_cluster_block": [round(float(np.quantile(aucs, 0.025)), 4), round(float(np.quantile(aucs, 0.975)), 4)],
        "delta_auc_ci95_cluster_block": [round(float(np.quantile(deltas, 0.025)), 4), round(float(np.quantile(deltas, 0.975)), 4)],
        "paired_p_cluster_block": round(p_two, 4),
    }


def holm_bonferroni_adjust(p_dict: dict) -> dict:
    """Exact Holm-Bonferroni step-down adjustment over a pre-registered family of m hypotheses."""
    m = len(p_dict)
    ordered = sorted(p_dict.items(), key=lambda kv: kv[1])
    adj = {}
    running_max = 0.0
    for rank_0, (k, p_raw) in enumerate(ordered):
        mult = m - rank_0
        p_holm = min(1.0, max(running_max, mult * p_raw))
        running_max = p_holm
        adj[k] = round(float(p_holm), 4)
    return adj


def evaluate_conformal_on_test(p_te: np.ndarray, y_te: np.ndarray, cid_te: np.ndarray, conf_cfg: dict):
    def parse_q(v):
        return float("inf") if v == "inf" else float(v)

    q_m = parse_q(conf_cfg["q_marginal"])
    q_0 = parse_q(conf_cfg["q_mondrian_0"])
    q_1 = parse_q(conf_cfg["q_mondrian_1"])
    q_rep = parse_q(conf_cfg["q_cluster_1rep"])

    # Marginal prediction sets: include y=1 if 1 - p <= q_m; include y=0 if p <= q_m
    inc_1_m = (1.0 - p_te) <= q_m
    inc_0_m = p_te <= q_m
    cov_m = np.where(y_te == 1, inc_1_m, inc_0_m)
    set_size_m = inc_1_m.astype(int) + inc_0_m.astype(int)
    single_mask_m = set_size_m == 1
    single_acc_m = float(np.mean(cov_m[single_mask_m])) if np.any(single_mask_m) else 0.0

    # Mondrian prediction sets: include y=1 if 1 - p <= q_1; include y=0 if p <= q_0
    inc_1_mond = (1.0 - p_te) <= q_1
    inc_0_mond = p_te <= q_0
    cov_mond = np.where(y_te == 1, inc_1_mond, inc_0_mond)
    cov_mond_pos = float(np.mean(inc_1_mond[y_te == 1]))
    cov_mond_neg = float(np.mean(inc_0_mond[y_te == 0]))
    set_size_mond = inc_1_mond.astype(int) + inc_0_mond.astype(int)

    # 1-rep-per-cluster sensitivity on Test_Holdout
    df_t = pd.DataFrame({"cid": cid_te, "p": p_te, "y": y_te})
    rep_t = df_t.groupby("cid", as_index=False).first()
    s_rep = np.where(rep_t["y"].values == 1, 1.0 - rep_t["p"].values, rep_t["p"].values)
    cov_1rep = float(np.mean(s_rep <= q_rep))

    return {
        "nominal_target": round(1.0 - float(conf_cfg["alpha"]), 2),
        "marginal_coverage": round(float(np.mean(cov_m)), 4),
        "marginal_singleton_frac": round(float(np.mean(single_mask_m)), 4),
        "marginal_singleton_acc": round(single_acc_m, 4),
        "mondrian_overall_coverage": round(float(np.mean(cov_mond)), 4),
        "mondrian_pos_coverage": round(cov_mond_pos, 4),
        "mondrian_neg_coverage": round(cov_mond_neg, 4),
        "mondrian_singleton_frac": round(float(np.mean(set_size_mond == 1)), 4),
        "cluster_1rep_coverage": round(cov_1rep, 4),
    }


def main():
    verify_mode = "--verify-reproducibility" in sys.argv
    out_json_path = RES_DIR / "test_evaluation_results.json"

    print("=== GATE C: SINGLE-SHOT CRYPTOGRAPHICALLY LOCKED TEST EVALUATION ===")
    if out_json_path.exists() and not verify_mode:
        raise RuntimeError(
            "GATE C NON-OVERWRITE LOCK TRIGGERED: results/test_evaluation_results.json already exists! "
            "Pass --verify-reproducibility to verify bit-identical reproduction."
        )

    # 1. Verify ALL SHA-256 hashes against pre_unlock_manifest.json
    manifest_path = RES_DIR / "pre_unlock_manifest.json"
    assert manifest_path.exists(), "Missing pre_unlock_manifest.json!"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

    assert sha256_file(SPLIT_DIR / "split_lock_manifest.json") == manifest["split_lock_manifest_sha256"]
    for k, expected_sha in manifest["split_csv_sha256"].items():
        assert sha256_file(SPLIT_DIR / f"{k}.csv") == expected_sha, f"Split CSV hash mismatch on {k}.csv!"
    assert sha256_file(CACHE_DIR / "stageB_features_all33.npz") == manifest["features_npz_sha256"]
    assert sha256_file(CACHE_DIR / "stageB_rdkit_2d_graphs.pt") == manifest["graphs_pt_sha256"]
    assert sha256_file(RES_DIR / "stageB_frozen_deployment_preds.npz") == manifest["frozen_preds_npz_sha256"]
    assert sha256_file(RES_DIR / "stageB_train_cv_and_val_cal_results.json") == manifest["stageB_dev_json_sha256"]
    print("  [PASS Gate C #1] Verified all 9 cryptographic SHA-256 hashes against pre_unlock_manifest.json")

    preds = np.load(RES_DIR / "stageB_frozen_deployment_preds.npz")
    feat_data = np.load(CACHE_DIR / "stageB_features_all33.npz", allow_pickle=True)
    df_tr = pd.read_csv(SPLIT_DIR / "train_cv.csv")
    df_vc = pd.read_csv(SPLIT_DIR / "val_cal.csv")
    df_te = pd.read_csv(SPLIT_DIR / "test_holdout.csv")

    y_tr = preds["y_train_cv"]
    len_tr = preds["len_train_cv"]
    y_te = preds["y_test_holdout"]
    cid_te = preds["cid_test_holdout"]
    len_te = preds["len_test_holdout"]

    # Extract test-set motif columns for subgroup audits
    idx_test = np.where(feat_data["partition"] == "test_holdout")[0]
    motifs_te = pd.DataFrame(feat_data["motifs_matrix"][idx_test], columns=feat_data["motif_names"].tolist())

    # Identify ultra-strict <40% global homology slice on Test_Holdout vs (Train_CV U Val_Cal)
    dev_seqs = df_tr["canonical_seq"].tolist() + df_vc["canonical_seq"].tolist()
    te_seqs = df_te["canonical_seq"].tolist()
    d_mat = rf_process.cdist(te_seqs, dev_seqs, scorer=Levenshtein.distance, workers=-1, dtype=np.uint16)
    l_te_arr = np.array([len(s) for s in te_seqs], dtype=np.float64)[:, None]
    l_dev_arr = np.array([len(s) for s in dev_seqs], dtype=np.float64)[None, :]
    max_dev_id = (1.0 - d_mat.astype(np.float64) / np.maximum(l_te_arr, l_dev_arr)).max(axis=1)
    mask_hom40 = max_dev_id < 0.40

    ALL_TRACKS = list(manifest["calibrators"].keys())
    p_base_plm = preds["te_prob_M5a_L33"]
    p_base_bio = preds["te_prob_M1_CatBoost"]

    track_results = {}
    raw_p_vs_plm = {}
    raw_p_vs_bio = {}
    PRIMARY_FAM_9 = manifest["holm_bonferroni_primary_family"]

    for t in ALL_TRACKS:
        p_te = preds[f"te_prob_{t}"]
        p_seeds = preds[f"te_seed_probs_{t}"]  # [3, 130]
        z_oof = preds[f"oof_logit_mean_{t}"]
        z_te = preds[f"te_logit_mean_{t}"]
        cal_th = float(manifest["calibrators"][t]["threshold_f1"])

        # 3-seed test AUROC & F1 (Mean ± SD, ddof=1)
        seed_aucs = [float(roc_auc_score(y_te, p_seeds[s_i])) for s_i in range(p_seeds.shape[0])]
        seed_f1s = [float(f1_score(y_te, (p_seeds[s_i] >= cal_th).astype(int), zero_division=0)) for s_i in range(p_seeds.shape[0])]

        pred_cal = (p_te >= cal_th).astype(int)
        pred_050 = (p_te >= 0.50).astype(int)
        tn, fp, fn, tp = confusion_matrix(y_te, pred_cal).ravel()

        # Out-of-sample Train_CV-fit Ridge length predictability R^2 on Test_Holdout (LOW-5)
        ridge_len = Ridge(alpha=1.0).fit(z_oof.reshape(-1, 1), len_tr)
        r2_len_te = float(ridge_len.score(z_te.reshape(-1, 1), len_te))

        boot_plm = stratified_bootstrap_ci_and_paired(y_te, p_te, p_base_plm, cal_th, n_boot=2000, seed=42)
        boot_bio = stratified_bootstrap_ci_and_paired(y_te, p_te, p_base_bio, cal_th, n_boot=2000, seed=42)
        block_plm = cluster_block_bootstrap_paired(y_te, cid_te, p_te, p_base_plm, n_boot=2000, seed=123)
        conf_eval = evaluate_conformal_on_test(p_te, y_te, cid_te, manifest["val_cal_conformal_quantiles"][t])

        if t in PRIMARY_FAM_9:
            raw_p_vs_plm[t] = boot_plm["paired_p_raw"]
            raw_p_vs_bio[t] = boot_bio["paired_p_raw"]

        # Subgroup evaluations on Test_Holdout
        # 1) Ultra-strict <40% global ID slice
        auc_hom40 = float(roc_auc_score(y_te[mask_hom40], p_te[mask_hom40]))
        f1_hom40 = float(f1_score(y_te[mask_hom40], pred_cal[mask_hom40], zero_division=0))

        # 2) Neutral / slightly acidic BBB positives (Net_Charge_pH74 <= 1.0) vs all test negatives
        mask_neut_pos_or_neg = (y_te == 0) | (motifs_te["Net_Charge_pH74"].values <= 1.0)
        n_neut_pos = int(np.sum((y_te == 1) & (motifs_te["Net_Charge_pH74"].values <= 1.0)))
        auc_neut = float(roc_auc_score(y_te[mask_neut_pos_or_neg], p_te[mask_neut_pos_or_neg])) if n_neut_pos > 0 else None
        rec_neut = float(np.mean(pred_cal[(y_te == 1) & (motifs_te["Net_Charge_pH74"].values <= 1.0)])) if n_neut_pos > 0 else None

        # 3) Cys >= 2 positives & negatives
        mask_cys2 = motifs_te["Cys_ge2_Flag"].values >= 0.5
        auc_cys2 = float(roc_auc_score(y_te[mask_cys2], p_te[mask_cys2])) if len(np.unique(y_te[mask_cys2])) == 2 else None

        # 4) Hard cationic (Net_Charge >= +3.0) or Cys>=2 negative specificity (1 - FPR)
        mask_hard_neg = (y_te == 0) & ((motifs_te["Net_Charge_pH74"].values >= 3.0) | (motifs_te["Cys_ge2_Flag"].values >= 0.5))
        spec_hard_neg = float(np.mean(pred_cal[mask_hard_neg] == 0)) if np.any(mask_hard_neg) else None

        track_results[t] = {
            "n_test": int(len(y_te)),
            "n_pos": int(np.sum(y_te == 1)),
            "n_neg": int(np.sum(y_te == 0)),
            "auroc": round(float(roc_auc_score(y_te, p_te)), 4),
            "auroc_ci95_strat": boot_plm["auc_ci95_strat"],
            "auroc_ci95_cluster_block": block_plm["auc_ci95_cluster_block"],
            "auroc_3seed_mean": round(float(np.mean(seed_aucs)), 4),
            "auroc_3seed_sd": round(float(np.std(seed_aucs, ddof=1)), 4),
            "auprc": round(float(average_precision_score(y_te, p_te)), 4),
            "f1_cal_th": round(float(f1_score(y_te, pred_cal, zero_division=0)), 4),
            "f1_ci95_strat": boot_plm["f1_ci95_strat"],
            "f1_3seed_mean": round(float(np.mean(seed_f1s)), 4),
            "f1_3seed_sd": round(float(np.std(seed_f1s, ddof=1)), 4),
            "f1_th_050": round(float(f1_score(y_te, pred_050, zero_division=0)), 4),
            "mcc_cal_th": round(float(matthews_corrcoef(y_te, pred_cal)), 4),
            "mcc_th_050": round(float(matthews_corrcoef(y_te, pred_050)), 4),
            "accuracy_cal_th": round(float(accuracy_score(y_te, pred_cal)), 4),
            "brier": round(float(brier_score_loss(y_te, p_te)), 4),
            "ece": round(compute_ece(y_te, p_te), 4),
            "tn_fp_fn_tp_cal_th": [int(tn), int(fp), int(fn), int(tp)],
            "cal_threshold_from_train_cv": cal_th,
            "vs_M5a_L33_delta_auroc": boot_plm["delta_auc"],
            "vs_M5a_L33_delta_ci95_strat": boot_plm["delta_auc_ci95_strat"],
            "vs_M5a_L33_delta_ci95_cluster": block_plm["delta_auc_ci95_cluster_block"],
            "vs_M5a_L33_paired_p_raw": boot_plm["paired_p_raw"],
            "vs_M5a_L33_paired_p_cluster": block_plm["paired_p_cluster_block"],
            "vs_M1_CatBoost_delta_auroc": boot_bio["delta_auc"],
            "vs_M1_CatBoost_delta_ci95_strat": boot_bio["delta_auc_ci95_strat"],
            "vs_M1_CatBoost_paired_p_raw": boot_bio["paired_p_raw"],
            "out_of_sample_logit_length_r2": round(max(0.0, r2_len_te), 4),
            "split_conformal_test": conf_eval,
            "subgroups": {
                "ultra_strict_hom_lt40_n": int(np.sum(mask_hom40)),
                "ultra_strict_hom_lt40_pos": int(np.sum(y_te[mask_hom40] == 1)),
                "ultra_strict_hom_lt40_auroc": round(auc_hom40, 4),
                "ultra_strict_hom_lt40_f1": round(f1_hom40, 4),
                "neutral_acidic_pos_n": n_neut_pos,
                "neutral_acidic_auroc": round(auc_neut, 4) if auc_neut is not None else None,
                "neutral_acidic_recall": round(rec_neut, 4) if rec_neut is not None else None,
                "cys_ge2_n": int(np.sum(mask_cys2)),
                "cys_ge2_auroc": round(auc_cys2, 4) if auc_cys2 is not None else None,
                "hard_cationic_cys_neg_n": int(np.sum(mask_hard_neg)),
                "hard_cationic_cys_neg_specificity": round(spec_hard_neg, 4) if spec_hard_neg is not None else None,
            },
        }

    # Apply Holm-Bonferroni (m = 9) step-down adjustment
    holm_plm = holm_bonferroni_adjust(raw_p_vs_plm)
    holm_bio = holm_bonferroni_adjust(raw_p_vs_bio)
    for t in ALL_TRACKS:
        track_results[t]["vs_M5a_L33_paired_p_holm9"] = holm_plm.get(t, None)
        track_results[t]["vs_M1_CatBoost_paired_p_holm9"] = holm_bio.get(t, None)

    final_payload = {
        "protocol_version": "2.2-ZERO_LEAKAGE_CERTIFIED",
        "gateC_verdict": "GATE_C_SINGLE_SHOT_LOCKED_EVALUATION_PASS",
        "pre_unlock_manifest_sha256": sha256_file(manifest_path),
        "test_holdout_summary": {
            "n_total": int(len(y_te)),
            "n_pos": int(np.sum(y_te == 1)),
            "n_neg": int(np.sum(y_te == 0)),
            "n_clusters": int(len(np.unique(cid_te))),
            "ultra_strict_hom_lt40_n": int(np.sum(mask_hom40)),
            "ultra_strict_hom_lt40_pos": int(np.sum(y_te[mask_hom40] == 1)),
        },
        "models": track_results,
    }
    payload_bytes = json.dumps(final_payload, indent=2).encode("utf-8")

    if verify_mode and out_json_path.exists():
        old_sha = sha256_file(out_json_path)
        new_sha = hashlib.sha256(payload_bytes).hexdigest()
        assert old_sha == new_sha, f"Reproducibility mismatch: {old_sha} != {new_sha}"
        print(f"  [PASS Gate C Reproducibility] Bit-identical output verified (sha256={new_sha[:16]})")
    else:
        out_json_path.write_bytes(payload_bytes)
        res_sha = sha256_file(out_json_path)
        audit_line = (
            f"{time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())} | GATE_C_SINGLE_SHOT_UNLOCK "
            f"| manifest_sha256={sha256_file(manifest_path)} | results_sha256={res_sha}\n"
        )
        with open(RES_DIR / "test_unlock_audit.log", "a", encoding="utf-8") as af:
            af.write(audit_line)

    print("\n=== GATE C SINGLE-SHOT TEST_HOLDOUT (n = 130; 52 Pos / 78 Neg; 97 Clusters) HEADLINE RESULTS ===")
    for t in ALL_TRACKS:
        r = track_results[t]
        sc = r["split_conformal_test"]
        sg = r["subgroups"]
        print(
            f"  {t:24s} | Test AUROC={r['auroc']:.4f} {r['auroc_ci95_strat']} (3-seed {r['auroc_3seed_mean']:.4f}±{r['auroc_3seed_sd']:.4f}) "
            f"| ΔvsL33={r['vs_M5a_L33_delta_auroc']:+.4f} (p={r['vs_M5a_L33_paired_p_raw']:.3f}, Holm={r['vs_M5a_L33_paired_p_holm9']}) "
            f"| F1(cal)={r['f1_cal_th']:.4f} | MCC={r['mcc_cal_th']:.4f} | Brier={r['brier']:.4f} | ECE={r['ece']:.4f} "
            f"| Conf90={sc['marginal_coverage']*100:.1f}% | Hom<40%={sg['ultra_strict_hom_lt40_auroc']:.4f}"
        )


if __name__ == "__main__":
    main()
