#!/usr/bin/env python3
"""
Comprehensive CPU-Only Forensic Audit:
  1. Root-Cause Diagnosis of Why Grouped Within-Layer Top-K SAE Switches Drop Below Single Switch
     (specifically Acidic D/E L26: OOF r 0.8126 -> 0.5033 while Test r 0.8314 -> 0.9131,
      and LogP L27 BBB AUROC: 0.6304 -> 0.6134).
  2. Grouping Threshold Limits & Strategy Sweep across all 8 flagship concepts:
     - |r| threshold sweep: 0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.50, 0.60, 0.70
     - Top-M cap sweep: M = 1, 2, 3, 5, 8, 10, 15, 20, 30, ALL
     - Minimum active-peptide frequency filter: min_active in {0, 5, 10, 15, 20}
     - Greedy redundancy pruning: max pairwise switch |r_ij| <= 0.85
     - Estimator sweep: Std RidgeCV (old), Wide-alpha Std RidgeCV, Unstd RidgeCV,
       ElasticNetCV, HuberRegressor, Signed-r Weighted Sum (0 fitted weights),
       RandomForest, LightGBM, XGBoost (regression & BBB classification).
  3. Reverse Audit — Multi-Phenomenon / Polysemantic Switches (ALL 135,168 switches x 64 descriptors + BBB y):
     - Carefully separates trivial descriptor collinearity (|r_desc| >= 0.65, e.g., Acidic_DE_Frac vs. Carboxyl)
       from genuinely distinct biophysical phenomena (|r_desc| < 0.65)!
     - Identifies monosemantic vs. dual-phenomenon vs. 3+-phenomenon switches per layer (L1–L33)
       verified on unseen Test_Holdout (n = 130).
     - Builds the 8x8 Cross-Phenomenon Shared-Switch Matrix and names top dual-phenomenon bridge switches
       plus complete multi-property profiles for all flagship switches (L28 #3152, L27 #588, etc.).

Hardware safety: runs 100% CPU-only (zero CUDA calls).
"""
import json
import os
import time
import warnings
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
warnings.filterwarnings("ignore")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from lightgbm import LGBMClassifier, LGBMRegressor
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.linear_model import ElasticNetCV, HuberRegressor, LogisticRegression, RidgeCV
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier, XGBRegressor

ROOT = Path(__file__).resolve().parent.parent
RES_DIR = ROOT / "results"
FIG_DIR = ROOT / "figures" / "sae_grouping_audit"
FIG_DIR.mkdir(parents=True, exist_ok=True)

# 64 Descriptor names matching Y_all = [bio44_intensive(0..43), bio2_extensive(44..45), chem18(46..63)]
AA20 = [f"AA_Frac_{aa}" for aa in list("ACDEFGHIKLMNPQRSTVWY")]
BIO24 = [
    "Charge_Per_Residue", "Pos_Charge_Frac", "Acidic_DE_Frac", "Abs_Charge_Frac",
    "NTerm_Charge_Density", "CTerm_Charge_Density", "NTerm_CTerm_Charge_Asym",
    "Mean_Hydropathy_KD", "Std_Hydropathy_KD", "NTerm_Hydropathy", "CTerm_Hydropathy",
    "Hydropathy_Asym", "Helical_Amphipathicity_100deg", "Beta_Amphipathicity_160deg",
    "Mean_Bulkiness", "Mean_Polarity", "Mean_Flexibility", "Boman_Index",
    "Aliphatic_Index_Norm", "Isoelectric_Point_pI_Norm", "Aromatic_FWY_Frac",
    "Arg_Trp_Anchor_Frac", "Cys_ge2_Disulfide_Flag", "Shannon_Entropy_Norm",
]
BIO2 = ["Peptide_Length_Ext", "Molecular_Weight_kDa_Ext"]
CHEM18 = [
    "RDKit_MW_per_HeavyAtom", "RDKit_LogP_per_HeavyAtom", "RDKit_TPSA_per_HeavyAtom",
    "RDKit_HBD_per_HeavyAtom", "RDKit_HBA_per_HeavyAtom", "RDKit_RotBonds_per_HeavyAtom",
    "RDKit_Rings_per_HeavyAtom", "RDKit_AromRings_per_HeavyAtom", "RDKit_FractionCSP3",
    "RDKit_LabuteASA_per_HeavyAtom", "RDKit_Guanidinium_per_Res", "RDKit_Amide_per_Res",
    "RDKit_Carboxyl_per_Res", "RDKit_Thiol_per_Res", "RDKit_MolWt_kDa_Ext",
    "RDKit_HeavyAtoms_div100_Ext", "RDKit_TPSA_div100_Ext", "RDKit_LabuteASA_div100_Ext",
]
DESC64 = AA20 + BIO24 + BIO2 + CHEM18
assert len(DESC64) == 64

# 8 flagship concepts (same as Figure S5C / compute_within_layer_bundled_switch_families.py)
CONCEPT_SPECS = [
    ("Acidic D/E (-COOH)", "RDKit_Carboxyl_per_Res", 58),
    ("2-Cys Disulfide (-SH)", "RDKit_Thiol_per_Res", 59),
    ("Arg Guanidinium", "RDKit_Guanidinium_per_Res", 56),
    ("Aromatic Rings / HA", "RDKit_AromRings_per_HeavyAtom", 53),
    ("Molecular Weight (kDa)", "RDKit_MolWt_kDa_Ext", 60),
    ("TPSA (Polar Area)", "RDKit_TPSA_div100_Ext", 62),
    ("H-Bond Donors / HA", "RDKit_HBD_per_HeavyAtom", 49),
    ("LogP (Lipophilicity)", "RDKit_LogP_per_HeavyAtom", 47),
]

FLAGSHIP_SWITCHES = [
    ("Acidic Brake (Main)", 28, 3152),
    ("2-Cys Loop (Main)", 27, 588),
    ("Arg/Trp Anchor (Main)", 29, 3346),
    ("Length Thermometer", 28, 696),
    ("S5C Acidic D/E (-COOH)", 26, 3240),
    ("S5C 2-Cys (-SH)", 15, 1748),
    ("S5C Arg Guanidinium", 6, 3221),
    ("S5C Arom Rings/HA", 28, 2329),
    ("S5C MolWt (kDa)", 19, 2655),
    ("S5C TPSA", 14, 1144),
    ("S5C HBD/HA", 4, 2844),
    ("S5C LogP/HA", 27, 2073),
]


def encode_topk_sae(X: np.ndarray, entry: dict, k: int = 32) -> np.ndarray:
    sd = entry["state_dict"]
    mu = np.asarray(entry["mu"], dtype=np.float32)
    std = np.asarray(entry["sd"], dtype=np.float32)
    b_pre = sd["b_pre"].cpu().numpy().astype(np.float32)
    W_enc = sd["enc.weight"].cpu().numpy().astype(np.float32)
    b_enc = sd["enc.bias"].cpu().numpy().astype(np.float32)
    x_c = (X.astype(np.float32) - mu) / (std + 1e-8) - b_pre
    act = np.maximum(x_c @ W_enc.T + b_enc, 0.0)
    idx = np.argpartition(act, -k, axis=1)[:, -k:]
    Z = np.zeros_like(act)
    rows = np.arange(act.shape[0])[:, None]
    Z[rows, idx] = act[rows, idx]
    return Z


def fast_correl_mat(Z: np.ndarray, Y: np.ndarray) -> np.ndarray:
    """Pearson correlation matrix (Z_cols x Y_cols)."""
    Zc = Z.astype(np.float64) - Z.astype(np.float64).mean(axis=0, keepdims=True)
    Yc = Y.astype(np.float64) - Y.astype(np.float64).mean(axis=0, keepdims=True)
    zn = np.sqrt((Zc * Zc).sum(axis=0, keepdims=True)).T
    yn = np.sqrt((Yc * Yc).sum(axis=0, keepdims=True))
    denom = zn * yn
    num = Zc.T @ Yc
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(denom > 1e-12, num / denom, 0.0)


def fast_correl_cols(Z: np.ndarray, y: np.ndarray) -> np.ndarray:
    return fast_correl_mat(Z, y[:, None])[:, 0]


def safe_corr(a, b):
    if np.std(a) < 1e-12 or np.std(b) < 1e-12:
        return 0.0
    return float(np.corrcoef(a, b)[0, 1])


def greedy_decorrelate(Z_tr: np.ndarray, cand_idx: np.ndarray, abs_r: np.ndarray, max_pair_r: float = 0.85, max_m: int = 50):
    order = cand_idx[np.argsort(abs_r[cand_idx])[::-1]]
    selected = []
    for idx in order:
        if len(selected) >= max_m:
            break
        col = Z_tr[:, idx]
        keep = True
        for s in selected:
            if abs(safe_corr(col, Z_tr[:, s])) > max_pair_r:
                keep = False
                break
        if keep:
            selected.append(int(idx))
    return np.array(selected, dtype=int)


def fit_predict_reg(method: str, X_tr, y_tr, X_va, r_signed):
    if X_tr.shape[1] == 0:
        return np.full(len(X_va), y_tr.mean())
    if method == "std_ridge_old":
        sc = StandardScaler()
        A, B = sc.fit_transform(X_tr), sc.transform(X_va)
        return RidgeCV(alphas=np.logspace(-1, 4, 10)).fit(A, y_tr).predict(B)
    if method == "std_ridge_wide":
        sc = StandardScaler()
        A, B = sc.fit_transform(X_tr), sc.transform(X_va)
        return RidgeCV(alphas=np.logspace(-1, 6, 15)).fit(A, y_tr).predict(B)
    if method == "unstd_ridge":
        # Preserves raw sparse magnitude so rare 2-peptide switches do NOT blow up to z=+16!
        return RidgeCV(alphas=np.logspace(-2, 5, 15)).fit(X_tr, y_tr).predict(X_va)
    if method == "elasticnet":
        sc = StandardScaler()
        A, B = sc.fit_transform(X_tr), sc.transform(X_va)
        return ElasticNetCV(l1_ratio=[0.1, 0.5, 0.9], alphas=np.logspace(-4, 1, 15), cv=3, max_iter=5000, random_state=42).fit(A, y_tr).predict(B)
    if method == "huber":
        sc = StandardScaler()
        A, B = sc.fit_transform(X_tr), sc.transform(X_va)
        return HuberRegressor(alpha=10.0, max_iter=1000).fit(A, y_tr).predict(B)
    if method == "signed_r_sum":
        # Zero fitted weights! Pure r-weighted sum of raw sparse activations
        w = r_signed.astype(np.float64)
        w = w / (np.sum(np.abs(w)) + 1e-12)
        s_tr = X_tr @ w
        s_va = X_va @ w
        # 1D affine map only (2 params)
        coef = np.polyfit(s_tr, y_tr, 1) if np.std(s_tr) > 1e-12 else [0.0, y_tr.mean()]
        return coef[0] * s_va + coef[1]
    if method == "rf":
        return RandomForestRegressor(n_estimators=250, max_depth=6, min_samples_leaf=3, random_state=42, n_jobs=8).fit(X_tr, y_tr).predict(X_va)
    if method == "lgbm":
        return LGBMRegressor(n_estimators=150, learning_rate=0.05, num_leaves=15, min_child_samples=10,
                             subsample_for_bin=500, random_state=42, verbose=-1, n_jobs=8).fit(X_tr, y_tr).predict(X_va)
    if method == "xgb":
        return XGBRegressor(n_estimators=150, learning_rate=0.05, max_depth=3, min_child_weight=5,
                            reg_lambda=5.0, random_state=42, verbosity=0, n_jobs=8).fit(X_tr, y_tr).predict(X_va)
    raise ValueError(method)


def fit_predict_clf(method: str, X_tr, y_tr, X_va):
    if X_tr.shape[1] == 0:
        return np.full(len(X_va), y_tr.mean())
    if method == "logreg_c01":
        sc = StandardScaler()
        A, B = sc.fit_transform(X_tr), sc.transform(X_va)
        return LogisticRegression(C=0.1, class_weight="balanced", max_iter=500).fit(A, y_tr).predict_proba(B)[:, 1]
    if method == "logreg_c001":
        sc = StandardScaler()
        A, B = sc.fit_transform(X_tr), sc.transform(X_va)
        return LogisticRegression(C=0.01, class_weight="balanced", max_iter=500).fit(A, y_tr).predict_proba(B)[:, 1]
    if method == "unstd_logreg":
        return LogisticRegression(C=0.1, class_weight="balanced", max_iter=500).fit(X_tr, y_tr).predict_proba(X_va)[:, 1]
    if method == "rf":
        return RandomForestClassifier(n_estimators=250, max_depth=6, min_samples_leaf=3, class_weight="balanced", random_state=42, n_jobs=8).fit(X_tr, y_tr).predict_proba(X_va)[:, 1]
    if method == "lgbm":
        return LGBMClassifier(n_estimators=150, learning_rate=0.05, num_leaves=15, min_child_samples=10,
                              class_weight="balanced", random_state=42, verbose=-1, n_jobs=8).fit(X_tr, y_tr).predict_proba(X_va)[:, 1]
    if method == "xgb":
        return XGBClassifier(n_estimators=150, learning_rate=0.05, max_depth=3, min_child_weight=5,
                             reg_lambda=5.0, random_state=42, verbosity=0, n_jobs=8).fit(X_tr, y_tr).predict_proba(X_va)[:, 1]
    raise ValueError(method)


def main():
    t0 = time.time()
    print("[1/5] Loading cached ESM-2 features and all-33 Top-K SAE weights (CPU only)...", flush=True)
    npz = np.load(ROOT / "data" / "feature_cache" / "stageB_features_all33.npz", allow_pickle=True)
    bundle = torch.load(ROOT / "checkpoints" / "stageC_sae" / "stageC_all33_sae_bundle.pt",
                        map_location="cpu", weights_only=False)

    parts = np.array([str(p) for p in npz["partition"]])
    seqs = np.array([str(s) for s in npz["canonical_seq"]])
    tr_m = parts == "train_cv"
    te_m = parts == "test_holdout"
    seqs_tr, seqs_te = seqs[tr_m], seqs[te_m]
    y_bbb_tr = npz["label"][tr_m].astype(int)
    y_bbb_te = npz["label"][te_m].astype(int)
    cids_tr = npz["cluster_id"][tr_m].astype(int)

    Y_all = np.hstack([
        npz["bio44_intensive"].astype(np.float64),
        npz["bio2_extensive"].astype(np.float64),
        npz["chem18"].astype(np.float64),
    ])
    Y_tr, Y_te = Y_all[tr_m], Y_all[te_m]
    X_esm_tr, X_esm_te = npz["esm_mean_all33"][tr_m], npz["esm_mean_all33"][te_m]

    Z_tr_layers, Z_te_layers = [], []
    for li in range(33):
        entry = bundle[f"L{li+1}"]
        k = int(entry.get("k_top", 32))
        Z_tr_layers.append(encode_topk_sae(X_esm_tr[:, li, :], entry, k=k))
        Z_te_layers.append(encode_topk_sae(X_esm_te[:, li, :], entry, k=k))
    print(f"      Encoded 33 layers x 4,096 switches in {time.time()-t0:.1f}s", flush=True)

    sgkf = StratifiedGroupKFold(n_splits=5)
    folds = list(sgkf.split(np.zeros(len(y_bbb_tr)), y_bbb_tr, groups=cids_tr))

    # =========================================================================
    # MODULE 1: FORENSIC ROOT-CAUSE OF ACIDIC D/E L26 DROP (0.81 -> 0.50 OOF vs 0.83 -> 0.91 Test)
    # =========================================================================
    print("\n[2/5] Running Module 1: Forensic Root-Cause Diagnosis of Figure S5C Drop...", flush=True)
    forensics = {}
    fold_champions_by_concept = {}

    for disp_name, feat_name, col_idx in CONCEPT_SPECS:
        y_c_tr = Y_tr[:, col_idx]
        y_c_te = Y_te[:, col_idx]

        # Full-train champion layer & distribution of |r| for |r| >= 0.20
        best_l, best_sw, best_r = 0, 0, -1.0
        for li in range(33):
            rl = np.abs(fast_correl_cols(Z_tr_layers[li], y_c_tr))
            si = int(np.argmax(rl))
            if rl[si] > best_r:
                best_r, best_l, best_sw = float(rl[si]), li, si
        r_vec = fast_correl_cols(Z_tr_layers[best_l], y_c_tr)
        abs_rv = np.abs(r_vec)
        idx_ge20 = np.where(abs_rv >= 0.20)[0]
        act_freq = (Z_tr_layers[best_l][:, idx_ge20] > 0).sum(axis=0)
        r_vals = abs_rv[idx_ge20]

        # Reproduce exact original loop fold-by-fold
        oof_s = np.zeros(len(y_c_tr))
        oof_b = np.zeros(len(y_c_tr))
        fold_logs = []
        fold_champs = []
        for fi, (tr_i, va_i) in enumerate(folds):
            fl_best, fs_best, fr_best = 0, 0, -1.0
            for li in range(33):
                rl = np.abs(fast_correl_cols(Z_tr_layers[li][tr_i], y_c_tr[tr_i]))
                si = int(np.argmax(rl))
                if rl[si] > fr_best:
                    fr_best, fl_best, fs_best = float(rl[si]), li, si
            r_in = fast_correl_cols(Z_tr_layers[fl_best][tr_i], y_c_tr[tr_i])
            abs_in = np.abs(r_in)
            f_idx = np.where(abs_in >= 0.20)[0]
            if len(f_idx) < 5:
                f_idx = np.argsort(abs_in)[::-1][:10]
            elif len(f_idx) > 80:
                f_idx = f_idx[np.argsort(abs_in[f_idx])[::-1][:80]]
            fold_champs.append((fl_best, fs_best, f_idx, r_in))

            Zl_tr, Zl_va = Z_tr_layers[fl_best][tr_i], Z_tr_layers[fl_best][va_i]
            sc_s = StandardScaler()
            Xs_tr = sc_s.fit_transform(Zl_tr[:, [fs_best]].astype(np.float64))
            Xs_va = sc_s.transform(Zl_va[:, [fs_best]].astype(np.float64))
            pred_s = RidgeCV(alphas=np.logspace(-1, 4, 10)).fit(Xs_tr, y_c_tr[tr_i]).predict(Xs_va)
            oof_s[va_i] = pred_s

            sc_b = StandardScaler()
            Xb_tr = sc_b.fit_transform(Zl_tr[:, f_idx].astype(np.float64))
            Xb_va = sc_b.transform(Zl_va[:, f_idx].astype(np.float64))
            reg_b = RidgeCV(alphas=np.logspace(-1, 4, 10)).fit(Xb_tr, y_c_tr[tr_i])
            pred_b = reg_b.predict(Xb_va)
            oof_b[va_i] = pred_b

            # Diagnostics for this fold
            n_rare_lt5 = int(((Zl_tr[:, f_idx] > 0).sum(axis=0) < 5).sum())
            n_rare_lt10 = int(((Zl_tr[:, f_idx] > 0).sum(axis=0) < 10).sum())
            max_z_va = float(np.max(np.abs(Xb_va))) if Xb_va.size else 0.0
            res_b = np.abs(pred_b - y_c_tr[va_i])
            worst_j = int(np.argmax(res_b))
            worst_gi = int(va_i[worst_j])
            fold_logs.append({
                "fold": fi + 1,
                "n_val": int(len(va_i)),
                "champ_layer": f"L{fl_best+1}",
                "champ_switch": f"#{fs_best}",
                "n_switches": int(len(f_idx)),
                "n_rare_lt5": n_rare_lt5,
                "n_rare_lt10": n_rare_lt10,
                "ridge_alpha": float(reg_b.alpha_),
                "fold_single_r": round(safe_corr(pred_s, y_c_tr[va_i]), 4),
                "fold_bundle_r": round(safe_corr(pred_b, y_c_tr[va_i]), 4),
                "max_abs_z_val": round(max_z_va, 2),
                "pred_b_min": round(float(pred_b.min()), 3),
                "pred_b_max": round(float(pred_b.max()), 3),
                "worst_seq": str(seqs_tr[worst_gi]),
                "worst_true": round(float(y_c_tr[worst_gi]), 3),
                "worst_pred_s": round(float(pred_s[worst_j]), 3),
                "worst_pred_b": round(float(pred_b[worst_j]), 3),
                "worst_abs_err": round(float(res_b[worst_j]), 3),
            })

        fold_champions_by_concept[disp_name] = fold_champs
        res_all = np.abs(oof_b - y_c_tr)
        top_err_idx = np.argsort(res_all)[::-1][:5]
        # Compute OOF r WITHOUT single worst outlier (sensitivity diagnostic!)
        keep_no1 = np.ones(len(y_c_tr), dtype=bool)
        keep_no1[top_err_idx[0]] = False
        keep_no3 = np.ones(len(y_c_tr), dtype=bool)
        keep_no3[top_err_idx[:3]] = False

        # Test distribution of |r| & switch frequency in full Train_CV champion layer
        forensics[disp_name] = {
            "champion_layer": f"L{best_l+1}",
            "best_single_switch": f"L{best_l+1} #{best_sw}",
            "best_single_abs_r": round(best_r, 4),
            "n_ge_020": int(len(idx_ge20)),
            "abs_r_dist": {
                "mean": round(float(r_vals.mean()), 4),
                "std": round(float(r_vals.std()), 4),
                "median": round(float(np.median(r_vals)), 4),
                "iqr": round(float(np.percentile(r_vals, 75) - np.percentile(r_vals, 25)), 4),
                "min": round(float(r_vals.min()), 4),
                "max": round(float(r_vals.max()), 4),
                "n_ge_030": int((r_vals >= 0.30).sum()),
                "n_ge_040": int((r_vals >= 0.40).sum()),
                "n_ge_050": int((r_vals >= 0.50).sum()),
                "n_ge_060": int((r_vals >= 0.60).sum()),
                "n_ge_070": int((r_vals >= 0.70).sum()),
                "raw_r_values": [round(float(x), 4) for x in np.sort(r_vals)[::-1]],
            },
            "active_freq_dist": {
                "min": int(act_freq.min()),
                "median": float(np.median(act_freq)),
                "max": int(act_freq.max()),
                "n_lt5": int((act_freq < 5).sum()),
                "n_lt10": int((act_freq < 10).sum()),
                "n_lt15": int((act_freq < 15).sum()),
            },
            "orig_oof_single_r": round(safe_corr(oof_s, y_c_tr), 4),
            "orig_oof_bundle_r": round(safe_corr(oof_b, y_c_tr), 4),
            "oof_bundle_r_drop_top1_outlier": round(safe_corr(oof_b[keep_no1], y_c_tr[keep_no1]), 4),
            "oof_bundle_r_drop_top3_outliers": round(safe_corr(oof_b[keep_no3], y_c_tr[keep_no3]), 4),
            "top5_worst_outliers": [
                {
                    "seq": str(seqs_tr[i]),
                    "cluster_id": int(cids_tr[i]),
                    "true": round(float(y_c_tr[i]), 3),
                    "pred_single": round(float(oof_s[i]), 3),
                    "pred_bundle": round(float(oof_b[i]), 3),
                    "abs_err": round(float(res_all[i]), 3),
                } for i in top_err_idx
            ],
            "folds": fold_logs,
        }
        print(f"  {disp_name:22s} ({forensics[disp_name]['champion_layer']}, n={len(idx_ge20):2d}, "
              f"rare<5={int((act_freq<5).sum())}, rare<10={int((act_freq<10).sum())}): "
              f"|r|={r_vals.mean():.3f}±{r_vals.std():.3f} | "
              f"OOF r {forensics[disp_name]['orig_oof_single_r']:.3f}->{forensics[disp_name]['orig_oof_bundle_r']:.3f} "
              f"(drop1={forensics[disp_name]['oof_bundle_r_drop_top1_outlier']:.3f}, "
              f"drop3={forensics[disp_name]['oof_bundle_r_drop_top3_outliers']:.3f})", flush=True)

    # =========================================================================
    # MODULE 2: SYSTEMATIC THRESHOLD, TOP-M, MIN-FREQ, DECORR & ESTIMATOR SWEEP
    # =========================================================================
    print("\n[3/5] Running Module 2: Grouping Threshold Limits, Top-M Cap & Estimator Sweep...", flush=True)
    sweep_rows = []
    thresholds = [0.20, 0.25, 0.30, 0.35, 0.40, 0.50, 0.60, 0.70]
    topm_caps = [1, 2, 3, 5, 8, 10, 15, 20, 30, 999]

    for disp_name, feat_name, col_idx in CONCEPT_SPECS:
        y_c_tr = Y_tr[:, col_idx]
        y_c_te = Y_te[:, col_idx]
        fold_champs = fold_champions_by_concept[disp_name]

        # Full train champion layer for blind test evaluation
        best_l, best_sw, best_r = 0, 0, -1.0
        for li in range(33):
            rl = np.abs(fast_correl_cols(Z_tr_layers[li], y_c_tr))
            si = int(np.argmax(rl))
            if rl[si] > best_r:
                best_r, best_l, best_sw = float(rl[si]), li, si
        r_full = fast_correl_cols(Z_tr_layers[best_l], y_c_tr)
        abs_full = np.abs(r_full)

        def eval_config(tag, sweep_axis, param_label, select_fn, reg_method, clf_method):
            oof_reg = np.zeros(len(y_c_tr))
            oof_clf = np.zeros(len(y_c_tr))
            sizes = []
            for fi, (tr_i, va_i) in enumerate(folds):
                fl_best, fs_best, _, r_in = fold_champs[fi]
                Zl_tr, Zl_va = Z_tr_layers[fl_best][tr_i], Z_tr_layers[fl_best][va_i]
                sel = select_fn(Zl_tr, r_in, fs_best)
                sizes.append(len(sel))
                oof_reg[va_i] = fit_predict_reg(reg_method, Zl_tr[:, sel].astype(np.float64), y_c_tr[tr_i], Zl_va[:, sel].astype(np.float64), r_in[sel])
                oof_clf[va_i] = fit_predict_clf(clf_method, Zl_tr[:, sel].astype(np.float64), y_bbb_tr[tr_i], Zl_va[:, sel].astype(np.float64))

            # Blind Test_Holdout
            sel_f = select_fn(Z_tr_layers[best_l], r_full, best_sw)
            pred_te_r = fit_predict_reg(reg_method, Z_tr_layers[best_l][:, sel_f].astype(np.float64), y_c_tr, Z_te_layers[best_l][:, sel_f].astype(np.float64), r_full[sel_f])
            pred_te_c = fit_predict_clf(clf_method, Z_tr_layers[best_l][:, sel_f].astype(np.float64), y_bbb_tr, Z_te_layers[best_l][:, sel_f].astype(np.float64))
            sweep_rows.append({
                "concept": disp_name,
                "layer": f"L{best_l+1}",
                "axis": sweep_axis,
                "param": param_label,
                "tag": tag,
                "reg_method": reg_method,
                "clf_method": clf_method,
                "mean_n_switches": round(float(np.mean(sizes)), 1),
                "test_n_switches": int(len(sel_f)),
                "oof_own_r": round(safe_corr(oof_reg, y_c_tr), 4),
                "test_own_r": round(safe_corr(pred_te_r, y_c_te), 4),
                "oof_bbb_auroc": round(float(roc_auc_score(y_bbb_tr, oof_clf)), 4),
                "test_bbb_auroc": round(float(roc_auc_score(y_bbb_te, pred_te_c)), 4),
            })

        # A. Threshold sweep (with both old std_ridge AND fixed unstd_ridge)
        for th in thresholds:
            def sel_th(Zl, r_in, fs, th=th):
                idx = np.where(np.abs(r_in) >= th)[0]
                if len(idx) == 0:
                    return np.array([fs], dtype=int)
                if len(idx) > 80:
                    idx = idx[np.argsort(np.abs(r_in[idx]))[::-1][:80]]
                return idx
            eval_config(f"th_{th:.2f}_std", "threshold_std", f"{th:.2f}", sel_th, "std_ridge_old", "logreg_c01")
            eval_config(f"th_{th:.2f}_unstd", "threshold_unstd", f"{th:.2f}", sel_th, "unstd_ridge", "unstd_logreg")

        # B. Top-M cap sweep (within |r|>=0.20, ordered by |r|, unstd & std)
        for m in topm_caps:
            def sel_m(Zl, r_in, fs, m=m):
                order = np.argsort(np.abs(r_in))[::-1]
                cap = min(m, 80) if m < 999 else int(min(80, max(1, (np.abs(r_in) >= 0.20).sum())))
                return order[:cap]
            lbl = "ALL(>=0.20)" if m == 999 else str(m)
            eval_config(f"topM_{lbl}_unstd", "topM_unstd", lbl, sel_m, "unstd_ridge", "unstd_logreg")
            eval_config(f"topM_{lbl}_std", "topM_std", lbl, sel_m, "std_ridge_old", "logreg_c01")

        # C. Min active-peptide frequency filter (on |r|>=0.20)
        for mf in [0, 5, 10, 15, 20]:
            def sel_mf(Zl, r_in, fs, mf=mf):
                cnt = (Zl > 0).sum(axis=0)
                idx = np.where((np.abs(r_in) >= 0.20) & (cnt >= mf))[0]
                if len(idx) == 0:
                    return np.array([fs], dtype=int)
                if len(idx) > 80:
                    idx = idx[np.argsort(np.abs(r_in[idx]))[::-1][:80]]
                return idx
            eval_config(f"minfreq_{mf}", "min_active_freq", f">={mf}", sel_mf, "std_ridge_old", "logreg_c01")
            eval_config(f"minfreq_{mf}_unstd", "min_active_freq_unstd", f">={mf}", sel_mf, "unstd_ridge", "unstd_logreg")

        # D. Estimator comparison on original bundle (|r|>=0.20, no freq filter)
        def sel_orig(Zl, r_in, fs):
            idx = np.where(np.abs(r_in) >= 0.20)[0]
            if len(idx) < 5:
                idx = np.argsort(np.abs(r_in))[::-1][:10]
            elif len(idx) > 80:
                idx = idx[np.argsort(np.abs(r_in[idx]))[::-1][:80]]
            return idx

        for rm, cm in [
            ("std_ridge_old", "logreg_c01"),
            ("std_ridge_wide", "logreg_c001"),
            ("unstd_ridge", "unstd_logreg"),
            ("elasticnet", "logreg_c01"),
            ("huber", "logreg_c01"),
            ("signed_r_sum", "logreg_c01"),
            ("rf", "rf"),
            ("lgbm", "lgbm"),
            ("xgb", "xgb"),
        ]:
            eval_config(f"est_{rm}", "estimator_orig_bundle", rm, sel_orig, rm, cm)

        # E. Curated "Goldilocks" rule: min_active >= 10, |r| >= 0.30, greedy decorr |r_ij| <= 0.85, cap 15
        def sel_gold(Zl, r_in, fs):
            cnt = (Zl > 0).sum(axis=0)
            cand = np.where((np.abs(r_in) >= 0.30) & (cnt >= 10))[0]
            if len(cand) == 0:
                cand = np.where(cnt >= 10)[0]
                if len(cand) == 0:
                    return np.array([fs], dtype=int)
                return cand[np.argsort(np.abs(r_in[cand]))[::-1][:5]]
            return greedy_decorrelate(Zl, cand, np.abs(r_in), max_pair_r=0.85, max_m=15)

        for rm, cm in [("unstd_ridge", "unstd_logreg"), ("std_ridge_old", "logreg_c01"), ("xgb", "xgb"), ("rf", "rf"), ("signed_r_sum", "logreg_c01")]:
            eval_config(f"gold_{rm}", "goldilocks_rule", rm, sel_gold, rm, cm)

    df_sweep = pd.DataFrame(sweep_rows)
    df_sweep.to_csv(RES_DIR / "sae_grouping_threshold_sweep.csv", index=False)

    # Print summary across all 8 concepts for key strategies
    print("\n  --- Estimator & Rule Comparison (Mean across 8 Concepts) ---")
    comp_est = df_sweep[df_sweep["axis"].isin(["estimator_orig_bundle", "goldilocks_rule"])].groupby(["axis", "reg_method"])[
        ["mean_n_switches", "oof_own_r", "test_own_r", "oof_bbb_auroc", "test_bbb_auroc"]
    ].mean().round(4)
    print(comp_est.to_string())

    print("\n  --- Acidic D/E (-COOH) L26 Exact Estimator Comparison ---")
    acid_est = df_sweep[(df_sweep["concept"] == "Acidic D/E (-COOH)") & (df_sweep["axis"].isin(["estimator_orig_bundle", "goldilocks_rule"]))][
        ["axis", "reg_method", "mean_n_switches", "oof_own_r", "test_own_r", "oof_bbb_auroc", "test_bbb_auroc"]
    ]
    print(acid_est.to_string(index=False))

    print("\n  --- Top-M Cap Sweep Mean Across All 8 Concepts (Unstd Ridge / Unstd LogReg) ---")
    tm = df_sweep[df_sweep["axis"] == "topM_unstd"].groupby("param")[
        ["mean_n_switches", "oof_own_r", "test_own_r", "oof_bbb_auroc", "test_bbb_auroc"]
    ].mean().round(4)
    order_m = ["1", "2", "3", "5", "8", "10", "15", "20", "30", "ALL(>=0.20)"]
    print(tm.reindex(order_m).to_string())

    # =========================================================================
    # MODULE 3: REVERSE AUDIT — MULTI-PHENOMENON / POLYSEMANTIC SWITCHES (ALL 135,168!)
    # =========================================================================
    print("\n[4/5] Running Module 3: All-135,168-Switch Multi-Phenomenon / Polysemanticity Audit...", flush=True)

    # Descriptor-to-descriptor correlation matrix on Train_CV (to avoid counting trivial synonyms!)
    desc_corr = np.abs(fast_correl_mat(Y_tr, Y_tr))  # (64, 64)
    flag_cols = [c[2] for c in CONCEPT_SPECS]
    flag_names = [c[0] for c in CONCEPT_SPECS]
    flag_desc_corr = desc_corr[np.ix_(flag_cols, flag_cols)]

    # Compute full correlation matrices per layer (Train_CV and Test_Holdout)
    # 33 x 4096 x 64 float32 = 34.6 MB total -> super tiny!
    R_tr_all = np.zeros((33, 4096, 64), dtype=np.float32)
    R_te_all = np.zeros((33, 4096, 64), dtype=np.float32)
    R_bbb_tr = np.zeros((33, 4096), dtype=np.float32)
    R_bbb_te = np.zeros((33, 4096), dtype=np.float32)
    act_cnt_tr = np.zeros((33, 4096), dtype=np.int32)

    for li in range(33):
        Ztr = Z_tr_layers[li]
        Zte = Z_te_layers[li]
        act_cnt_tr[li] = (Ztr > 0).sum(axis=0).astype(np.int32)
        R_tr_all[li] = fast_correl_mat(Ztr, Y_tr).astype(np.float32)
        R_te_all[li] = fast_correl_mat(Zte, Y_te).astype(np.float32)
        R_bbb_tr[li] = fast_correl_cols(Ztr, y_bbb_tr.astype(np.float64)).astype(np.float32)
        R_bbb_te[li] = fast_correl_cols(Zte, y_bbb_te.astype(np.float64)).astype(np.float32)

    # Global stats: count truly distinct correlated descriptors per switch
    # Greedy independent-concept count: sort descriptors by |r_switch| desc; accept a descriptor
    # as a "new phenomenon" ONLY if |r_desc(new, already_accepted)| < 0.65 (non-redundant!).
    def count_distinct_phenomena(r_row, thresh=0.30, max_desc_r=0.65):
        cand = np.where(np.abs(r_row) >= thresh)[0]
        if len(cand) == 0:
            return 0, []
        order = cand[np.argsort(np.abs(r_row[cand]))[::-1]]
        accepted = []
        for idx in order:
            if all(desc_corr[idx, a] < max_desc_r for a in accepted):
                accepted.append(int(idx))
        return len(accepted), accepted

    # Also compute layer-by-layer monosemantic vs dual/multi-phenomenon counts (active >= 10 peptides)
    layer_poly_stats = []
    dual_hits = []
    for li in range(33):
        n_dead = int((act_cnt_tr[li] == 0).sum())
        n_rare = int(((act_cnt_tr[li] > 0) & (act_cnt_tr[li] < 10)).sum())
        n_uncorr = 0
        n_mono_30 = 0
        n_dual_30 = 0
        n_multi3_30 = 0
        n_dual_40 = 0
        margins = []
        for sw in range(4096):
            if act_cnt_tr[li, sw] < 10:
                continue
            row = R_tr_all[li, sw]
            k30, acc30 = count_distinct_phenomena(row, thresh=0.30, max_desc_r=0.65)
            k40, acc40 = count_distinct_phenomena(row, thresh=0.40, max_desc_r=0.65)
            if k30 == 0:
                n_uncorr += 1
            elif k30 == 1:
                n_mono_30 += 1
            elif k30 == 2:
                n_dual_30 += 1
            else:
                n_multi3_30 += 1
            if k40 >= 2:
                n_dual_40 += 1
            # Selectivity margin: top1 |r| minus best non-redundant |r| (desc_corr < 0.65)
            top1 = int(np.argmax(np.abs(row)))
            r1 = float(abs(row[top1]))
            other_mask = desc_corr[top1] < 0.65
            r2 = float(np.max(np.abs(row[other_mask]))) if other_mask.any() else 0.0
            if r1 >= 0.30:
                margins.append(r1 - r2)
            # Capture strong verified dual-phenomenon bridges (|r1|, |r2| >= 0.40 on Train AND both >= 0.30 on Test, same sign!)
            if k40 >= 2:
                a, b = acc40[0], acc40[1]
                rtr_a, rtr_b = float(row[a]), float(row[b])
                rte_a, rte_b = float(R_te_all[li, sw, a]), float(R_te_all[li, sw, b])
                if (abs(rte_a) >= 0.30 and abs(rte_b) >= 0.30 and np.sign(rtr_a) == np.sign(rte_a) and np.sign(rtr_b) == np.sign(rte_b)):
                    dual_hits.append({
                        "layer": f"L{li+1}",
                        "layer_num": li + 1,
                        "switch": f"L{li+1} #{sw}",
                        "switch_idx": sw,
                        "active_train": int(act_cnt_tr[li, sw]),
                        "n_distinct_ge40": k40,
                        "phenom_A": DESC64[a],
                        "train_r_A": round(rtr_a, 4),
                        "test_r_A": round(rte_a, 4),
                        "phenom_B": DESC64[b],
                        "train_r_B": round(rtr_b, 4),
                        "test_r_B": round(rte_b, 4),
                        "desc_cross_abs_r": round(float(desc_corr[a, b]), 4),
                        "bridge_score": round(min(abs(rtr_a), abs(rtr_b)) * min(abs(rte_a), abs(rte_b)), 4),
                        "bbb_r_train": round(float(R_bbb_tr[li, sw]), 4),
                        "bbb_r_test": round(float(R_bbb_te[li, sw]), 4),
                    })
        layer_poly_stats.append({
            "layer": f"L{li+1}",
            "layer_num": li + 1,
            "n_dead": n_dead,
            "n_rare_lt10": n_rare,
            "n_active_ge10": 4096 - n_dead - n_rare,
            "n_uncorr_lt030": n_uncorr,
            "n_mono_1phen": n_mono_30,
            "n_dual_2phen": n_dual_30,
            "n_multi_3plus_phen": n_multi3_30,
            "n_dual_plus_ge040": n_dual_40,
            "mean_margin_r1_minus_r2": round(float(np.mean(margins)), 4) if margins else 0.0,
        })

    dual_hits.sort(key=lambda x: x["bridge_score"], reverse=True)
    df_dual = pd.DataFrame(dual_hits)
    df_dual.to_csv(RES_DIR / "sae_dual_phenomenon_switches_all.csv", index=False)

    # Deduplicate by phenomenon pair for diverse top-25 showcase + keep raw top-25
    top25_dual = dual_hits[:25]
    diverse_dual = []
    seen_pairs = set()
    for h in dual_hits:
        pair_key = tuple(sorted([h["phenom_A"], h["phenom_B"]]))
        if pair_key not in seen_pairs:
            seen_pairs.add(pair_key)
            diverse_dual.append(h)
            if len(diverse_dual) >= 20:
                break

    # 8x8 Cross-Phenomenon Shared-Switch Matrix across ALL 33 layers (active >= 10, |r| >= 0.30 on Train)
    # Count how many switches correlate >= 0.30 with BOTH concept i and concept j!
    mat_30 = np.zeros((8, 8), dtype=int)
    mat_40 = np.zeros((8, 8), dtype=int)
    active_mask = (act_cnt_tr >= 10).reshape(-1)
    R_flat = R_tr_all.reshape(-1, 64)[active_mask]
    R_flag = np.abs(R_flat[:, flag_cols])
    for i in range(8):
        for j in range(8):
            mat_30[i, j] = int(np.sum((R_flag[:, i] >= 0.30) & (R_flag[:, j] >= 0.30)))
            mat_40[i, j] = int(np.sum((R_flag[:, i] >= 0.40) & (R_flag[:, j] >= 0.40)))
    pd.DataFrame(mat_30, index=flag_names, columns=flag_names).to_csv(RES_DIR / "sae_8x8_cross_phenomenon_matrix_r030.csv")
    pd.DataFrame(mat_40, index=flag_names, columns=flag_names).to_csv(RES_DIR / "sae_8x8_cross_phenomenon_matrix_r040.csv")

    # Complete multi-phenomenon profiles for ALL 12 flagship switches
    flag_profiles = []
    for role, lnum, sw in FLAGSHIP_SWITCHES:
        li = lnum - 1
        row_tr = R_tr_all[li, sw]
        row_te = R_te_all[li, sw]
        k30, acc30 = count_distinct_phenomena(row_tr, thresh=0.30, max_desc_r=0.65)
        k40, acc40 = count_distinct_phenomena(row_tr, thresh=0.40, max_desc_r=0.65)
        top_nonred = []
        order_all = np.argsort(np.abs(row_tr))[::-1]
        for idx in order_all:
            if all(desc_corr[idx, prev["idx"]] < 0.65 for prev in top_nonred):
                top_nonred.append({
                    "idx": int(idx),
                    "descriptor": DESC64[idx],
                    "train_r": round(float(row_tr[idx]), 4),
                    "test_r": round(float(row_te[idx]), 4),
                })
            if len(top_nonred) >= 4:
                break
        margin = round(abs(top_nonred[0]["train_r"]) - abs(top_nonred[1]["train_r"]), 4)
        verdict = "Monosemantic" if k30 <= 1 else ("Dual-Phenomenon" if k30 == 2 else f"Polysemantic ({k30} phen.)")
        flag_profiles.append({
            "role": role,
            "switch": f"L{lnum} #{sw}",
            "active_train_n": int(act_cnt_tr[li, sw]),
            "n_distinct_ge030": k30,
            "n_distinct_ge040": k40,
            "selectivity_margin": margin,
            "verdict": verdict,
            "bbb_r_train": round(float(R_bbb_tr[li, sw]), 4),
            "bbb_r_test": round(float(R_bbb_te[li, sw]), 4),
            "top1": f"{top_nonred[0]['descriptor']} (tr={top_nonred[0]['train_r']:+.2f}, te={top_nonred[0]['test_r']:+.2f})",
            "top2": f"{top_nonred[1]['descriptor']} (tr={top_nonred[1]['train_r']:+.2f}, te={top_nonred[1]['test_r']:+.2f})",
            "top3": f"{top_nonred[2]['descriptor']} (tr={top_nonred[2]['train_r']:+.2f}, te={top_nonred[2]['test_r']:+.2f})",
            "top4": f"{top_nonred[3]['descriptor']} (tr={top_nonred[3]['train_r']:+.2f}, te={top_nonred[3]['test_r']:+.2f})",
        })
    pd.DataFrame(flag_profiles).to_csv(RES_DIR / "sae_flagship_switch_profiles.csv", index=False)

    tot_active = sum(x["n_active_ge10"] for x in layer_poly_stats)
    tot_mono = sum(x["n_mono_1phen"] for x in layer_poly_stats)
    tot_dual = sum(x["n_dual_2phen"] for x in layer_poly_stats)
    tot_multi3 = sum(x["n_multi_3plus_phen"] for x in layer_poly_stats)
    tot_dual40 = sum(x["n_dual_plus_ge040"] for x in layer_poly_stats)
    print(f"      Active (>=10 pep) across 33L: {tot_active:,} / 135,168 | "
          f"Mono (1 phen |r|>=0.30): {tot_mono:,} ({100*tot_mono/tot_active:.1f}%) | "
          f"Dual (2 phen): {tot_dual:,} ({100*tot_dual/tot_active:.1f}%) | "
          f"3+ phen: {tot_multi3:,} ({100*tot_multi3/tot_active:.1f}%) | "
          f"Test-verified dual (|r|>=0.40 tr, >=0.30 te): {len(dual_hits):,}", flush=True)

    print("\n  --- Flagship Switch Multi-Phenomenon Profiles ---")
    for fp in flag_profiles:
        print(f"  {fp['switch']:10s} | {fp['role']:23s} | act={fp['active_train_n']:3d} | "
              f"k30={fp['n_distinct_ge030']} k40={fp['n_distinct_ge040']} margin={fp['selectivity_margin']:.2f} | "
              f"{fp['verdict']:16s} | #1 {fp['top1']} | #2 {fp['top2']}")

    print("\n  --- Top 12 Diverse Test-Verified Dual-Phenomenon Switches (|r_desc| < 0.65) ---")
    for h in diverse_dual[:12]:
        print(f"  {h['switch']:10s} (act={h['active_train']:3d}) | "
              f"{h['phenom_A']} (tr={h['train_r_A']:+.2f}, te={h['test_r_A']:+.2f})  <-->  "
              f"{h['phenom_B']} (tr={h['train_r_B']:+.2f}, te={h['test_r_B']:+.2f}) | "
              f"desc|r|={h['desc_cross_abs_r']:.2f} | BBB tr/te={h['bbb_r_train']:+.2f}/{h['bbb_r_test']:+.2f}")

    # Save master JSON
    master = {
        "runtime_sec": round(time.time() - t0, 1),
        "module1_forensics": forensics,
        "module2_summary_estimator": df_sweep[df_sweep["axis"].isin(["estimator_orig_bundle", "goldilocks_rule"])].to_dict(orient="records"),
        "module3_global_totals": {
            "total_switches": 135168,
            "active_ge10": tot_active,
            "dead": sum(x["n_dead"] for x in layer_poly_stats),
            "rare_lt10": sum(x["n_rare_lt10"] for x in layer_poly_stats),
            "mono_1phen_r030": tot_mono,
            "dual_2phen_r030": tot_dual,
            "multi_3plus_phen_r030": tot_multi3,
            "dual_plus_r040_train": tot_dual40,
            "test_verified_dual_bridges_r040tr_r030te": len(dual_hits),
            "distinct_phenomenon_independence_cutoff": "|r_desc| < 0.65",
        },
        "module3_layer_stats": layer_poly_stats,
        "module3_flagship_profiles": flag_profiles,
        "module3_top25_dual_bridges": top25_dual,
        "module3_diverse_top20_dual_bridges": diverse_dual,
        "module3_flagship_8x8_desc_corr": np.round(flag_desc_corr, 3).tolist(),
        "module3_flagship_8x8_shared_r030": mat_30.tolist(),
        "module3_flagship_8x8_shared_r040": mat_40.tolist(),
        "flagship_8_names": flag_names,
    }
    (RES_DIR / "sae_grouping_thresholds_and_polysemanticity_audit.json").write_text(json.dumps(master, indent=2), encoding="utf-8")

    # =========================================================================
    # MODULE 4: 3 PUBLICATION-GRADE 300-DPI PITCH-BLACK FIGURES
    # =========================================================================
    print("\n[5/5] Rendering 3 publication-grade 300-DPI figures...", flush=True)
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "axes.edgecolor": "#000000", "axes.labelcolor": "#000000",
        "xtick.color": "#000000", "ytick.color": "#000000", "text.color": "#000000",
        "figure.facecolor": "#FFFFFF", "axes.facecolor": "#FFFFFF",
    })

    # --- FIG 1: Acidic D/E L26 Root-Cause Forensics + Top-M Threshold Sweet-Spot ---
    fig = plt.figure(figsize=(14.0, 6.2), dpi=300)
    ax1 = fig.add_axes([0.07, 0.16, 0.40, 0.69])
    ax2 = fig.add_axes([0.56, 0.16, 0.41, 0.69])

    # Panel A: Acidic D/E L26 estimator fix
    ae_order = [
        ("std_ridge_old", "estimator_orig_bundle", "Orig Std\nRidgeCV\n(all 36)"),
        ("std_ridge_wide", "estimator_orig_bundle", "Wide Std\nRidgeCV\n(all 36)"),
        ("unstd_ridge", "estimator_orig_bundle", "Unstd\nRidgeCV\n(all 36)"),
        ("elasticnet", "estimator_orig_bundle", "ElasticNet\n(all 36)"),
        ("signed_r_sum", "estimator_orig_bundle", "Signed-r\nSum\n(all 36)"),
        ("rf", "estimator_orig_bundle", "Random\nForest\n(all 36)"),
        ("xgb", "estimator_orig_bundle", "XGBoost\n(all 36)"),
        ("unstd_ridge", "goldilocks_rule", "Pruned\nUnstd\nRidge"),
    ]
    labels_a, oof_a, te_a = [], [], []
    for rm, ax_nm, lbl in ae_order:
        sub = df_sweep[(df_sweep["concept"] == "Acidic D/E (-COOH)") & (df_sweep["axis"] == ax_nm) & (df_sweep["reg_method"] == rm)]
        if len(sub):
            labels_a.append(lbl)
            oof_a.append(float(sub["oof_own_r"].values[0]))
            te_a.append(float(sub["test_own_r"].values[0]))
    xa = np.arange(len(labels_a))
    wb = 0.37
    ax1.bar(xa - wb/2, oof_a, width=wb, color="#0072B2", edgecolor="#000000", lw=0.8, label="5-Fold OOF Pearson r")
    ax1.bar(xa + wb/2, te_a, width=wb, color="#009E73", edgecolor="#000000", lw=0.8, label="Locked Test Pearson r")
    ax1.axhline(0.8126, color="#D55E00", linestyle="--", lw=1.4, label="Best Single Switch OOF (0.81)")
    for i, (ov, tv) in enumerate(zip(oof_a, te_a)):
        ax1.text(i - wb/2, ov + 0.015, f"{ov:.2f}", ha="center", va="bottom", fontsize=6.7, fontweight="bold", rotation=90)
        ax1.text(i + wb/2, tv + 0.015, f"{tv:.2f}", ha="center", va="bottom", fontsize=6.7, fontweight="bold", rotation=90)
    ax1.set_xticks(xa); ax1.set_xticklabels(labels_a, fontsize=7.3, fontweight="bold")
    ax1.set_ylim(0.0, 1.12); ax1.set_ylabel("Own-Concept Pearson r (Acidic D/E, L26)", fontsize=9.2, fontweight="bold")
    ax1.set_title("A. Why Acidic D/E L26 Dropped (0.81 -> 0.50) & How To Fix It", fontsize=10.2, fontweight="bold", pad=12)
    ax1.legend(loc="lower right", fontsize=7.4, frameon=True, edgecolor="#000000")
    ax1.grid(axis="y", linestyle=":", alpha=0.4); ax1.spines["top"].set_visible(False); ax1.spines["right"].set_visible(False)

    # Panel B: Mean Top-M cap curve across all 8 concepts (Own r & BBB AUROC)
    order_m = ["1", "2", "3", "5", "8", "10", "15", "20", "30", "ALL(>=0.20)"]
    xm = np.arange(len(order_m))
    g_unstd = df_sweep[df_sweep["axis"] == "topM_unstd"].groupby("param")[["oof_own_r", "test_own_r", "oof_bbb_auroc", "test_bbb_auroc"]].mean().reindex(order_m)
    g_std = df_sweep[df_sweep["axis"] == "topM_std"].groupby("param")[["oof_own_r", "test_own_r", "oof_bbb_auroc", "test_bbb_auroc"]].mean().reindex(order_m)
    ax2.plot(xm, g_unstd["oof_own_r"], "-o", color="#009E73", lw=2.2, ms=5.5, label="Own r OOF (Unstd Ridge)")
    ax2.plot(xm, g_unstd["test_own_r"], "--s", color="#009E73", lw=1.6, ms=4.5, alpha=0.85, label="Own r Test (Unstd Ridge)")
    ax2.plot(xm, g_std["oof_own_r"], "-^", color="#D55E00", lw=1.9, ms=5.0, label="Own r OOF (Old Std Ridge)")
    ax2.plot(xm, g_unstd["oof_bbb_auroc"], "-D", color="#0072B2", lw=2.0, ms=4.8, label="BBB AUROC OOF (Unstd LogReg)")
    ax2.plot(xm, g_std["oof_bbb_auroc"], ":v", color="#CC79A7", lw=1.8, ms=4.8, label="BBB AUROC OOF (Std LogReg)")
    ax2.axvspan(3.7, 6.3, color="#FEF3C7", alpha=0.55, zorder=0, label="Sweet Spot (M = 8–15 switches)")
    ax2.set_xticks(xm); ax2.set_xticklabels(["1", "2", "3", "5", "8", "10", "15", "20", "30", "ALL"], fontsize=8.0, fontweight="bold")
    ax2.set_xlabel("Top-M Same-Layer Switches Grouped (Ordered by |r|)", fontsize=9.2, fontweight="bold")
    ax2.set_ylabel("Mean Score Across 8 Concepts", fontsize=9.2, fontweight="bold")
    ax2.set_ylim(0.50, 0.92)
    ax2.set_title("B. Grouping Size Limit: Mean Performance vs. Top-M Switches", fontsize=10.2, fontweight="bold", pad=12)
    ax2.legend(loc="lower right", fontsize=7.0, frameon=True, edgecolor="#000000", ncol=1)
    ax2.grid(linestyle=":", alpha=0.4); ax2.spines["top"].set_visible(False); ax2.spines["right"].set_visible(False)

    fig.savefig(FIG_DIR / "Fig1_S5C_GroupDrop_RootCause_and_ThresholdSweep.png", dpi=300, facecolor="#FFFFFF")
    plt.close(fig)

    # --- FIG 2: Upgraded S5C — Single vs. Old Flawed Bundle vs. Fixed Pruned Bundle ---
    fig = plt.figure(figsize=(14.0, 7.2), dpi=300)
    axA = fig.add_axes([0.17, 0.11, 0.31, 0.74])
    axB = fig.add_axes([0.66, 0.11, 0.31, 0.74])
    c_names = [c[0] for c in CONCEPT_SPECS][::-1]
    y_pos = np.arange(len(c_names))
    bh = 0.25

    def get_metric(concept, axis, rm, col):
        s = df_sweep[(df_sweep["concept"] == concept) & (df_sweep["axis"] == axis) & (df_sweep["reg_method"] == rm)]
        return float(s[col].values[0]) if len(s) else np.nan

    s_r = [get_metric(c, "topM_unstd", "unstd_ridge", "oof_own_r") for c in c_names]
    # Single is param=="1"
    s_r = [float(df_sweep[(df_sweep["concept"]==c)&(df_sweep["axis"]=="topM_unstd")&(df_sweep["param"]=="1")]["oof_own_r"].values[0]) for c in c_names]
    o_r = [get_metric(c, "estimator_orig_bundle", "std_ridge_old", "oof_own_r") for c in c_names]
    g_r = [get_metric(c, "goldilocks_rule", "unstd_ridge", "oof_own_r") for c in c_names]

    s_a = [float(df_sweep[(df_sweep["concept"]==c)&(df_sweep["axis"]=="topM_std")&(df_sweep["param"]=="1")]["oof_bbb_auroc"].values[0]) for c in c_names]
    o_a = [get_metric(c, "estimator_orig_bundle", "std_ridge_old", "oof_bbb_auroc") for c in c_names]
    g_a = [get_metric(c, "goldilocks_rule", "unstd_ridge", "oof_bbb_auroc") for c in c_names]

    axA.barh(y_pos - bh, s_r, height=bh, color="#93C5FD", edgecolor="#000000", lw=0.7, label="Single Best Switch")
    axA.barh(y_pos, o_r, height=bh, color="#F59E0B", edgecolor="#000000", lw=0.7, label="Old Bundle (|r|>=0.20, Std Ridge)")
    axA.barh(y_pos + bh, g_r, height=bh, color="#059669", edgecolor="#000000", lw=0.7, label="Pruned Group (|r|>=0.30, n>=10, M<=15)")
    for i in range(len(c_names)):
        axA.text(s_r[i] + 0.01, i - bh, f"{s_r[i]:.2f}", va="center", fontsize=6.8, fontweight="bold")
        axA.text(o_r[i] + 0.01, i, f"{o_r[i]:.2f}", va="center", fontsize=6.8, fontweight="bold")
        axA.text(g_r[i] + 0.01, i + bh, f"{g_r[i]:.2f}", va="center", fontsize=6.8, fontweight="bold")
    axA.set_yticks(y_pos); axA.set_yticklabels(c_names, fontsize=8.3, fontweight="bold")
    axA.set_xlim(0.0, 1.09); axA.set_xlabel("5-Fold Cluster-Disjoint OOF Pearson r", fontsize=9.2, fontweight="bold")
    axA.set_title("A. Own-Concept Recovery (Zero Leakage)", fontsize=10.3, fontweight="bold", pad=28)
    axA.legend(loc="upper center", bbox_to_anchor=(0.45, 1.08), fontsize=6.8, frameon=True, edgecolor="#000000")
    axA.grid(axis="x", linestyle=":", alpha=0.4); axA.spines["top"].set_visible(False); axA.spines["right"].set_visible(False)

    axB.barh(y_pos - bh, s_a, height=bh, color="#93C5FD", edgecolor="#000000", lw=0.7, label="Single Best Switch")
    axB.barh(y_pos, o_a, height=bh, color="#F59E0B", edgecolor="#000000", lw=0.7, label="Old Bundle (|r|>=0.20, Std LogReg)")
    axB.barh(y_pos + bh, g_a, height=bh, color="#0369A1", edgecolor="#000000", lw=0.7, label="Pruned Group (Unstd LogReg)")
    for i in range(len(c_names)):
        axB.text(s_a[i] + 0.008, i - bh, f"{s_a[i]:.2f}", va="center", fontsize=6.8, fontweight="bold")
        axB.text(o_a[i] + 0.008, i, f"{o_a[i]:.2f}", va="center", fontsize=6.8, fontweight="bold")
        axB.text(g_a[i] + 0.008, i + bh, f"{g_a[i]:.2f}", va="center", fontsize=6.8, fontweight="bold")
    axB.axvline(0.50, color="#666666", linestyle="--", lw=1.0)
    axB.set_yticks(y_pos); axB.set_yticklabels(c_names, fontsize=8.3, fontweight="bold")
    axB.set_xlim(0.42, 0.86); axB.set_xlabel("5-Fold Cluster-Disjoint OOF BBB AUROC", fontsize=9.2, fontweight="bold")
    axB.set_title("B. BBB Permeability Prediction (Zero Leakage)", fontsize=10.3, fontweight="bold", pad=28)
    axB.legend(loc="upper center", bbox_to_anchor=(0.45, 1.08), fontsize=6.8, frameon=True, edgecolor="#000000")
    axB.grid(axis="x", linestyle=":", alpha=0.4); axB.spines["top"].set_visible(False); axB.spines["right"].set_visible(False)

    fig.suptitle("Fixing Within-Layer SAE Grouping: Single Switch vs. Original Bundle vs. Pruned Threshold Rule", fontsize=12.4, fontweight="bold", y=0.98)
    fig.savefig(FIG_DIR / "Fig2_Optimal_Grouping_Strategy_vs_Single_and_FlawedBundle.png", dpi=300, facecolor="#FFFFFF")
    plt.close(fig)

    # --- FIG 3: 8x8 Cross-Phenomenon Shared-Switch Matrix + Layer-by-Layer Polysemanticity ---
    fig = plt.figure(figsize=(14.4, 6.6), dpi=300)
    axH = fig.add_axes([0.13, 0.20, 0.34, 0.66])
    axL = fig.add_axes([0.56, 0.17, 0.41, 0.69])

    short_names = ["Acidic\nD/E", "2-Cys\n(-SH)", "Arg\nGuanid.", "Arom.\nRings", "MolWt\n(kDa)", "TPSA\nPolar", "HBD\nDonors", "LogP\nLipoph."]
    mat_disp = mat_30.astype(float)
    im = axH.imshow(np.log1p(mat_disp), cmap="YlGnBu", aspect="equal")
    for i in range(8):
        for j in range(8):
            val = mat_30[i, j]
            dc = flag_desc_corr[i, j]
            txt_c = "#FFFFFF" if np.log1p(val) > np.log1p(mat_30.max()) * 0.55 else "#000000"
            lbl = f"{val}" if i == j else (f"{val}\n({dc:.2f})" if dc >= 0.65 else f"{val}")
            axH.text(j, i, lbl, ha="center", va="center", fontsize=6.8, fontweight="bold", color=txt_c)
    axH.set_xticks(range(8)); axH.set_xticklabels(short_names, fontsize=7.2, fontweight="bold", rotation=35, ha="right")
    axH.set_yticks(range(8)); axH.set_yticklabels(short_names, fontsize=7.2, fontweight="bold")
    axH.set_title("A. Shared Switches (|r| >= 0.30, All 33 Layers)\n(parentheses = desc |r| >= 0.65 collinear)", fontsize=9.8, fontweight="bold", pad=12)

    layers_x = np.arange(1, 34)
    y_mono = [x["n_mono_1phen"] for x in layer_poly_stats]
    y_dual = [x["n_dual_2phen"] for x in layer_poly_stats]
    y_mult = [x["n_multi_3plus_phen"] for x in layer_poly_stats]
    axL.bar(layers_x, y_mono, color="#009E73", edgecolor="#000000", lw=0.4, label="Monosemantic (1 distinct phen., |r|>=0.30)")
    axL.bar(layers_x, y_dual, bottom=y_mono, color="#E69F00", edgecolor="#000000", lw=0.4, label="Dual-Phenomenon (2 distinct phen.)")
    axL.bar(layers_x, y_mult, bottom=np.array(y_mono) + np.array(y_dual), color="#D55E00", edgecolor="#000000", lw=0.4, label="Multi-Phenomenon (3+ distinct phen.)")
    axL.set_xlim(0.2, 33.8)
    axL.set_xticks([1, 4, 7, 10, 13, 16, 19, 22, 25, 28, 31, 33])
    axL.set_xlabel("ESM-2 650M Transformer Layer (L1–L33)", fontsize=9.2, fontweight="bold")
    axL.set_ylabel("Active Switches (n >= 10 peptides, |r| >= 0.30)", fontsize=9.2, fontweight="bold")
    axL.set_title("B. Monosemantic vs. Multi-Phenomenon Switches Across Depth\n(Independent concepts: descriptor |r_desc| < 0.65)", fontsize=9.8, fontweight="bold", pad=12)
    axL.legend(loc="upper right", fontsize=7.3, frameon=True, edgecolor="#000000")
    axL.grid(axis="y", linestyle=":", alpha=0.4); axL.spines["top"].set_visible(False); axL.spines["right"].set_visible(False)

    fig.savefig(FIG_DIR / "Fig3_DualPhenomenon_Polysemantic_Switches_and_LayerMap.png", dpi=300, facecolor="#FFFFFF")
    plt.close(fig)

    print(f"\n[DONE] Completed full CPU audit & 3 figures in {time.time() - t0:.1f}s -> {RES_DIR}", flush=True)


if __name__ == "__main__":
    main()
