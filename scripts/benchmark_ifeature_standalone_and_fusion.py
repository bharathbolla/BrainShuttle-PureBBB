#!/usr/bin/env python3
"""
Official Superzchen/iFeature (Chen et al., Bioinformatics 2018) Benchmark:
  1. Extracts exact peptide-safe (min_len = 5) official iFeature descriptors across N = 744.
  2. Benchmarks 3 distinct ML models (L2-LogReg, Random Forest, XGBoost + 3-model blend)
     EXCLUSIVELY on iFeature-Core, iFeature-Full, and each individual iFeature block
     under strict 5-fold cluster-disjoint CV (Train_CV n = 557) + Locked Holdout Test (n = 130).
  3. Evaluates ADDING iFeature to BioChem-62 (feature-level concat + logit fusion) AND to
     the 6 top models (C2b, B1 ProtT5, B2 ESM-C, M9 ESM-2 Multimodal, B4 Tri-PLM Consensus,
     M11 Tri-PLM Orthogonal Multimodal) via strictly Train_CV-tuned logit fusion +
     2,000-replicate paired bootstrap delta-AUROC tests (zero test peeking!).

Outputs:
  - data/feature_cache/ifeature_purebbb_744.npz
  - results/ifeature_benchmark_standalone_and_fusion.json
  - results/ifeature_benchmark_standalone_and_fusion.csv
  - figures/ifeature_audit/Fig_iFeature_Standalone_and_TopModel_Fusion.png
"""
import json
import math
import os
import sys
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
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import VarianceThreshold
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, f1_score, log_loss, matthews_corrcoef, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

ROOT = Path(__file__).resolve().parent.parent
RES_DIR = ROOT / "results"
CACHE_DIR = ROOT / "data" / "feature_cache"
FIG_DIR = ROOT / "figures" / "ifeature_audit"
FIG_DIR.mkdir(parents=True, exist_ok=True)

IFEAT_ROOT = Path(r"C:\Users\User\.gemini\antigravity\brain\bed99ffa-dfa0-4620-bb62-25d867bfe128\scratch\iFeature_repo\iFeature-master")


def to_matrix(res_rows):
    # iFeature returns [[header...], [name, v1, v2, ...], ...]
    header = res_rows[0][1:]
    data = np.array([[float(x) for x in r[1:]] for r in res_rows[1:]], dtype=np.float32)
    data = np.nan_to_num(data, nan=0.0, posinf=0.0, neginf=0.0)
    return data, header


def extract_official_ifeature(seqs):
    old_cwd = os.getcwd()
    sys.path.insert(0, str(IFEAT_ROOT))
    sys.path.insert(0, str(IFEAT_ROOT / "codes"))
    os.chdir(str(IFEAT_ROOT))
    try:
        from codes import (
            AAC, APAAC, CKSAAGP, CKSAAP, CTDC, CTDD, CTDT, CTriad,
            DDE, DPC, GAAC, GDPC, GTPC, Geary, Moran, NMBroto,
            PAAC, QSOrder, SOCNumber,
        )
        fastas = [[f"P{i:04d}", str(s)] for i, s in enumerate(seqs)]
        blocks = {}
        kw = {"order": "ACDEFGHIKLMNPQRSTVWY"}
        specs = [
            ("AAC", lambda: AAC.AAC(fastas, **kw)),
            ("GAAC", lambda: GAAC.GAAC(fastas, **kw)),
            ("GDPC", lambda: GDPC.GDPC(fastas, **kw)),
            ("CKSAAGP_g3", lambda: CKSAAGP.CKSAAGP(fastas, gap=3, **kw)),
            ("CTDC", lambda: CTDC.CTDC(fastas, **kw)),
            ("CTDT", lambda: CTDT.CTDT(fastas, **kw)),
            ("CTDD", lambda: CTDD.CTDD(fastas, **kw)),
            ("PAAC_l3", lambda: PAAC.PAAC(fastas, lambdaValue=3, w=0.05, **kw)),
            ("APAAC_l3", lambda: APAAC.APAAC(fastas, lambdaValue=3, w=0.05, **kw)),
            ("QSOrder_l3", lambda: QSOrder.QSOrder(fastas, nlag=3, w=0.1, **kw)),
            ("SOCNumber_l3", lambda: SOCNumber.SOCNumber(fastas, nlag=3, **kw)),
            ("Moran_l3", lambda: Moran.Moran(fastas, nlag=3, **kw)),
            ("Geary_l3", lambda: Geary.Geary(fastas, nlag=3, **kw)),
            ("NMBroto_l3", lambda: NMBroto.NMBroto(fastas, nlag=3, **kw)),
            ("DPC", lambda: DPC.DPC(fastas, **kw)),
            ("DDE", lambda: DDE.DDE(fastas, **kw)),
            ("GTPC", lambda: GTPC.GTPC(fastas, **kw)),
            ("CTriad", lambda: CTriad.CTriad(fastas, **kw)),
            ("CKSAAP_g3", lambda: CKSAAP.CKSAAP(fastas, gap=3, **kw)),
        ]
        for name, fn in specs:
            raw = fn()
            if not raw or len(raw) != len(seqs) + 1:
                raise RuntimeError(f"iFeature {name} failed or returned unexpected rows: {len(raw) if raw else 0}")
            X, hdr = to_matrix(raw)
            blocks[name] = X
            print(f"  [iFeature] {name:14s}: shape={X.shape}", flush=True)
    finally:
        os.chdir(old_cwd)
    return blocks


def safe_logit(p):
    p = np.clip(np.asarray(p, dtype=np.float64), 1e-5, 1.0 - 1e-5)
    return np.log(p / (1.0 - p))


def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-np.clip(z, -30.0, 30.0)))


def fit_predict_3models(X_tr, y_tr, X_te, folds, C_lr=0.05):
    oof = {k: np.zeros(len(y_tr), dtype=np.float64) for k in ["LR", "RF", "XGB"]}
    te_folds = {k: [] for k in ["LR", "RF", "XGB"]}
    for ti, vi in folds:
        vt = VarianceThreshold(0.0)
        xt = vt.fit_transform(X_tr[ti])
        xv = vt.transform(X_tr[vi])
        xte = vt.transform(X_te)
        sc = StandardScaler()
        xts = np.clip(sc.fit_transform(xt), -10.0, 10.0)
        xvs = np.clip(sc.transform(xv), -10.0, 10.0)
        xtes = np.clip(sc.transform(xte), -10.0, 10.0)

        clf_lr = LogisticRegression(C=C_lr, class_weight="balanced", max_iter=1000, random_state=42).fit(xts, y_tr[ti])
        oof["LR"][vi] = clf_lr.predict_proba(xvs)[:, 1]
        te_folds["LR"].append(clf_lr.predict_proba(xtes)[:, 1])

        clf_rf = RandomForestClassifier(
            n_estimators=400, max_depth=7, min_samples_leaf=4,
            class_weight="balanced", random_state=42, n_jobs=8,
        ).fit(xt, y_tr[ti])
        oof["RF"][vi] = clf_rf.predict_proba(xv)[:, 1]
        te_folds["RF"].append(clf_rf.predict_proba(xte)[:, 1])

        spw = float((y_tr[ti] == 0).sum() / max(1, (y_tr[ti] == 1).sum()))
        clf_xgb = XGBClassifier(
            n_estimators=180, max_depth=3, learning_rate=0.04,
            subsample=0.8, colsample_bytree=0.5, min_child_weight=5,
            reg_lambda=5.0, scale_pos_weight=spw, random_state=42,
            verbosity=0, n_jobs=8, eval_metric="logloss",
        ).fit(xt, y_tr[ti])
        oof["XGB"][vi] = clf_xgb.predict_proba(xv)[:, 1]
        te_folds["XGB"].append(clf_xgb.predict_proba(xte)[:, 1])

    te = {k: np.mean(te_folds[k], axis=0) for k in ["LR", "RF", "XGB"]}
    oof["Blend3"] = (oof["LR"] + oof["RF"] + oof["XGB"]) / 3.0
    te["Blend3"] = (te["LR"] + te["RF"] + te["XGB"]) / 3.0
    return oof, te


def eval_metrics(y_true, p_pred, th=0.50):
    yhat = (p_pred >= th).astype(int)
    return {
        "auroc": round(float(roc_auc_score(y_true, p_pred)), 4),
        "auprc": round(float(average_precision_score(y_true, p_pred)), 4),
        "f1": round(float(f1_score(y_true, yhat, zero_division=0)), 4),
        "mcc": round(float(matthews_corrcoef(y_true, yhat)), 4),
        "brier": round(float(brier_score_loss(y_true, p_pred)), 4),
    }


def paired_boot_delta_auroc(y, p_base, p_new, B=2000, seed=42):
    rng = np.random.default_rng(seed)
    n = len(y)
    obs = float(roc_auc_score(y, p_new) - roc_auc_score(y, p_base))
    deltas = []
    for _ in range(B):
        idx = rng.integers(0, n, size=n)
        if len(np.unique(y[idx])) < 2:
            continue
        deltas.append(roc_auc_score(y[idx], p_new[idx]) - roc_auc_score(y[idx], p_base[idx]))
    d = np.array(deltas)
    k = int(min((d <= 0).sum(), (d >= 0).sum()))
    p_val = float(min(1.0, 2.0 * (k + 1) / (len(d) + 1)))
    return {
        "delta_auroc": round(obs, 4),
        "ci95": [round(float(np.percentile(d, 2.5)), 4), round(float(np.percentile(d, 97.5)), 4)],
        "p_exact": p_val,
    }


def main():
    t0 = time.time()
    print("[1/4] Loading N=744 PureBBB dataset & exact splits...", flush=True)
    npz = np.load(CACHE_DIR / "stageB_features_all33.npz", allow_pickle=True)
    seqs = np.array([str(s) for s in npz["canonical_seq"]])
    parts = np.array([str(p) for p in npz["partition"]])
    y_all = npz["label"].astype(int)
    cids = npz["cluster_id"].astype(int)
    biochem62 = np.hstack([npz["bio44_intensive"], npz["chem18"]]).astype(np.float32)

    tr_m = parts == "train_cv"
    vc_m = parts == "val_cal"
    te_m = parts == "test_holdout"
    y_tr, y_vc, y_te = y_all[tr_m], y_all[vc_m], y_all[te_m]
    cids_tr = cids[tr_m]

    sgkf = StratifiedGroupKFold(n_splits=5)
    folds = list(sgkf.split(np.zeros(len(y_tr)), y_tr, groups=cids_tr))

    cache_path = CACHE_DIR / "ifeature_purebbb_744.npz"
    if cache_path.exists():
        print("[2/4] Loading cached official iFeature descriptors...", flush=True)
        cz = np.load(cache_path)
        blocks = {k: cz[k] for k in cz.files}
    else:
        print("[2/4] Extracting exact official Superzchen/iFeature descriptors (19 blocks, min_len=5)...", flush=True)
        blocks = extract_official_ifeature(seqs)
        np.savez_compressed(cache_path, **blocks)

    core_keys = [
        "AAC", "GAAC", "GDPC", "CKSAAGP_g3", "CTDC", "CTDT", "CTDD",
        "PAAC_l3", "APAAC_l3", "QSOrder_l3", "SOCNumber_l3",
        "Moran_l3", "Geary_l3", "NMBroto_l3",
    ]
    full_keys = core_keys + ["DPC", "DDE", "GTPC", "CTriad", "CKSAAP_g3"]

    X_core = np.hstack([blocks[k] for k in core_keys])
    X_full = np.hstack([blocks[k] for k in full_keys])
    print(f"  iFeature-Core: {X_core.shape} | iFeature-Full: {X_full.shape} | BioChem-62: {biochem62.shape}", flush=True)

    # Standalone feature sets (including BioChem-62 for apples-to-apples 3-model baseline + concat!)
    feature_sets = [
        ("BioChem-62 (Control)", biochem62, 0.05),
        ("iFeature-Core (666D)", X_core, 0.01),
        ("iFeature-Full (3464D)", X_full, 0.003),
        ("BioChem-62 + iFeature-Core", np.hstack([biochem62, X_core]), 0.01),
        ("BioChem-62 + iFeature-Full", np.hstack([biochem62, X_full]), 0.003),
        # Individual iFeature blocks to pinpoint WHAT carries signal
        ("iF: AAC (20D)", blocks["AAC"], 0.1),
        ("iF: GAAC+GDPC+CKSAAGP (130D)", np.hstack([blocks["GAAC"], blocks["GDPC"], blocks["CKSAAGP_g3"]]), 0.03),
        ("iF: CTD C+T+D (273D)", np.hstack([blocks["CTDC"], blocks["CTDT"], blocks["CTDD"]]), 0.01),
        ("iF: PAAC+APAAC (49D)", np.hstack([blocks["PAAC_l3"], blocks["APAAC_l3"]]), 0.05),
        ("iF: QSO+SOCN (52D)", np.hstack([blocks["QSOrder_l3"], blocks["SOCNumber_l3"]]), 0.05),
        ("iF: Autocorr 3x (72D)", np.hstack([blocks["Moran_l3"], blocks["Geary_l3"], blocks["NMBroto_l3"]]), 0.05),
        ("iF: DPC (400D)", blocks["DPC"], 0.03),
        ("iF: DDE (400D)", blocks["DDE"], 0.01),
        ("iF: GTPC (125D)", blocks["GTPC"], 0.03),
        ("iF: CTriad (343D)", blocks["CTriad"], 0.01),
        ("iF: CKSAAP g3 (1600D)", blocks["CKSAAP_g3"], 0.003),
    ]

    print("\n[3/4] Running 3-model (LR / RF / XGB + Blend3) 5-fold cluster-disjoint CV...", flush=True)
    standalone_rows = []
    cached_preds = {}
    for name, X, c_lr in feature_sets:
        oof, te = fit_predict_3models(X[tr_m], y_tr, X[te_m], folds, C_lr=c_lr)
        cached_preds[name] = (oof, te)
        for mk in ["LR", "RF", "XGB", "Blend3"]:
            mo = eval_metrics(y_tr, oof[mk], th=0.50)
            mt = eval_metrics(y_te, te[mk], th=0.50)
            standalone_rows.append({
                "feature_set": name, "n_dims": int(X.shape[1]), "model": mk,
                "oof_auroc": mo["auroc"], "oof_auprc": mo["auprc"], "oof_mcc": mo["mcc"],
                "test_auroc": mt["auroc"], "test_auprc": mt["auprc"], "test_f1": mt["f1"],
                "test_mcc": mt["mcc"], "test_brier": mt["brier"],
            })
        b_oof = eval_metrics(y_tr, oof["Blend3"])
        b_te = eval_metrics(y_te, te["Blend3"])
        print(f"  {name:30s} ({X.shape[1]:4d}D) | Blend3 OOF={b_oof['auroc']:.3f} | Test={b_te['auroc']:.3f} (LR={eval_metrics(y_te, te['LR'])['auroc']:.3f}, RF={eval_metrics(y_te, te['RF'])['auroc']:.3f}, XGB={eval_metrics(y_te, te['XGB'])['auroc']:.3f})", flush=True)

    # [4/4] Adding iFeature-Core (and iFeature-Full) to ALL cached top models (strictly Train_CV log-loss tuned!)
    print("\n[4/4] Testing Fusion: Adding iFeature Blend3 onto Cached Top Models (Train_CV log-loss tuned)...", flush=True)
    ob = np.load(RES_DIR / "stageB_optionB_preds.npz")
    oc = np.load(RES_DIR / "stageB_optionC_preds.npz")
    top_models = [
        ("Zero-pLM BioChem-62", oc["oof_prob_C1b_Control_Bio44_Chem18_Only"], oc["te_prob_C1b_Control_Bio44_Chem18_Only"]),
        ("ESM-C 600M (L36 Final)", ob["oof_prob_B2_ESMC600M_LastLayer_L36"], ob["te_prob_B2_ESMC600M_LastLayer_L36"]),
        ("ESM-C 600M (Multi-Stn)", ob["oof_prob_B2_ESMC600M_MultiStation"], ob["te_prob_B2_ESMC600M_MultiStation"]),
        ("ProtT5-XL (Multi-Stn)", ob["oof_prob_B1_ProtT5_MultiStation"], ob["te_prob_B1_ProtT5_MultiStation"]),
        ("ESM-2 Multi-Stn+SoftAPD3", oc["oof_prob_C2b_ESM2_MultiStation_SoftAPD3"], oc["te_prob_C2b_ESM2_MultiStation_SoftAPD3"]),
        ("Multi-Stn ESM-2 Multimod (M9)", ob["oof_prob_M9_Locked_Ref_Check"], ob["te_prob_M9_Locked_Ref_Check"]),
        ("Tri-PLM Consensus (B4)", ob["oof_prob_B4_TriPLM_Orthogonal_Consensus"], ob["te_prob_B4_TriPLM_Orthogonal_Consensus"]),
        ("Tri-PLM Orthog. Multimod (M11)", ob["oof_prob_M11_OptionB_GrandOrthogonalMultimodal"], ob["te_prob_M11_OptionB_GrandOrthogonalMultimodal"]),
    ]

    # Pick iFeature-Core Blend3 and iFeature-Full Blend3 strictly as candidate add-ons
    fusion_rows = []
    for if_name in ["iFeature-Core (666D)", "iFeature-Full (3464D)"]:
        oof_if, te_if = cached_preds[if_name][0]["Blend3"], cached_preds[if_name][1]["Blend3"]
        lif_oof, lif_te = safe_logit(oof_if), safe_logit(te_if)
        for mname, oof_b, te_b in top_models:
            lb_oof, lb_te = safe_logit(oof_b), safe_logit(te_b)
            # Tune fusion weight w in [0.00, 0.05, ..., 0.50] strictly on Train_CV OOF AUROC (no test peeking!)
            best_w, best_ll = 0.0, 999.0
            for w in np.linspace(0.0, 0.50, 21):
                p_cand = sigmoid((1.0 - w) * lb_oof + w * lif_oof)
                ll = float(log_loss(y_tr, p_cand))
                if ll < best_ll:
                    best_ll, best_w = ll, float(w)
            p_oof_f = sigmoid((1.0 - best_w) * lb_oof + best_w * lif_oof)
            p_te_f = sigmoid((1.0 - best_w) * lb_te + best_w * lif_te)
            # Also evaluate fixed 80/20 blend (zero tuning!)
            p_oof_20 = sigmoid(0.80 * lb_oof + 0.20 * lif_oof)
            p_te_20 = sigmoid(0.80 * lb_te + 0.20 * lif_te)

            mb_oof = eval_metrics(y_tr, oof_b)
            mb_te = eval_metrics(y_te, te_b)
            mf_oof = eval_metrics(y_tr, p_oof_f)
            mf_te = eval_metrics(y_te, p_te_f)
            m20_te = eval_metrics(y_te, p_te_20)
            bt_tuned = paired_boot_delta_auroc(y_te, te_b, p_te_f)
            bt_20 = paired_boot_delta_auroc(y_te, te_b, p_te_20)
            fusion_rows.append({
                "addon": if_name, "base_model": mname,
                "tuned_w_ifeature": round(best_w, 3),
                "base_oof_auroc": mb_oof["auroc"], "tuned_oof_auroc": mf_oof["auroc"],
                "delta_oof_auroc": round(mf_oof["auroc"] - mb_oof["auroc"], 4),
                "base_test_auroc": mb_te["auroc"], "tuned_test_auroc": mf_te["auroc"],
                "delta_test_auroc_tuned": bt_tuned["delta_auroc"],
                "ci95_tuned": bt_tuned["ci95"], "p_tuned": bt_tuned["p_exact"],
                "fixed8020_test_auroc": m20_te["auroc"],
                "delta_test_auroc_8020": bt_20["delta_auroc"],
                "p_8020": bt_20["p_exact"],
                "base_test_auprc": mb_te["auprc"], "tuned_test_auprc": mf_te["auprc"],
                "base_test_brier": mb_te["brier"], "tuned_test_brier": mf_te["brier"],
            })
            if if_name == "iFeature-Core (666D)":
                print(f"  +Core -> {mname:30s} | w={best_w:.2f} | OOF {mb_oof['auroc']:.3f}->{mf_oof['auroc']:.3f} | "
                      f"Test {mb_te['auroc']:.3f}->{mf_te['auroc']:.3f} (Δ={bt_tuned['delta_auroc']:+.3f}, p={bt_tuned['p_exact']:.3f}) | "
                      f"80/20 Test={m20_te['auroc']:.3f} (Δ={bt_20['delta_auroc']:+.3f})", flush=True)
            else:
                print(f"  +Full -> {mname:30s} | w={best_w:.2f} | OOF {mb_oof['auroc']:.3f}->{mf_oof['auroc']:.3f} | "
                      f"Test {mb_te['auroc']:.3f}->{mf_te['auroc']:.3f} (Δ={bt_tuned['delta_auroc']:+.3f}, p={bt_tuned['p_exact']:.3f}) | "
                      f"80/20 Test={m20_te['auroc']:.3f} (Δ={bt_20['delta_auroc']:+.3f})", flush=True)

    # Also test feature-level concat BioChem-62 vs BioChem-62 + iFeature-Core/Full paired bootstrap!
    bc_te = cached_preds["BioChem-62 (Control)"][1]["Blend3"]
    bc_if_core_te = cached_preds["BioChem-62 + iFeature-Core"][1]["Blend3"]
    bc_if_full_te = cached_preds["BioChem-62 + iFeature-Full"][1]["Blend3"]
    feat_concat_tests = {
        "BioChem62_vs_plus_iFeatureCore_Blend3": paired_boot_delta_auroc(y_te, bc_te, bc_if_core_te),
        "BioChem62_vs_plus_iFeatureFull_Blend3": paired_boot_delta_auroc(y_te, bc_te, bc_if_full_te),
    }

    # Save JSON & CSV
    out = {
        "runtime_sec": round(time.time() - t0, 1),
        "n_core_dims": int(X_core.shape[1]),
        "n_full_dims": int(X_full.shape[1]),
        "core_blocks": core_keys,
        "full_only_blocks": ["DPC", "DDE", "GTPC", "CTriad", "CKSAAP_g3"],
        "standalone_rows": standalone_rows,
        "fusion_rows": fusion_rows,
        "feature_concat_tests": feat_concat_tests,
    }
    (RES_DIR / "ifeature_benchmark_standalone_and_fusion.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    pd.DataFrame(standalone_rows).to_csv(RES_DIR / "ifeature_standalone_results.csv", index=False)
    pd.DataFrame(fusion_rows).to_csv(RES_DIR / "ifeature_fusion_results.csv", index=False)

    # Render crisp 300-DPI 2-Panel Figure (pitch-black #000000 typography)
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "axes.edgecolor": "#000000", "axes.labelcolor": "#000000",
        "xtick.color": "#000000", "ytick.color": "#000000", "text.color": "#000000",
        "figure.facecolor": "#FFFFFF", "axes.facecolor": "#FFFFFF",
    })
    df_s = pd.DataFrame(standalone_rows)
    df_f = pd.DataFrame(fusion_rows)

    fig = plt.figure(figsize=(14.6, 7.1), dpi=300)
    ax1 = fig.add_axes([0.19, 0.12, 0.31, 0.75])
    ax2 = fig.add_axes([0.66, 0.12, 0.31, 0.75])

    # Panel A: Standalone 3-model Blend3 (OOF vs Test) on key feature sets
    show_sets = [
        "iF: CTriad (343D)", "iF: DPC (400D)", "iF: DDE (400D)",
        "iF: CKSAAP g3 (1600D)", "iF: GTPC (125D)", "iF: Autocorr 3x (72D)",
        "iF: QSO+SOCN (52D)", "iF: PAAC+APAAC (49D)", "iF: AAC (20D)",
        "iF: CTD C+T+D (273D)", "iF: GAAC+GDPC+CKSAAGP (130D)",
        "iFeature-Core (666D)", "iFeature-Full (3464D)",
        "BioChem-62 (Control)", "BioChem-62 + iFeature-Core", "BioChem-62 + iFeature-Full",
    ]
    sub_b = df_s[(df_s["model"] == "Blend3") & (df_s["feature_set"].isin(show_sets))].set_index("feature_set").reindex(show_sets)
    yp = np.arange(len(show_sets))
    bh = 0.36
    ax1.barh(yp - bh/2, sub_b["oof_auroc"], height=bh, color="#93C5FD", edgecolor="#000000", lw=0.6, label="5-Fold Cluster-Disjoint OOF")
    ax1.barh(yp + bh/2, sub_b["test_auroc"], height=bh, color="#009E73", edgecolor="#000000", lw=0.6, label="Locked Holdout Test (n=130)")
    for i, (ov, tv) in enumerate(zip(sub_b["oof_auroc"], sub_b["test_auroc"])):
        ax1.text(tv + 0.008, i + bh/2, f"{tv:.2f}", va="center", fontsize=6.4, fontweight="bold")
    ax1.axvline(0.50, color="#64748B", linestyle="--", lw=0.9)
    ax1.axvline(0.7645, color="#D55E00", linestyle=":", lw=1.2, label="M11 Tri-PLM Ref (0.76)")
    ax1.set_yticks(yp)
    ax1.set_yticklabels([s.replace("iF: ", "") for s in show_sets], fontsize=7.0, fontweight="bold")
    ax1.set_xlim(0.42, 0.87)
    ax1.set_xlabel("AUROC (3-Model Blend: LR + RF + XGB)", fontsize=9.0, fontweight="bold")
    ax1.set_title("A. Official iFeature Standalone & BioChem-62 Fusion", fontsize=9.9, fontweight="bold", pad=12)
    ax1.legend(loc="lower right", fontsize=6.6, frameon=True, edgecolor="#000000")
    ax1.grid(axis="x", linestyle=":", alpha=0.4)
    ax1.spines["top"].set_visible(False); ax1.spines["right"].set_visible(False)

    # Panel B: Adding iFeature-Core (logit-fused, Train_CV tuned) to Top Models
    fc = df_f[df_f["addon"] == "iFeature-Core (666D)"].copy()
    ym = np.arange(len(fc))
    bh2 = 0.25
    ax2.barh(ym - bh2, fc["base_test_auroc"], height=bh2, color="#CBD5E1", edgecolor="#000000", lw=0.6, label="Base Top Model (Test)")
    ax2.barh(ym, fc["tuned_test_auroc"], height=bh2, color="#0072B2", edgecolor="#000000", lw=0.6, label="+ iFeature-Core (CV-tuned w)")
    ax2.barh(ym + bh2, fc["fixed8020_test_auroc"], height=bh2, color="#E69F00", edgecolor="#000000", lw=0.6, label="+ iFeature-Core (fixed 80/20)")
    for i, r in enumerate(fc.itertuples()):
        ax2.text(max(r.base_test_auroc, r.tuned_test_auroc, r.fixed8020_test_auroc) + 0.004, i,
                 f"Δ={r.delta_test_auroc_tuned:+.3f}", va="center", fontsize=6.6, fontweight="bold")
    ax2.set_yticks(ym); ax2.set_yticklabels(fc["base_model"], fontsize=7.4, fontweight="bold")
    ax2.set_xlim(0.68, 0.84)
    ax2.set_xlabel("Locked Holdout Test AUROC (n = 130)", fontsize=9.0, fontweight="bold")
    ax2.set_title("B. Impact of Adding iFeature-Core to Top Models", fontsize=9.9, fontweight="bold", pad=12)
    ax2.legend(loc="lower right", fontsize=6.6, frameon=True, edgecolor="#000000")
    ax2.grid(axis="x", linestyle=":", alpha=0.4)
    ax2.spines["top"].set_visible(False); ax2.spines["right"].set_visible(False)

    fig.suptitle("Official iFeature Package (Chen et al., Bioinformatics 2018) Benchmark on PureBBB (N = 744)", fontsize=11.8, fontweight="bold", y=0.975)
    fig.savefig(FIG_DIR / "Fig_iFeature_Standalone_and_TopModel_Fusion.png", dpi=300, facecolor="#FFFFFF")
    plt.close(fig)
    print(f"\n[DONE] iFeature benchmark finished in {time.time()-t0:.1f}s -> {RES_DIR}", flush=True)


if __name__ == "__main__":
    main()
