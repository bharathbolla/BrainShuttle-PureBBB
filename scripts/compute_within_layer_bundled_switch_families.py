#!/usr/bin/env python3
"""
STRICTLY WITHIN-LAYER Bundled Multi-Switch Family Group-Effects Analysis
for Brain Shuttle (1 Champion Layer x 4,096 Top-K SAE Switches per Concept — ZERO cross-layer mixing!).

Directly addresses the user's mechanistic insight:
  - Bundling across all 33 layers mixes early, mid, and deep depth trajectories.
  - Bundling strictly WITHIN a single layer (the concept's champion layer on Train_CV)
    directly tests intra-layer feature splitting / distributed encoding inside one residual stream!

Outputs:
  - results/stageC_within_layer_bundled_switch_families.{json,csv}
  - figures/grandma_deciphering_plates/Plate2D_Bundled_Switch_Family_Group_Effects_N744.png
  - Updates Tab 4 of Supplementary_Data_S2 (in JCIM_Submission_v1 and JCIM_Submission_v2)
"""
import json
import shutil
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
import numpy as np
import pandas as pd
import torch
from openpyxl import load_workbook
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.utils import get_column_letter
from sklearn.linear_model import LogisticRegression, RidgeCV
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parent.parent
RES_DIR = ROOT / "results"
PLATES_DIR = ROOT / "figures" / "grandma_deciphering_plates"
V1_DIR = ROOT / "JCIM_Submission_v1"
V2_DIR = ROOT / "JCIM_Submission_v2"
(V2_DIR / "supplementary_figures").mkdir(parents=True, exist_ok=True)

CONCEPT_SPECS = [
    ("Acidic D/E (-COOH)", "RDKit_Carboxyl_per_Res", 58, "RDKit Chem18"),
    ("2-Cys Disulfide (-SH)", "RDKit_Thiol_per_Res", 59, "RDKit Chem18"),
    ("Arg Guanidinium", "RDKit_Guanidinium_per_Res", 56, "RDKit Chem18"),
    ("Aromatic Rings / HA", "RDKit_AromRings_per_HeavyAtom", 53, "RDKit Chem18"),
    ("Molecular Weight (kDa)", "RDKit_MolWt_kDa_Ext", 60, "RDKit Chem18"),
    ("TPSA (Polar Area)", "RDKit_TPSA_div100_Ext", 62, "RDKit Chem18"),
    ("H-Bond Donors / HA", "RDKit_HBD_per_HeavyAtom", 49, "RDKit Chem18"),
    ("LogP (Lipophilicity)", "RDKit_LogP_per_HeavyAtom", 47, "RDKit Chem18"),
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


def fast_correl_cols(Z: np.ndarray, y: np.ndarray) -> np.ndarray:
    Zc = Z - Z.mean(axis=0, keepdims=True)
    yc = y - y.mean()
    zn = np.sqrt((Zc * Zc).sum(axis=0))
    yn = float(np.sqrt(np.sum(yc * yc)))
    denom = zn * yn
    num = Zc.T @ yc
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(denom > 1e-12, num / denom, 0.0)


def draw_box(ax, x, y, w, h, fc, ec="#000000", lw=1.5, radius=0.012):
    p = FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0.004,rounding_size={radius}",
                       facecolor=fc, edgecolor=ec, linewidth=lw, transform=ax.transAxes)
    ax.add_patch(p)


def main():
    t0 = time.time()
    npz = np.load(ROOT / "data" / "feature_cache" / "stageB_features_all33.npz", allow_pickle=True)
    bundle = torch.load(ROOT / "checkpoints" / "stageC_sae" / "stageC_all33_sae_bundle.pt",
                        map_location="cpu", weights_only=False)

    parts = np.array([str(p) for p in npz["partition"]])
    tr_m = parts == "train_cv"
    te_m = parts == "test_holdout"
    y_bbb_tr = npz["label"][tr_m].astype(int)
    y_bbb_te = npz["label"][te_m].astype(int)
    cids_tr = npz["cluster_id"][tr_m].astype(int)

    Y_all = np.hstack([
        npz["bio44_intensive"].astype(np.float64),
        npz["bio2_extensive"].astype(np.float64),
        npz["chem18"].astype(np.float64),
    ])
    Y_tr = Y_all[tr_m]
    Y_te = Y_all[te_m]

    X_esm_tr = npz["esm_mean_all33"][tr_m]
    X_esm_te = npz["esm_mean_all33"][te_m]

    Z_tr_layers, Z_te_layers = [], []
    for li in range(33):
        entry = bundle[f"L{li+1}"]
        k = int(entry.get("k_top", 32))
        Z_tr_layers.append(encode_topk_sae(X_esm_tr[:, li, :], entry, k=k))
        Z_te_layers.append(encode_topk_sae(X_esm_te[:, li, :], entry, k=k))

    sgkf = StratifiedGroupKFold(n_splits=5)
    folds = list(sgkf.split(np.zeros(len(y_bbb_tr)), y_bbb_tr, groups=cids_tr))
    alphas = np.logspace(-1, 4, 10)

    results = []
    for disp_name, feat_name, col_idx, cat in CONCEPT_SPECS:
        y_c_tr = Y_tr[:, col_idx]
        y_c_te = Y_te[:, col_idx]

        # 1. Identify single champion layer & switch on Train_CV
        best_l, best_sw, best_abs_r = 0, 0, -1.0
        for li in range(33):
            rl = np.abs(fast_correl_cols(Z_tr_layers[li], y_c_tr))
            si = int(np.argmax(rl))
            if rl[si] > best_abs_r:
                best_abs_r, best_l, best_sw = float(rl[si]), li, si

        # Strictly WITHIN that single champion layer (1 x 4,096 switches)!
        r_within = np.abs(fast_correl_cols(Z_tr_layers[best_l], y_c_tr))
        within_idx = np.where(r_within >= 0.20)[0]
        if len(within_idx) < 5:
            within_idx = np.argsort(r_within)[::-1][:10]
        n_within_total = int(np.sum(r_within >= 0.20))

        # STRICT INSIDE-FOLD 5-Fold CV (both champion switch AND within-layer family chosen on tr_i!)
        oof_single_concept = np.zeros(len(y_c_tr))
        oof_bundle_concept = np.zeros(len(y_c_tr))
        oof_single_bbb = np.zeros(len(y_c_tr))
        oof_bundle_bbb = np.zeros(len(y_c_tr))

        for tr_i, va_i in folds:
            # Find champion layer & switch strictly inside tr_i
            fl_best, fs_best, fr_best = 0, 0, -1.0
            for li in range(33):
                rl = np.abs(fast_correl_cols(Z_tr_layers[li][tr_i], y_c_tr[tr_i]))
                si = int(np.argmax(rl))
                if rl[si] > fr_best:
                    fr_best, fl_best, fs_best = float(rl[si]), li, si

            # Bundle STRICTLY WITHIN fl_best (|r| >= 0.20 inside that 1 layer)
            r_in_layer = np.abs(fast_correl_cols(Z_tr_layers[fl_best][tr_i], y_c_tr[tr_i]))
            f_idx = np.where(r_in_layer >= 0.20)[0]
            if len(f_idx) < 5:
                f_idx = np.argsort(r_in_layer)[::-1][:10]
            elif len(f_idx) > 80:
                f_idx = f_idx[np.argsort(r_in_layer[f_idx])[::-1][:80]]

            Z_l_tr = Z_tr_layers[fl_best][tr_i]
            Z_l_va = Z_tr_layers[fl_best][va_i]

            sc_s = StandardScaler()
            Xs_tr = sc_s.fit_transform(Z_l_tr[:, [fs_best]].astype(np.float64))
            Xs_va = sc_s.transform(Z_l_va[:, [fs_best]].astype(np.float64))
            oof_single_concept[va_i] = RidgeCV(alphas=alphas).fit(Xs_tr, y_c_tr[tr_i]).predict(Xs_va)
            oof_single_bbb[va_i] = LogisticRegression(C=1.0, class_weight="balanced", max_iter=500).fit(Xs_tr, y_bbb_tr[tr_i]).predict_proba(Xs_va)[:, 1]

            sc_b = StandardScaler()
            Xb_tr = sc_b.fit_transform(Z_l_tr[:, f_idx].astype(np.float64))
            Xb_va = sc_b.transform(Z_l_va[:, f_idx].astype(np.float64))
            oof_bundle_concept[va_i] = RidgeCV(alphas=alphas).fit(Xb_tr, y_c_tr[tr_i]).predict(Xb_va)
            oof_bundle_bbb[va_i] = LogisticRegression(C=0.1, class_weight="balanced", max_iter=500).fit(Xb_tr, y_bbb_tr[tr_i]).predict_proba(Xb_va)[:, 1]

        r_single_oof = float(np.corrcoef(oof_single_concept, y_c_tr)[0, 1])
        r_bundle_oof = float(np.corrcoef(oof_bundle_concept, y_c_tr)[0, 1])
        auc_single_oof = float(roc_auc_score(y_bbb_tr, oof_single_bbb))
        auc_bundle_oof = float(roc_auc_score(y_bbb_tr, oof_bundle_bbb))

        # Evaluate on locked Test_Holdout (n = 130)
        sc_sf = StandardScaler()
        Xs_full_tr = sc_sf.fit_transform(Z_tr_layers[best_l][:, [best_sw]].astype(np.float64))
        Xs_full_te = sc_sf.transform(Z_te_layers[best_l][:, [best_sw]].astype(np.float64))
        r_single_test = float(np.corrcoef(RidgeCV(alphas=alphas).fit(Xs_full_tr, y_c_tr).predict(Xs_full_te), y_c_te)[0, 1])

        sc_bf = StandardScaler()
        Xb_full_tr = sc_bf.fit_transform(Z_tr_layers[best_l][:, within_idx].astype(np.float64))
        Xb_full_te = sc_bf.transform(Z_te_layers[best_l][:, within_idx].astype(np.float64))
        r_bundle_test = float(np.corrcoef(RidgeCV(alphas=alphas).fit(Xb_full_tr, y_c_tr).predict(Xb_full_te), y_c_te)[0, 1])
        auc_bundle_test = float(roc_auc_score(y_bbb_te, LogisticRegression(C=0.1, class_weight="balanced", max_iter=500).fit(Xb_full_tr, y_bbb_tr).predict_proba(Xb_full_te)[:, 1]))

        rec = {
            "display_name": disp_name,
            "feature": feat_name,
            "category": cat,
            "champion_layer": f"L{best_l+1}",
            "best_single_switch": f"L{best_l+1} #{best_sw}",
            "n_within_layer_switches": int(len(within_idx)),
            "n_within_layer_ge_020": n_within_total,
            "single_own_r_oof": round(r_single_oof, 4),
            "bundled_own_r_oof": round(r_bundle_oof, 4),
            "delta_own_r_oof": round(r_bundle_oof - r_single_oof, 4),
            "single_own_r_test": round(r_single_test, 4),
            "bundled_own_r_test": round(r_bundle_test, 4),
            "single_bbb_auroc_oof": round(auc_single_oof, 4),
            "bundled_bbb_auroc_oof": round(auc_bundle_oof, 4),
            "delta_bbb_auroc_oof": round(auc_bundle_oof - auc_single_oof, 4),
            "bundled_bbb_auroc_test": round(auc_bundle_test, 4),
        }
        results.append(rec)
        print(f"  {disp_name:24s} ({rec['champion_layer']}, n={rec['n_within_layer_switches']:2d} in-layer) | "
              f"Own r OOF: {r_single_oof:.3f} -> {r_bundle_oof:.3f} (Test {r_bundle_test:.3f}) | "
              f"BBB AUROC OOF: {auc_single_oof:.3f} -> {auc_bundle_oof:.3f}")

    (RES_DIR / "stageC_within_layer_bundled_switch_families.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    pd.DataFrame(results).to_csv(RES_DIR / "stageC_within_layer_bundled_switch_families.csv", index=False)

    # Render updated Plate 2D (STRICTLY WITHIN-LAYER!)
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "axes.edgecolor": "#000000", "axes.labelcolor": "#000000",
        "xtick.color": "#000000", "ytick.color": "#000000", "text.color": "#000000",
        "figure.facecolor": "#FFFFFF", "axes.facecolor": "#FFFFFF",
    })
    fig = plt.figure(figsize=(13.2, 7.6), dpi=300)
    ax_top = fig.add_axes([0.02, 0.67, 0.96, 0.30])
    ax_top.set_axis_off()
    ax_top.text(0.50, 0.90, "Within-Layer Group Effects of Bundling Top-K SAE Switches: Single Specialist vs. Same-Layer Family",
                ha="center", va="center", fontsize=12.8, fontweight="bold", color="#000000", transform=ax_top.transAxes)

    draw_box(ax_top, 0.08, 0.14, 0.255, 0.60, fc="#FFF2CC", ec="#D99A00", lw=1.8)
    ax_top.text(0.2075, 0.57, "1. SINGLE IN-LAYER SWITCH", ha="center", va="center", fontsize=9.2, fontweight="bold", transform=ax_top.transAxes)
    ax_top.text(0.2075, 0.33, f"e.g., {results[0]['best_single_switch']} (solo switch)\nFires on ONE acidic sub-scaffold ->\nsolo own-concept r & BBB AUROC capped",
                ha="center", va="center", fontsize=8.0, linespacing=1.35, transform=ax_top.transAxes)

    ax_top.annotate("", xy=(0.365, 0.44), xytext=(0.338, 0.44), xycoords="axes fraction",
                    arrowprops=dict(arrowstyle="->", color="#000000", lw=2.2))

    draw_box(ax_top, 0.370, 0.14, 0.265, 0.60, fc="#E8FAF1", ec="#1A7F5A", lw=1.8)
    ax_top.text(0.5025, 0.57, "2. BUNDLE WITHIN SAME LAYER", ha="center", va="center", fontsize=9.2, fontweight="bold", transform=ax_top.transAxes)
    ax_top.text(0.5025, 0.33, "Group ONLY switches inside that 1 layer\n(|r(concept)| >= 0.20, zero cross-layer mixing)\ninto one 5-fold Ridge / Logistic sub-model",
                ha="center", va="center", fontsize=8.0, linespacing=1.35, transform=ax_top.transAxes)

    ax_top.annotate("", xy=(0.665, 0.44), xytext=(0.638, 0.44), xycoords="axes fraction",
                    arrowprops=dict(arrowstyle="->", color="#000000", lw=2.2))

    draw_box(ax_top, 0.670, 0.14, 0.265, 0.60, fc="#DDEBF7", ec="#2B6CB0", lw=1.8)
    ax_top.text(0.8025, 0.57, "3. INTRA-LAYER FEATURE SPLITTING", ha="center", va="center", fontsize=9.2, fontweight="bold", transform=ax_top.transAxes)
    r0, r1 = results[0], results[7]
    ax_top.text(0.8025, 0.33,
                f"Same-layer specialists stitch cleanly:\n"
                f"Carboxyl ({r0['champion_layer']}) r: {r0['single_own_r_oof']:.2f} -> {r0['bundled_own_r_oof']:.2f};\n"
                f"LogP ({r1['champion_layer']}) r: {r1['single_own_r_oof']:.2f} -> {r1['bundled_own_r_oof']:.2f} (BBB lift up to +{max(x['delta_bbb_auroc_oof'] for x in results):.2f})",
                ha="center", va="center", fontsize=7.9, linespacing=1.35, transform=ax_top.transAxes)

    axA = fig.add_axes([0.18, 0.09, 0.31, 0.47])
    axB = fig.add_axes([0.66, 0.09, 0.31, 0.47])
    labels = [f"{r['display_name']}\n({r['champion_layer']}, n={r['n_within_layer_switches']})" for r in results][::-1]
    y_pos = np.arange(len(labels))
    h_bar = 0.36

    s_own = [r["single_own_r_oof"] for r in results][::-1]
    b_own = [r["bundled_own_r_oof"] for r in results][::-1]
    s_bbb = [r["single_bbb_auroc_oof"] for r in results][::-1]
    b_bbb = [r["bundled_bbb_auroc_oof"] for r in results][::-1]

    axA.barh(y_pos - h_bar/2, s_own, height=h_bar, color="#93C5FD", edgecolor="#000000", lw=0.9, label="Best Single Switch")
    axA.barh(y_pos + h_bar/2, b_own, height=h_bar, color="#059669", edgecolor="#000000", lw=0.9, label="Same-Layer Bundle (Ridge)")
    for i, (sv, bv) in enumerate(zip(s_own, b_own)):
        axA.text(sv + 0.015, i - h_bar/2, f"{sv:.2f}", va="center", ha="left", fontsize=8.0, fontweight="bold")
        axA.text(bv + 0.015, i + h_bar/2, f"{bv:.2f}", va="center", ha="left", fontsize=8.0, fontweight="bold")
    axA.set_yticks(y_pos); axA.set_yticklabels(labels, fontsize=8.0, fontweight="bold")
    axA.set_xlim(0.0, 1.15); axA.set_xlabel("Held-Out 5-Fold OOF Pearson r (Own RDKit Concept)", fontsize=9.0, fontweight="bold")
    axA.set_title("A. Own-Concept Recovery (Within 1 Layer)", fontsize=10.0, fontweight="bold", pad=34)
    axA.legend(loc="upper center", bbox_to_anchor=(0.5, 1.11), ncol=2, frameon=True, edgecolor="#000000", fontsize=7.6)
    axA.grid(axis="x", linestyle=":", alpha=0.45, color="#666666"); axA.spines["top"].set_visible(False); axA.spines["right"].set_visible(False)

    axB.barh(y_pos - h_bar/2, s_bbb, height=h_bar, color="#FDBA74", edgecolor="#000000", lw=0.9, label="Best Single Switch")
    axB.barh(y_pos + h_bar/2, b_bbb, height=h_bar, color="#0369A1", edgecolor="#000000", lw=0.9, label="Same-Layer Bundle (Logistic)")
    for i, (sv, bv) in enumerate(zip(s_bbb, b_bbb)):
        axB.text(sv + 0.012, i - h_bar/2, f"{sv:.2f}", va="center", ha="left", fontsize=8.0, fontweight="bold")
        axB.text(bv + 0.012, i + h_bar/2, f"{bv:.2f}", va="center", ha="left", fontsize=8.0, fontweight="bold")
    axB.axvline(0.50, color="#666666", linestyle="--", lw=1.0)
    axB.set_yticks(y_pos); axB.set_yticklabels(labels, fontsize=8.0, fontweight="bold")
    axB.set_xlim(0.40, 0.92); axB.set_xlabel("Held-Out 5-Fold OOF BBB AUROC", fontsize=9.0, fontweight="bold")
    axB.set_title("B. BBB Permeability Lift (Within 1 Layer)", fontsize=10.0, fontweight="bold", pad=34)
    axB.legend(loc="upper center", bbox_to_anchor=(0.5, 1.11), ncol=2, frameon=True, edgecolor="#000000", fontsize=7.6)
    axB.grid(axis="x", linestyle=":", alpha=0.45, color="#666666"); axB.spines["top"].set_visible(False); axB.spines["right"].set_visible(False)

    out_png = PLATES_DIR / "Plate2D_Bundled_Switch_Family_Group_Effects_N744.png"
    fig.savefig(out_png, dpi=300, facecolor="#FFFFFF")
    plt.close(fig)
    shutil.copy2(out_png, V2_DIR / "supplementary_figures" / "FigS5C_Plate2D_Bundled_Switch_Family_Group_Effects.png")
    shutil.copy2(out_png, V1_DIR / "supplementary_figures" / "FigS5C_Plate2D_Bundled_Switch_Family_Group_Effects.png")
    print(f"[OK] Saved strictly WITHIN-LAYER Plate 2D in {time.time() - t0:.1f}s -> {out_png}")

    # Update Tab 4 in Supplementary_Data_S2 (copy to V2_DIR too!)
    src_xlsx = V1_DIR / "Supplementary_Data_S2_All33_SAE_Switches_vs_64_RDKit_BioChem_CORREL.xlsx"
    if src_xlsx.exists():
        wb = load_workbook(str(src_xlsx))
        if "4_Bundled_Switch_Families" in wb.sheetnames:
            del wb["4_Bundled_Switch_Families"]
        ws4 = wb.create_sheet("4_Bundled_Switch_Families")
        ws4["A1"] = "Strictly Within-Layer Bundled Switch Family Group Effects: Best Single Switch vs. Same-Layer Family (|r| >= 0.20, Zero Cross-Layer Mixing, Inside-Fold 5-Fold CV)"
        ws4["A1"].font = Font(name="Calibri", size=12, bold=True, color="000000")
        hdrs = [
            "Concept", "RDKit Feature", "Champion Layer", "Best Single Switch", "In-Layer Switches",
            "Single Own r (OOF)", "In-Layer Bundled r (OOF)", "Delta Own r",
            "Single Own r (Test)", "In-Layer Bundled r (Test)",
            "Single BBB AUROC (OOF)", "In-Layer Bundled BBB AUROC (OOF)", "Delta BBB AUROC", "Bundled BBB AUROC (Test)"
        ]
        ws4.append(hdrs)
        hf = PatternFill("solid", fgColor="1F3864")
        hfont = Font(name="Calibri", size=10, bold=True, color="FFFFFF")
        thin = Side(style="thin", color="BFBFBF")
        bc = Border(left=thin, right=thin, top=thin, bottom=thin)
        for ci in range(1, len(hdrs) + 1):
            c = ws4.cell(2, ci); c.fill = hf; c.font = hfont
            c.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)
        for r in results:
            ws4.append([
                r["display_name"], r["feature"], r["champion_layer"], r["best_single_switch"], r["n_within_layer_switches"],
                r["single_own_r_oof"], r["bundled_own_r_oof"], r["delta_own_r_oof"],
                r["single_own_r_test"], r["bundled_own_r_test"],
                r["single_bbb_auroc_oof"], r["bundled_bbb_auroc_oof"], r["delta_bbb_auroc_oof"], r["bundled_bbb_auroc_test"]
            ])
            rn = ws4.max_row
            for ci in range(1, len(hdrs) + 1):
                c = ws4.cell(rn, ci); c.border = bc
                c.font = Font(name="Calibri", size=10, bold=(ci in (1, 7, 12)), color="000000")
                if ci >= 3:
                    c.alignment = Alignment(horizontal="center")
        for ci, w in enumerate([24, 28, 15, 16, 16, 15, 18, 12, 15, 18, 17, 20, 14, 18], start=1):
            ws4.column_dimensions[get_column_letter(ci)].width = w
        wb.save(str(V2_DIR / "Supplementary_Data_S2_All33_SAE_Switches_vs_64_RDKit_BioChem_CORREL.xlsx"))
        shutil.copy2(V1_DIR / "Supplementary_Data_S1_All33_vs_64_BioChem_Probing_Atlas.xlsx",
                     V2_DIR / "Supplementary_Data_S1_All33_vs_64_BioChem_Probing_Atlas.xlsx")
        print("[OK] Saved updated within-layer Tab 4 Supplementary_Data_S2 + S1 into JCIM_Submission_v2/")


if __name__ == "__main__":
    main()
