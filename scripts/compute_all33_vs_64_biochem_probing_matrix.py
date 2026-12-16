#!/usr/bin/env python3
"""
Computes the COMPLETE 33-Layer (ESM-2 650M) x 64 Biophysical & RDKit Chem18
Descriptor Linear Probing Matrix + Target y (BBB-Crossing AUROC) strictly inside
cluster-disjoint 5-fold Train_CV (n = 557, zero Val_Cal / Test_Holdout exposure!).

Outputs:
  1. results/stageC_all33_vs_64_biochem_probing_matrix.json & .csv
  2. JCIM_Submission_v1/Supplementary_Data_S1_All33_vs_64_BioChem_Probing_Atlas.xlsx
     (Color-highlighted Excel workbook with 3 clean tabs:
      - Tab 1: Executive Summary (Top/Bottom Readability + Peak Layer per Feature)
      - Tab 2: All 33 Layers x 64 BioChem + Target y (Color-Highlighted Heatmap Table)
      - Tab 3: Bhadra et al. (2026) vs. Zero-Leakage Gate A Forensic Comparison)
  3. JCIM_Submission_v1/supplementary_figures/FigS13_All33_vs_64_BioChem_Probing_Heatmap.png
     (and copy to figures/grandma_deciphering_plates/Plate0B_All33_vs_64_BioChem_Probing_Heatmap.png)
"""

import json
import shutil
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import openpyxl
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.utils import get_column_letter
import pandas as pd
from sklearn.linear_model import LogisticRegression, RidgeCV
from sklearn.metrics import r2_score, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import StandardScaler

SCRIPT_DIR = Path(__file__).resolve().parent
ROOT = SCRIPT_DIR.parent
JCIM_DIR = ROOT / "JCIM_Submission_v1"
SFIG_DIR = JCIM_DIR / "supplementary_figures"
PLATES_DIR = ROOT / "figures" / "grandma_deciphering_plates"
SFIG_DIR.mkdir(parents=True, exist_ok=True)
PLATES_DIR.mkdir(parents=True, exist_ok=True)

AA20 = "ACDEFGHIKLMNPQRSTVWY"
BIO44_NAMES = [f"AA_Frac_{a}" for a in AA20] + [
    "Charge_Per_Residue", "Pos_Charge_Frac", "Acidic_DE_Frac", "Abs_Charge_Frac",
    "NTerm_Charge_Density", "CTerm_Charge_Density", "NTerm_CTerm_Charge_Asym",
    "Mean_Hydropathy_KD", "Std_Hydropathy_KD", "NTerm_Hydropathy", "CTerm_Hydropathy",
    "Hydropathy_Asym", "Helical_Amphipathicity_100deg", "Beta_Amphipathicity_160deg",
    "Mean_Bulkiness", "Mean_Polarity", "Mean_Flexibility", "Boman_Index",
    "Aliphatic_Index_Norm", "Isoelectric_Point_pI_Norm", "Aromatic_FWY_Frac",
    "Arg_Trp_Anchor_Frac", "Cys_ge2_Disulfide_Flag", "Shannon_Entropy_Norm",
]
BIO2_NAMES = ["Peptide_Length_Ext", "Molecular_Weight_kDa_Ext"]
CHEM18_NAMES = [
    "RDKit_MW_per_HeavyAtom", "RDKit_LogP_per_HeavyAtom", "RDKit_TPSA_per_HeavyAtom",
    "RDKit_HBD_per_HeavyAtom", "RDKit_HBA_per_HeavyAtom", "RDKit_RotBonds_per_HeavyAtom",
    "RDKit_Rings_per_HeavyAtom", "RDKit_AromRings_per_HeavyAtom", "RDKit_FractionCSP3",
    "RDKit_LabuteASA_per_HeavyAtom", "RDKit_Guanidinium_per_Res", "RDKit_Amide_per_Res",
    "RDKit_Carboxyl_per_Res", "RDKit_Thiol_per_Res", "RDKit_MolWt_kDa_Ext",
    "RDKit_HeavyAtoms_div100_Ext", "RDKit_TPSA_div100_Ext", "RDKit_LabuteASA_div100_Ext",
]
ALL64_NAMES = BIO44_NAMES + BIO2_NAMES + CHEM18_NAMES
ALL64_CATS = (["Bio44 (AA Frac)"] * 20) + (["Bio44 (Biophysics)"] * 24) + (["Bio2 (Extensive)"] * 2) + (["RDKit Chem18"] * 18)
assert len(ALL64_NAMES) == 64


def score_color_hex(val: float) -> str:
    if val >= 0.90:
        return "BBF7D0"  # crisp emerald green
    if val >= 0.80:
        return "DCFCE7"  # light green
    if val >= 0.65:
        return "FEF9C3"  # soft warm yellow
    if val >= 0.45:
        return "FFEDD5"  # soft orange
    return "FEE2E2"      # soft coral red


def main():
    t0 = time.time()
    npz = np.load(ROOT / "data/feature_cache/stageB_features_all33.npz", allow_pickle=True)
    parts = [str(p) for p in npz["partition"]]
    tr_mask = np.array([p == "train_cv" for p in parts])
    assert int(tr_mask.sum()) == 557

    X_all33 = npz["esm_mean_all33"][tr_mask].astype(np.float64)  # (557, 33, 1280)
    y_bbb = npz["label"][tr_mask].astype(int)
    cids = npz["cluster_id"][tr_mask].astype(int)
    Y64 = np.hstack([
        npz["bio44_intensive"][tr_mask].astype(np.float64),
        npz["bio2_extensive"][tr_mask].astype(np.float64),
        npz["chem18"][tr_mask].astype(np.float64),
    ])  # (557, 64)
    assert Y64.shape == (557, 64)

    # Exact cluster-disjoint 5-fold CV strictly inside Train_CV (zero Test/Val peeking)
    sgkf = StratifiedGroupKFold(n_splits=5)
    folds = list(sgkf.split(np.zeros(557), y_bbb, groups=cids))
    alphas = np.logspace(-1, 4, 12)

    # Pre-load exact audited Stage C L1-L33 BBB OOF linear AUROC AND locked Test Linear & SAE AUROC for parity
    sc = json.loads((ROOT / "results/stageC_all33_p1_to_p7_results.json").read_text(encoding="utf-8"))
    bbb_oof_by_layer = {int(r["layer"]): float(r["oof_auroc_linear"]) for r in sc["layer_overview_all33"]}
    bbb_test_lin_by_layer = {int(r["layer"]): float(r["test_auroc_linear"]) for r in sc["layer_overview_all33"]}
    bbb_test_sae_by_layer = {int(r["layer"]): float(r["test_auroc_sae"]) for r in sc["layer_overview_all33"]}

    cys_col_idx = ALL64_NAMES.index("Cys_ge2_Disulfide_Flag")
    mat_r2 = np.zeros((33, 64), dtype=np.float64)
    mat_r = np.zeros((33, 64), dtype=np.float64)
    bbb_vec = np.zeros(33, dtype=np.float64)
    bbb_test_lin_vec = np.array([bbb_test_lin_by_layer[l] for l in range(1, 34)], dtype=np.float64)
    bbb_test_sae_vec = np.array([bbb_test_sae_by_layer[l] for l in range(1, 34)], dtype=np.float64)

    print("Running leak-free 5-fold cluster-disjoint RidgeCV across 33 layers x 64 BioChem/RDKit descriptors...")
    for li in range(33):
        lnum = li + 1
        bbb_vec[li] = bbb_oof_by_layer[lnum]
        X_l = X_all33[:, li, :]  # (557, 1280)
        oof_preds = np.zeros((557, 64), dtype=np.float64)
        cys_oof_prob = np.zeros(557, dtype=np.float64)

        for tr_i, va_i in folds:
            scaler = StandardScaler()
            Xtr = scaler.fit_transform(X_l[tr_i])
            Xva = scaler.transform(X_l[va_i])
            # Multi-output RidgeCV fits all 64 targets simultaneously in one SVD!
            rc = RidgeCV(alphas=alphas, alpha_per_target=True)
            rc.fit(Xtr, Y64[tr_i])
            oof_preds[va_i] = rc.predict(Xva)
            # Binary Logistic Regression AUROC for Cys>=2 Disulfide Flag
            lr_c = LogisticRegression(C=0.1, max_iter=500)
            lr_c.fit(Xtr, Y64[tr_i, cys_col_idx].astype(int))
            cys_oof_prob[va_i] = lr_c.predict_proba(Xva)[:, 1]

        for j in range(64):
            yj = Y64[:, j]
            pj = oof_preds[:, j]
            if j == cys_col_idx:
                mat_r2[li, j] = float(roc_auc_score(yj.astype(int), cys_oof_prob))
            else:
                mat_r2[li, j] = float(r2_score(yj, pj))
            mat_r[li, j] = float(np.corrcoef(yj, pj)[0, 1]) if np.std(pj) > 1e-9 else 0.0

    # Save CSV + JSON
    cols = ["Layer", "Target_y_BBB_OOF_AUROC"] + ALL64_NAMES
    rows_csv = []
    for li in range(33):
        rows_csv.append([f"L{li+1}", round(bbb_vec[li], 4)] + [round(mat_r2[li, j], 4) for j in range(64)])
    df_out = pd.DataFrame(rows_csv, columns=cols)
    csv_path = ROOT / "results" / "stageC_all33_vs_64_biochem_probing_matrix.csv"
    df_out.to_csv(csv_path, index=False)

    # Summary stats per descriptor
    summary_rows = []
    for j, name in enumerate(ALL64_NAMES):
        col = mat_r2[:, j]
        pk_i = int(np.argmax(col))
        summary_rows.append({
            "feature": name,
            "category": ALL64_CATS[j],
            "metric_type": "5-Fold OOF AUROC" if j == cys_col_idx else "5-Fold OOF R^2",
            "peak_layer": f"L{pk_i+1}",
            "peak_score": round(float(col[pk_i]), 4),
            "peak_pearson_r": round(float(mat_r[pk_i, j]), 4),
            "l1_score": round(float(col[0]), 4),
            "l7_score": round(float(col[6]), 4),
            "l28_score": round(float(col[27]), 4),
            "l33_final_score": round(float(col[32]), 4),
            "final_minus_peak": round(float(col[32] - col[pk_i]), 4),
        })

    json_path = ROOT / "results" / "stageC_all33_vs_64_biochem_probing_matrix.json"
    json_path.write_text(json.dumps({
        "n_train_cv": 557,
        "cv_protocol": "5-fold cluster-disjoint StratifiedGroupKFold (zero Val_Cal/Test exposure)",
        "elapsed_sec": round(time.time() - t0, 2),
        "target_y_bbb_peak_layer": f"L{int(np.argmax(bbb_vec))+1}",
        "target_y_bbb_peak_auroc": round(float(np.max(bbb_vec)), 4),
        "feature_summary": summary_rows,
    }, indent=2), encoding="utf-8")
    print(f"[OK] Saved {csv_path.name} and {json_path.name} in {time.time()-t0:.1f}s")

    # =========================================================================
    # Build Color-Highlighted Supplementary Excel Workbook
    # =========================================================================
    wb = openpyxl.Workbook()
    thin = Side(border_style="thin", color="CBD5E1")
    med_blk = Side(border_style="medium", color="000000")
    border_cell = Border(left=thin, right=thin, top=thin, bottom=thin)
    border_hdr = Border(left=thin, right=thin, top=med_blk, bottom=med_blk)
    hdr_fill = PatternFill("solid", fgColor="1E293B")
    hdr_font = Font(name="Calibri", size=10, bold=True, color="FFFFFF")
    body_font = Font(name="Calibri", size=10, color="000000")
    bold_font = Font(name="Calibri", size=10, bold=True, color="000000")

    # Tab 1: Executive Summary (Ranked by Peak Score)
    ws1 = wb.active
    ws1.title = "1_Feature_Peak_Summary"
    ws1.freeze_panes = "A4"
    ws1.merge_cells("A1:K1")
    ws1["A1"] = "BrainShuttle Expanded Pure-BBB (N = 744; Train_CV = 557): Complete 33-Layer ESM-2 650M vs. 64 BioChem/RDKit + Target y Probing Atlas"
    ws1["A1"].font = Font(name="Calibri", size=13, bold=True, color="000000")
    ws1.merge_cells("A2:K2")
    ws1["A2"] = "Color Legend: Emerald >= 0.90 | Light Green 0.80-0.89 | Yellow 0.65-0.79 | Orange 0.45-0.64 | Coral < 0.45 (5-Fold Cluster-Disjoint RidgeCV OOF R^2; AUROC for binary Target y & Cys>=2)"
    ws1["A2"].font = Font(name="Calibri", size=9.5, italic=True, color="000000")

    s1_hdrs = ["Feature / Target Name", "Category", "Metric Type", "Peak Layer", "Peak Score", "Peak Pearson r", "L1 Score", "L7 (Early Peak)", "L28 (Deep Peak)", "L33 (Final [MASK])", "L33 - Peak Drop"]
    ws1.append(s1_hdrs)
    for ci in range(1, len(s1_hdrs) + 1):
        c = ws1.cell(3, ci)
        c.fill = hdr_fill
        c.font = hdr_font
        c.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)
        c.border = border_hdr

    # First 3 rows: Target y BBB-Crossing (Train_CV OOF Linear, Locked Test Linear, Locked Test Top-K SAE)
    pk_bbb = int(np.argmax(bbb_vec))
    pk_tlin = int(np.argmax(bbb_test_lin_vec))
    pk_tsae = int(np.argmax(bbb_test_sae_vec))
    target_rows_s1 = [
        ("Target y: BBB-Crossing (Train_CV 5-Fold OOF)", "Primary Lab Target", "OOF Linear AUROC", pk_bbb, bbb_vec, "DBEAFE"),
        ("Target y: BBB-Crossing (Locked Test Linear, n=130)", "Primary Lab Target", "Test Linear AUROC", pk_tlin, bbb_test_lin_vec, "E0E7FF"),
        ("Target y: BBB-Crossing (Locked Test Top-K SAE, n=130)", "Primary Lab Target", "Test SAE AUROC", pk_tsae, bbb_test_sae_vec, "EDE9FE"),
    ]
    for t_name, t_cat, t_met, pk_idx, vec, fill_hex in target_rows_s1:
        ws1.append([
            t_name, t_cat, t_met,
            f"L{pk_idx+1}", round(float(vec[pk_idx]), 4), "—",
            round(float(vec[0]), 4), round(float(vec[6]), 4), round(float(vec[27]), 4),
            round(float(vec[32]), 4), round(float(vec[32] - vec[pk_idx]), 4),
        ])
        rn = ws1.max_row
        for ci in range(1, len(s1_hdrs) + 1):
            c = ws1.cell(rn, ci)
            c.fill = PatternFill("solid", fgColor=fill_hex)
            c.font = bold_font
            c.border = border_cell
            c.alignment = Alignment(horizontal="left" if ci <= 2 else "center", vertical="center")

    for sr in sorted(summary_rows, key=lambda x: x["peak_score"], reverse=True):
        ws1.append([
            sr["feature"], sr["category"], sr["metric_type"], sr["peak_layer"], sr["peak_score"],
            sr["peak_pearson_r"], sr["l1_score"], sr["l7_score"], sr["l28_score"], sr["l33_final_score"],
            sr["final_minus_peak"],
        ])
        rn = ws1.max_row
        for ci in range(1, len(s1_hdrs) + 1):
            c = ws1.cell(rn, ci)
            c.font = bold_font if ci in (1, 5) else body_font
            c.border = border_cell
            c.alignment = Alignment(horizontal="left" if ci <= 2 else "center", vertical="center")
            if ci in (5, 7, 8, 9, 10) and isinstance(c.value, (int, float)):
                c.fill = PatternFill("solid", fgColor=score_color_hex(float(c.value)))

    widths1 = [32, 20, 18, 12, 12, 14, 12, 14, 14, 16, 15]
    for ci, w in enumerate(widths1, start=1):
        ws1.column_dimensions[get_column_letter(ci)].width = w

    # Tab 2: Full 33 Layers x 65 Columns Color-Highlighted Matrix (Features as Rows, L1..L33 as Columns for easy reading!)
    ws2 = wb.create_sheet("2_Full_65x33_Heatmap_Matrix")
    ws2.freeze_panes = "D4"
    ws2.merge_cells("A1:AJ1")
    ws2["A1"] = "Complete 65 Targets (Target y + 44 Bio44 + 2 Bio2 + 18 RDKit Chem18) x All 33 Layers of Frozen ESM-2 650M (Train_CV 5-Fold OOF)"
    ws2["A1"].font = Font(name="Calibri", size=12.5, bold=True, color="000000")
    ws2.merge_cells("A2:AJ2")
    ws2["A2"] = "Each cell shows 5-Fold Cluster-Disjoint OOF R^2 (or OOF AUROC for Target y and Cys>=2 Flag) from 1,280-d ESM-2 embeddings at Layer L1..L33."
    ws2["A2"].font = Font(name="Calibri", size=9.5, italic=True, color="000000")

    hdr2 = ["Feature / Target", "Category", "Peak (Val)"] + [f"L{l}" for l in range(1, 34)]
    ws2.append(hdr2)
    for ci in range(1, len(hdr2) + 1):
        c = ws2.cell(3, ci)
        c.fill = hdr_fill
        c.font = hdr_font
        c.alignment = Alignment(horizontal="center", vertical="center")
        c.border = border_hdr

    # Rows 4-6: Target y BBB (Train_CV OOF + Locked Test Linear + Locked Test Top-K SAE)
    for t_lbl, t_cat, pk_idx, vec, fill_hex in [
        ("Target y: BBB-Crossing (Train_CV OOF AUROC)", "Primary Target (Val)", pk_bbb, bbb_vec, "DBEAFE"),
        ("Target y: BBB-Crossing (Locked Test Linear AUROC)", "Primary Target (Test)", pk_tlin, bbb_test_lin_vec, "E0E7FF"),
        ("Target y: BBB-Crossing (Locked Test SAE AUROC)", "Primary Target (Test)", pk_tsae, bbb_test_sae_vec, "EDE9FE"),
    ]:
        ws2.append([t_lbl, t_cat, f"L{pk_idx+1} ({vec[pk_idx]:.3f})"] + [round(float(v), 3) for v in vec])
        rn = ws2.max_row
        for ci in range(1, len(hdr2) + 1):
            c = ws2.cell(rn, ci)
            c.border = border_cell
            c.font = bold_font if ci <= 3 or ci == pk_idx + 4 else body_font
            c.alignment = Alignment(horizontal="left" if ci <= 2 else "center")
            if ci >= 4:
                c.fill = PatternFill("solid", fgColor=score_color_hex(float(c.value)))
            else:
                c.fill = PatternFill("solid", fgColor=fill_hex)

    for j, name in enumerate(ALL64_NAMES):
        col = mat_r2[:, j]
        pk = int(np.argmax(col))
        ws2.append([name, ALL64_CATS[j], f"L{pk+1} ({col[pk]:.3f})"] + [round(float(v), 3) for v in col])
        rn = ws2.max_row
        for ci in range(1, len(hdr2) + 1):
            c = ws2.cell(rn, ci)
            c.border = border_cell
            c.font = bold_font if (ci == 1 or ci == pk + 4) else body_font
            c.alignment = Alignment(horizontal="left" if ci <= 2 else "center")
            if ci >= 4:
                c.fill = PatternFill("solid", fgColor=score_color_hex(float(c.value)))

    ws2.column_dimensions["A"].width = 32
    ws2.column_dimensions["B"].width = 19
    ws2.column_dimensions["C"].width = 14
    for ci in range(4, 37):
        ws2.column_dimensions[get_column_letter(ci)].width = 7.2

    # Tab 3: Bhadra et al. (2026) vs. Zero-Leakage Gate A Comparison
    ws3 = wb.create_sheet("3_Bhadra2026_vs_Folder11")
    sd_cmp = json.loads((ROOT / "results/sciencedirect_vs_gateA_forensic_comparison.json").read_text(encoding="utf-8"))
    ws3["A1"] = "Forensic Comparison: Sathiyajith, Gopi Mohan & Bhadra (2026) BrainShuttle-ESM vs. Zero-Leakage Expanded Pure-BBB (Folder 11)"
    ws3["A1"].font = Font(name="Calibri", size=12.5, bold=True, color="000000")
    ws3.append(["Audit Dimension / Benchmark", "Bhadra et al. (2026) Original", "Folder 11 Zero-Leakage (N = 744)", "Key Scientific Finding"])
    for ci in range(1, 5):
        c = ws3.cell(2, ci)
        c.fill = hdr_fill
        c.font = hdr_font
        c.border = border_hdr
    b_rows = [
        ("Repository & Paper", "Sathiyajith, Gopi Mohan & Bhadra (2026), Comp. Biol. Chem. 123, 109049 | GitHub: https://github.com/Bhadra-lab/B3PPs | HF: Bhadralab/B3PPs_Predict", "Isolated Folder 11: BrainShuttle_Research/11_Expanded_PureBBB_5to30_Protocol/ (JCIM Submission v1)", "100% open-source, audited, and SHA-256 locked"),
        ("Backbone & Predictive Features", "Fine-tuned ESM-2 8M (6 layers, 320-d) on raw 5-20 aa strings across 5 sequential negative shards. ZERO explicit Bio44 or RDKit descriptors used for prediction!", "64 explicit descriptors (44 Bio44 intensive + 2 Bio2 extensive + 18 RDKit Chem18) + ECFP2048 + 2D EdgeMPNN + 3 orthogonal pLMs (ESM-2 650M, ProtT5-XL, ESM-C 600M) + Soft APD3 + All-33 Top-K SAEs (100% Pure-BBB)", "Folder 11 adds 64 explicit biophysical/RDKit descriptors, 3-pLM consensus, and All-33 Top-K SAEs"),
        ("Interpretability Method", "Qualitative post-hoc self-attention map inspection (amphipathicity, hydrophobicity, rotamers)", "All-33-layer Top-K SAEs (1,280 -> 4,096, K=32), 64x33 probing matrix, 135,168-switch =CORREL() & bundled family atlas, P1-P7 causal patching (L30H4 4.08x), 47.2x Gram-Schmidt ortho", "Moves from qualitative attention maps to matched-control causal verification"),
        ("Test Homology Overlap (>=50% ID)", "60.0% (72/120 test_data); 44.7% (93/208 Ind_test)", "0.0% (0/130; max cross-split ID 45.45%)", "Legacy test split was heavily homology-leaked"),
        ("Exact 100% Substring Overlap", "15.0% (18/120 test_data); 12.0% (25/208 Ind_test)", "0.0% (0 shared non-homopolymer 5-mers)", "Zero subsequence memorization in Folder 11"),
        ("Length-Only Shortcut AUROC", "0.6193 (test_data); 0.6354 (Ind_test)", "0.4091 (below chance; Cliff's delta = -0.040)", "Length shortcut completely eliminated"),
        ("Performance on Unfamiliar Low-ID Scaffolds", "Reported 0.88 AUROC / 0.83 F1 on leaky test_data; ESM-2 L33 drops from 0.9032 (familiar) -> 0.6968 (<45% ID Ind_test)", "Zero-pLM Bio44+Chem18 (62 feats) = 0.7495 (F1 0.6612) | M9 Multi-Station = 0.7601 (#1 F1 0.6667, #1 MCC 0.4778) | B4 Tri-pLM = 0.7613 (#1 <40% ID 0.7286, #1 AUPRC 0.7301) | M11 Grand = 0.7645", "Pure-BBB zero-pLM 62-feature and 3-pLM models beat L33 on novel scaffolds"),
        ("Wet-Lab Triage & Uncertainty", "Balanced F1 cutoff only; no conformal sets or low-FP optimization", "Precision-First cuts FP from 12-15 -> 0-3/78 (ProtT5 Prec90 = 100.0% PPV, 9 TP / 0 FP) + exact Val_Cal split/Mondrian conformal + Blind ProtT5 De Novo Top-24", "Directly actionable for SPPS synthesis budgets"),
    ]
    for br in b_rows:
        ws3.append(list(br))
        rn = ws3.max_row
        for ci in range(1, 5):
            c = ws3.cell(rn, ci)
            c.font = bold_font if ci == 1 else body_font
            c.border = border_cell
            c.alignment = Alignment(vertical="center", wrap_text=True)
    for ci, w in enumerate([34, 42, 46, 44], start=1):
        ws3.column_dimensions[get_column_letter(ci)].width = w

    xlsx_path = JCIM_DIR / "Supplementary_Data_S1_All33_vs_64_BioChem_Probing_Atlas.xlsx"
    try:
        wb.save(str(xlsx_path))
        print(f"[OK] Saved color-highlighted Excel workbook: {xlsx_path} ({xlsx_path.stat().st_size:,} bytes)")
    except PermissionError:
        alt_xlsx = JCIM_DIR / "Supplementary_Data_S1_All33_vs_64_BioChem_Probing_Atlas_updated.xlsx"
        wb.save(str(alt_xlsx))
        print(f"[WARN] {xlsx_path.name} locked (open in Excel); saved to {alt_xlsx.name}")

    # =========================================================================
    # Render 300-DPI Pitch-Black Overview Heatmap (Top 28 Non-AA BioChem + RDKit + Target y)
    # =========================================================================
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "axes.edgecolor": "#000000", "axes.labelcolor": "#000000",
        "xtick.color": "#000000", "ytick.color": "#000000", "text.color": "#000000",
        "figure.facecolor": "#FFFFFF", "axes.facecolor": "#FFFFFF",
    })
    # Show Target y + all 24 Bio44 Biophysics + 2 Bio2 + 18 RDKit Chem18 = 45 rows x 33 layers!
    sel_idx = list(range(20, 64))
    heat_data = np.vstack([bbb_vec[None, :], mat_r2[:, sel_idx].T])  # (45, 33)
    row_labels = ["Target y: BBB-Crossing (AUROC)"] + [ALL64_NAMES[j].replace("_", " ") for j in sel_idx]

    fig, ax = plt.subplots(figsize=(12.0, 10.5), dpi=300)
    im = ax.imshow(heat_data, aspect="auto", cmap="viridis", vmin=0.35, vmax=1.00, interpolation="nearest")
    ax.set_xticks(np.arange(0, 33, 2))
    ax.set_xticklabels([f"L{l}" for l in range(1, 34, 2)], fontsize=8.5, fontweight="bold")
    ax.set_yticks(np.arange(len(row_labels)))
    ax.set_yticklabels(row_labels, fontsize=7.6, fontweight="bold")
    ax.set_xlabel("Frozen ESM-2 650M Transformer Layer (L1 to L33; 1,280-d Residue Mean-Pool)", fontsize=10.0, fontweight="bold")
    ax.set_title("All-33-Layer ESM-2 650M Linear Probing Atlas: Target y (BBB AUROC)\n+ 26 Biophysical & 18 RDKit Chem18 Descriptors (Train_CV 5-Fold OOF)",
                 fontsize=10.5, fontweight="bold", pad=10)
    # Highlight dividing lines between Target y, Bio44 Biophysics, Bio2, and RDKit Chem18
    ax.axhline(0.5, color="#FFFFFF", lw=1.8)
    ax.axhline(24.5, color="#FFFFFF", lw=1.2, ls="--")
    ax.axhline(26.5, color="#FFFFFF", lw=1.8)
    cbar = fig.colorbar(im, ax=ax, fraction=0.024, pad=0.02, extend="min")
    cbar.set_label("5-Fold Cluster-Disjoint OOF R^2 (AUROC for Target y & Cys>=2)", fontsize=9.0, fontweight="bold")
    cbar.ax.tick_params(labelsize=8.5, colors="#000000")

    plt.tight_layout()
    sfig13 = SFIG_DIR / "FigS13_All33_vs_64_BioChem_Probing_Heatmap.png"
    fig.savefig(sfig13, dpi=300, facecolor="#FFFFFF")
    shutil.copy2(sfig13, PLATES_DIR / "Plate0B_All33_vs_64_BioChem_Probing_Heatmap.png")
    plt.close(fig)
    print(f"[OK] Saved Heatmap Figure S13 / Plate 0B: {sfig13}")

    # Print quick top/bottom summary for RDKit Chem18 vs Bio44
    rd_rows = [r for r in summary_rows if r["category"] == "RDKit Chem18"]
    rd_rows.sort(key=lambda x: x["peak_score"], reverse=True)
    print("Top 5 RDKit Chem18 linearly encoded by ESM-2:")
    for r in rd_rows[:5]:
        print(f"  {r['feature']:32s}: peak {r['peak_layer']} R^2={r['peak_score']:.4f} (L33={r['l33_final_score']:.4f})")
    print("Bottom 5 RDKit Chem18:")
    for r in rd_rows[-5:]:
        print(f"  {r['feature']:32s}: peak {r['peak_layer']} R^2={r['peak_score']:.4f} (L33={r['l33_final_score']:.4f})")


if __name__ == "__main__":
    main()
