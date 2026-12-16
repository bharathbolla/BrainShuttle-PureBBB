#!/usr/bin/env python3
"""
Exact CycPep-Style Plain Excel =CORREL() Audit for ALL 135,168 Top-K SAE Switches
(33 ESM-2 650M Layers x 4,096 Switches) vs. ALL 64 Descriptors
(44 Bio44_Intensive + 2 Bio2_Extensive + 18 RDKit Chem18) + Target y (BBB).

Uses ONLY persisted Train_CV-only Top-K SAE weights (`stageC_all33_sae_bundle.pt`)
and Stage B cached features (`stageB_features_all33.npz`). Zero retraining, zero leakage.
Exports color-highlighted Excel workbook:
  JCIM_Submission_v1/Supplementary_Data_S2_All33_SAE_Switches_vs_64_RDKit_BioChem_CORREL.xlsx
and JSON/CSV summary inside results/.
"""

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from openpyxl import Workbook
from openpyxl.formatting.rule import ColorScaleRule
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.utils import get_column_letter
from scipy.stats import mannwhitneyu

ROOT = Path(__file__).resolve().parent.parent
JCIM_DIR = ROOT / "JCIM_Submission_v1"
RES_DIR = ROOT / "results"

AA20_FULL = [
    ("A", "Alanine (A) fraction"),
    ("C", "Cysteine (C) fraction"),
    ("D", "Aspartic acid (D) fraction"),
    ("E", "Glutamic acid (E) fraction"),
    ("F", "Phenylalanine (F) fraction"),
    ("G", "Glycine (G) fraction"),
    ("H", "Histidine (H) fraction"),
    ("I", "Isoleucine (I) fraction"),
    ("K", "Lysine (K) fraction"),
    ("L", "Leucine (L) fraction"),
    ("M", "Methionine (M) fraction"),
    ("N", "Asparagine (N) fraction"),
    ("P", "Proline (P) fraction"),
    ("Q", "Glutamine (Q) fraction"),
    ("R", "Arginine (R) fraction"),
    ("S", "Serine (S) fraction"),
    ("T", "Threonine (T) fraction"),
    ("V", "Valine (V) fraction"),
    ("W", "Tryptophan (W) fraction"),
    ("Y", "Tyrosine (Y) fraction"),
]

BIO24_META = [
    ("Charge_Per_Residue", "Net charge at pH 7.4 divided by peptide length"),
    ("Pos_Charge_Frac", "Fraction of basic K/R (+ 0.1*H) residues"),
    ("Acidic_DE_Frac", "Fraction of negatively charged Asp (D) + Glu (E) residues"),
    ("Abs_Charge_Frac", "Total charged residue density (|net charge| / length)"),
    ("NTerm_Charge_Density", "Net charge density of N-terminal half"),
    ("CTerm_Charge_Density", "Net charge density of C-terminal half"),
    ("NTerm_CTerm_Charge_Asym", "N-terminal minus C-terminal charge asymmetry"),
    ("Mean_Hydropathy_KD", "Mean Kyte-Doolittle hydropathy across sequence"),
    ("Std_Hydropathy_KD", "Standard deviation of Kyte-Doolittle hydropathy"),
    ("NTerm_Hydropathy", "Mean Kyte-Doolittle hydropathy of N-terminal half"),
    ("CTerm_Hydropathy", "Mean Kyte-Doolittle hydropathy of C-terminal half"),
    ("Hydropathy_Asym", "N-terminal minus C-terminal hydropathy asymmetry"),
    ("Helical_Amphipathicity_100deg", "Eisenberg alpha-helical hydrophobic moment (100 deg)"),
    ("Beta_Amphipathicity_160deg", "Beta-strand hydrophobic moment (160 deg)"),
    ("Mean_Bulkiness", "Mean Zimmerman residue side-chain bulkiness"),
    ("Mean_Polarity", "Mean Grantham residue polarity"),
    ("Mean_Flexibility", "Mean Bhaskaran-Ponnuswamy backbone flexibility"),
    ("Boman_Index", "Boman protein-binding potential free energy index"),
    ("Aliphatic_Index_Norm", "Normalized aliphatic side-chain volume index (A/V/I/L)"),
    ("Isoelectric_Point_pI_Norm", "Normalized estimated isoelectric point (pI / 14)"),
    ("Aromatic_FWY_Frac", "Fraction of aromatic Phe/Trp/Tyr (F/W/Y) residues"),
    ("Arg_Trp_Anchor_Frac", "Combined Arg + Trp membrane-anchor fraction"),
    ("Cys_ge2_Disulfide_Flag", "Binary flag: >= 2 cysteines (disulfide loop capability)"),
    ("Shannon_Entropy_Norm", "Normalized Shannon amino-acid sequence entropy"),
]

BIO2_META = [
    ("Peptide_Length_Ext", "Total canonical sequence length (5 to 30 amino acids)"),
    ("Molecular_Weight_kDa_Ext", "Peptide molecular weight in kDa"),
]

CHEM18_META = [
    ("RDKit_MW_per_HeavyAtom", "RDKit ExactMolWt divided by heavy-atom count"),
    ("RDKit_LogP_per_HeavyAtom", "RDKit Wildman-Crippen MolLogP per heavy atom"),
    ("RDKit_TPSA_per_HeavyAtom", "RDKit Topological Polar Surface Area per heavy atom"),
    ("RDKit_HBD_per_HeavyAtom", "RDKit H-bond donors (Lipinski) per heavy atom"),
    ("RDKit_HBA_per_HeavyAtom", "RDKit H-bond acceptors (Lipinski) per heavy atom"),
    ("RDKit_RotBonds_per_HeavyAtom", "RDKit rotatable bonds per heavy atom"),
    ("RDKit_Rings_per_HeavyAtom", "RDKit total rings per heavy atom"),
    ("RDKit_AromRings_per_HeavyAtom", "RDKit aromatic rings per heavy atom"),
    ("RDKit_FractionCSP3", "RDKit fraction of sp3-hybridized carbons"),
    ("RDKit_LabuteASA_per_HeavyAtom", "RDKit Labute accessible surface area per heavy atom"),
    ("RDKit_Guanidinium_per_Res", "RDKit SMARTS guanidinium (Arg) count per residue"),
    ("RDKit_Amide_per_Res", "RDKit SMARTS amide group count per residue"),
    ("RDKit_Carboxyl_per_Res", "RDKit SMARTS carboxyl (Asp/Glu) count per residue"),
    ("RDKit_Thiol_per_Res", "RDKit SMARTS thiol (Cys) count per residue"),
    ("RDKit_MolWt_kDa_Ext", "RDKit total molecular weight (kDa)"),
    ("RDKit_HeavyAtoms_div100_Ext", "RDKit total heavy atoms / 100"),
    ("RDKit_TPSA_div100_Ext", "RDKit total TPSA / 100 (A^2)"),
    ("RDKit_LabuteASA_div100_Ext", "RDKit total Labute ASA / 100 (A^2)"),
]

ALL_META = (
    [(f"AA_Frac_{aa}", "Bio44: 20 AA Fracs", desc) for aa, desc in AA20_FULL]
    + [(nm, "Bio44: 24 Biophysics", desc) for nm, desc in BIO24_META]
    + [(nm, "Bio2: Extensive Size", desc) for nm, desc in BIO2_META]
    + [(nm, "RDKit Chem18", desc) for nm, desc in CHEM18_META]
    + [("Target_y_BBB_Label", "Target y (BBB)", "Binary BBB-crossing ground-truth label (1=BBB+, 0=BBB-)")]
)


def encode_topk_sae(X: np.ndarray, entry: dict, k: int = 32) -> np.ndarray:
    sd = entry["state_dict"]
    mu = np.asarray(entry["mu"], dtype=np.float32)
    std = np.asarray(entry["sd"], dtype=np.float32)
    b_pre = sd["b_pre"].cpu().numpy().astype(np.float32)
    W_enc = sd["enc.weight"].cpu().numpy().astype(np.float32)  # (4096, 1280)
    b_enc = sd["enc.bias"].cpu().numpy().astype(np.float32)    # (4096,)

    x_std = (X.astype(np.float32) - mu) / (std + 1e-8)
    x_c = x_std - b_pre
    pre = x_c @ W_enc.T + b_enc
    act = np.maximum(pre, 0.0)
    # Exact Top-K mask per row
    if k < act.shape[1]:
        idx = np.argpartition(act, -k, axis=1)[:, -k:]
        Z = np.zeros_like(act)
        rows = np.arange(act.shape[0])[:, None]
        Z[rows, idx] = act[rows, idx]
    else:
        Z = act
    return Z


def fast_correl_matrix(Z: np.ndarray, Y: np.ndarray) -> np.ndarray:
    """Exact Pearson r =CORREL() between every column of Z (N, D) and every column of Y (N, M). Returns (D, M)."""
    Zc = Z - Z.mean(axis=0, keepdims=True)
    Yc = Y - Y.mean(axis=0, keepdims=True)
    zn = np.sqrt((Zc * Zc).sum(axis=0, keepdims=True))  # (1, D)
    yn = np.sqrt((Yc * Yc).sum(axis=0, keepdims=True))  # (1, M)
    denom = zn.T @ yn  # (D, M)
    num = Zc.T @ Yc    # (D, M)
    with np.errstate(divide="ignore", invalid="ignore"):
        R = np.where(denom > 1e-12, num / denom, 0.0)
    return R


def main():
    t0 = time.time()
    print("Loading Stage B feature cache & persisted all-33 Top-K SAE bundle (135,168 switches)...")
    npz = np.load(ROOT / "data" / "feature_cache" / "stageB_features_all33.npz", allow_pickle=True)
    bundle = torch.load(ROOT / "checkpoints" / "stageC_sae" / "stageC_all33_sae_bundle.pt",
                        map_location="cpu", weights_only=False)

    splits = np.array([str(s) for s in npz["partition"]])
    tr_m = splits == "train_cv"
    te_m = splits == "test_holdout"
    assert tr_m.sum() == 557 and te_m.sum() == 130

    Y_all = np.hstack([
        npz["bio44_intensive"].astype(np.float64),
        npz["bio2_extensive"].astype(np.float64),
        npz["chem18"].astype(np.float64),
        npz["label"].astype(np.float64)[:, None],
    ])  # (744, 65)
    Y_tr = Y_all[tr_m]
    Y_te = Y_all[te_m]
    assert Y_all.shape[1] == len(ALL_META) == 65

    # Track per-layer best switch for each of 65 targets
    best_r_layer = np.zeros((65, 33), dtype=np.float64)
    best_signed_r_layer = np.zeros((65, 33), dtype=np.float64)
    best_sw_layer = np.zeros((65, 33), dtype=np.int32)
    best_r_test_layer = np.zeros((65, 33), dtype=np.float64)

    # Also track global champion switch across all 33 layers x 4,096 switches
    global_best = [None] * 65

    X_esm_all = npz["esm_mean_all33"]  # (744, 33, 1280)
    for l_idx in range(33):
        lk = f"L{l_idx + 1}"
        entry = bundle[lk]
        k_top = int(entry.get("k_top", 32))
        X_l = X_esm_all[:, l_idx, :]
        Z_tr = encode_topk_sae(X_l[tr_m], entry, k=k_top)  # (557, 4096)
        Z_te = encode_topk_sae(X_l[te_m], entry, k=k_top)  # (130, 4096)

        R_tr = fast_correl_matrix(Z_tr, Y_tr)  # (4096, 65)
        abs_R = np.abs(R_tr)
        top_sw = np.argmax(abs_R, axis=0)      # (65,)

        for j in range(65):
            sw = int(top_sw[j])
            r_tr_val = float(R_tr[sw, j])
            # Evaluate exact unseen Test r for this Train_CV-selected switch
            z_t = Z_te[:, sw]
            y_t = Y_te[:, j]
            if np.std(z_t) > 1e-12 and np.std(y_t) > 1e-12:
                r_te_val = float(np.corrcoef(z_t, y_t)[0, 1])
            else:
                r_te_val = 0.0

            best_r_layer[j, l_idx] = abs(r_tr_val)
            best_signed_r_layer[j, l_idx] = r_tr_val
            best_sw_layer[j, l_idx] = sw
            best_r_test_layer[j, l_idx] = r_te_val

            if global_best[j] is None or abs(r_tr_val) > abs(global_best[j]["r_train"]):
                # Compute Top-32 vs Zero enrichment on Train_CV
                z_col = Z_tr[:, sw]
                y_col = Y_tr[:, j]
                top_idx = np.argsort(z_col)[-32:]
                zero_mask = z_col <= 1e-9
                top_mean = float(y_col[top_idx].mean())
                zero_mean = float(y_col[zero_mask].mean()) if zero_mask.sum() > 0 else float(y_col.mean())
                try:
                    _, p_mwu = mannwhitneyu(y_col[top_idx], y_col[zero_mask], alternative="two-sided") if zero_mask.sum() >= 3 else (0.0, 1.0)
                except Exception:
                    p_mwu = 1.0
                n_active = int((z_col > 1e-9).sum())
                global_best[j] = {
                    "feature": ALL_META[j][0],
                    "category": ALL_META[j][1],
                    "description": ALL_META[j][2],
                    "best_layer": lk,
                    "switch_id": sw,
                    "r_train": round(r_tr_val, 4),
                    "abs_r_train": round(abs(r_tr_val), 4),
                    "r_test": round(r_te_val, 4),
                    "active_peptides_of_557": n_active,
                    "top32_mean": round(top_mean, 4),
                    "zero_mean": round(zero_mean, 4),
                    "mwu_p": float(p_mwu),
                }

    elapsed = time.time() - t0
    print(f"[OK] Computed exact =CORREL() across 135,168 SAE switches x 65 targets in {elapsed:.1f}s!")

    # Save JSON + CSV
    out_json = {
        "n_layers": 33,
        "switches_per_layer": 4096,
        "total_switches_scanned": 33 * 4096,
        "n_train_cv": 557,
        "n_test_holdout": 130,
        "elapsed_sec": round(elapsed, 2),
        "global_best_switch_per_descriptor": global_best,
    }
    (RES_DIR / "stageC_all33_sae_switches_vs_64_rdkit_correl.json").write_text(
        json.dumps(out_json, indent=2), encoding="utf-8"
    )
    pd.DataFrame(global_best).to_csv(RES_DIR / "stageC_all33_sae_switches_vs_64_rdkit_correl.csv", index=False)

    # Build Color-Highlighted Excel Workbook
    wb = Workbook()
    hdr_fill = PatternFill("solid", fgColor="1F3864")
    hdr_font = Font(name="Calibri", size=10.5, bold=True, color="FFFFFF")
    body_font = Font(name="Calibri", size=10, color="000000")
    bold_font = Font(name="Calibri", size=10, bold=True, color="000000")
    cat_fills = {
        "Target y (BBB)": PatternFill("solid", fgColor="FFE699"),
        "Bio44: 20 AA Fracs": PatternFill("solid", fgColor="E9EDF4"),
        "Bio44: 24 Biophysics": PatternFill("solid", fgColor="E2EFDA"),
        "Bio2: Extensive Size": PatternFill("solid", fgColor="FCE4D6"),
        "RDKit Chem18": PatternFill("solid", fgColor="DDEBF7"),
    }
    thin = Side(style="thin", color="BFBFBF")
    med = Side(style="medium", color="000000")
    b_cell = Border(left=thin, right=thin, top=thin, bottom=thin)
    b_hdr = Border(left=thin, right=thin, top=med, bottom=med)

    # TAB 1: Global Champion SAE Switch for EVERY ONE of the 64 Descriptors + Target y
    ws1 = wb.active
    ws1.title = "1_Best_SAE_Switch_per_64"
    ws1["A1"] = "All-33-Layer Top-K SAE Switch Naming Atlas (=CORREL() across 135,168 Switches vs. All 64 Bio44/RDKit Chem18 Descriptors + Target y)"
    ws1["A1"].font = Font(name="Calibri", size=12.5, bold=True, color="000000")
    ws1["A2"] = "Exact CycPep-style single-switch =CORREL() scan on Train_CV (n = 557), validated blindly on unseen Test_Holdout (n = 130). Zero LLM labeling."
    ws1["A2"].font = Font(name="Calibri", size=10, italic=True, color="333333")
    headers1 = [
        "Feature Name", "Category", "Plain-English Meaning",
        "Champion Layer", "Champion Switch #", "Train_CV =CORREL() r",
        "|r| (Train)", "Unseen Test r (n=130)", "Active Peptides (/557)",
        "Top-32 Mean", "Zero-Off Mean", "Train MWU p"
    ]
    ws1.append(headers1)
    for ci in range(1, len(headers1) + 1):
        c = ws1.cell(3, ci)
        c.fill = hdr_fill
        c.font = hdr_font
        c.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)
        c.border = b_hdr
    ws1.row_dimensions[3].height = 28

    # Put RDKit Chem18 + Bio44 Biophysics + Target y cleanly (ordered: Target y, RDKit Chem18, Bio44 Biophysics, Bio2, Bio44 20 AA Fracs)
    order_idx = [64] + list(range(46, 64)) + list(range(20, 46)) + list(range(0, 20))
    for j in order_idx:
        g = global_best[j]
        ws1.append([
            g["feature"], g["category"], g["description"],
            g["best_layer"], f"#{g['switch_id']}", g["r_train"],
            g["abs_r_train"], g["r_test"], g["active_peptides_of_557"],
            g["top32_mean"], g["zero_mean"], f"{g['mwu_p']:.2e}"
        ])
        rn = ws1.max_row
        cf = cat_fills.get(g["category"])
        for ci in range(1, len(headers1) + 1):
            cell = ws1.cell(rn, ci)
            cell.font = bold_font if ci in (1, 4, 5, 6) else body_font
            cell.border = b_cell
            if ci in (1, 2, 3) and cf:
                cell.fill = cf
            if ci in (4, 5, 6, 7, 8, 9, 10, 11, 12):
                cell.alignment = Alignment(horizontal="center", vertical="center")
            if ci in (6, 7, 8):
                cell.number_format = "+0.0000;-0.0000;0.0000" if ci != 7 else "0.0000"
    ws1.conditional_formatting.add(
        f"G4:G{ws1.max_row}",
        ColorScaleRule(start_type="num", start_value=0.35, start_color="F8696B",
                       mid_type="num", mid_value=0.65, mid_color="FFEB84",
                       end_type="num", end_value=0.95, end_color="63BE7B")
    )
    ws1.freeze_panes = "D4"
    for ci, w in enumerate([30, 22, 46, 15, 16, 18, 12, 18, 16, 13, 13, 13], start=1):
        ws1.column_dimensions[get_column_letter(ci)].width = w

    # TAB 2: Exact RDKit Chem18 x All 33 Layers (Winning Switch #ID and r at EVERY layer!)
    ws2 = wb.create_sheet("2_RDKit18_x_All33_Switches")
    ws2["A1"] = "All 18 RDKit Chem18 Descriptors x All 33 ESM-2 Layers: Exact Winning Top-K SAE Switch (#ID: r_train) at Every Layer"
    ws2["A1"].font = Font(name="Calibri", size=12, bold=True, color="000000")
    h2 = ["RDKit Chem18 Descriptor", "Champion Layer & Switch", "Peak |r|"] + [f"L{l}" for l in range(1, 34)]
    ws2.append(h2)
    for ci in range(1, len(h2) + 1):
        c = ws2.cell(2, ci)
        c.fill = hdr_fill
        c.font = hdr_font
        c.alignment = Alignment(horizontal="center", vertical="center")
        c.border = b_hdr
    for j in range(46, 64):
        g = global_best[j]
        row = [g["feature"], f"{g['best_layer']} #{g['switch_id']} (r={g['r_train']:+.3f})", g["abs_r_train"]]
        for l_idx in range(33):
            row.append(f"#{best_sw_layer[j, l_idx]} ({best_signed_r_layer[j, l_idx]:+.2f})")
        ws2.append(row)
        rn = ws2.max_row
        for ci in range(1, len(h2) + 1):
            cell = ws2.cell(rn, ci)
            cell.font = bold_font if ci <= 3 else body_font
            cell.border = b_cell
            if ci >= 3:
                cell.alignment = Alignment(horizontal="center", vertical="center")
    ws2.freeze_panes = "D3"
    ws2.column_dimensions["A"].width = 30
    ws2.column_dimensions["B"].width = 24
    ws2.column_dimensions["C"].width = 10
    for ci in range(4, 37):
        ws2.column_dimensions[get_column_letter(ci)].width = 13.5

    # TAB 3: Full 65 x 33 Color-Highlighted Heatmap of Max Single-Switch |r| per Layer
    ws3 = wb.create_sheet("3_Full_65x33_MaxSwitch_AbsR")
    ws3["A1"] = "Color-Highlighted Heatmap: Strongest Single Top-K SAE Switch |r| (of 4,096 Switches) at Each Layer L1-L33 Across All 64 Descriptors + Target y"
    ws3["A1"].font = Font(name="Calibri", size=12, bold=True, color="000000")
    h3 = ["Feature Name", "Category", "Best Layer", "Best Switch"] + [f"L{l}" for l in range(1, 34)]
    ws3.append(h3)
    for ci in range(1, len(h3) + 1):
        c = ws3.cell(2, ci)
        c.fill = hdr_fill
        c.font = hdr_font
        c.alignment = Alignment(horizontal="center", vertical="center")
        c.border = b_hdr
    for j in order_idx:
        g = global_best[j]
        row = [g["feature"], g["category"], g["best_layer"], f"#{g['switch_id']}"] + [round(float(best_r_layer[j, l]), 4) for l in range(33)]
        ws3.append(row)
        rn = ws3.max_row
        for ci in range(1, len(h3) + 1):
            cell = ws3.cell(rn, ci)
            cell.font = bold_font if ci <= 4 else body_font
            cell.border = b_cell
            if ci >= 5:
                cell.number_format = "0.000"
                cell.alignment = Alignment(horizontal="center")
    ws3.conditional_formatting.add(
        f"E3:AK{ws3.max_row}",
        ColorScaleRule(start_type="num", start_value=0.30, start_color="F8696B",
                       mid_type="num", mid_value=0.60, mid_color="FFEB84",
                       end_type="num", end_value=0.95, end_color="63BE7B")
    )
    ws3.freeze_panes = "E3"
    ws3.column_dimensions["A"].width = 30
    ws3.column_dimensions["B"].width = 22
    ws3.column_dimensions["C"].width = 11
    ws3.column_dimensions["D"].width = 12
    for ci in range(5, 38):
        ws3.column_dimensions[get_column_letter(ci)].width = 7.4

    out_xlsx = JCIM_DIR / "Supplementary_Data_S2_All33_SAE_Switches_vs_64_RDKit_BioChem_CORREL.xlsx"
    wb.save(str(out_xlsx))
    print(f"[OK] Saved color-highlighted SAE Switch =CORREL() workbook: {out_xlsx} ({out_xlsx.stat().st_size:,} bytes)")

    print("\n=== TOP 10 RDKit Chem18 SINGLE-SWITCH =CORREL() CHAMPIONS (Train_CV -> Unseen Test) ===")
    rd = sorted([global_best[j] for j in range(46, 64)], key=lambda x: x["abs_r_train"], reverse=True)
    for g in rd[:10]:
        print(f"  {g['feature']:30s} -> {g['best_layer']:3s} #{g['switch_id']:4d} | r_train={g['r_train']:+.4f} | r_test={g['r_test']:+.4f} | p={g['mwu_p']:.2e}")


if __name__ == "__main__":
    main()
