#!/usr/bin/env python3
"""
Generates TWO distinct 300-DPI polysemanticity & ratio plots for two correlation categories:
  Category 1 (Moderate Band): 0.30 <= |r| < 0.70
  Category 2 (High Band):     0.70 <= |r| <= 1.00

Uses the exact same Train_CV (n=557) Top-K SAE activations across all 33 ESM-2 650M layers,
active >= 10 peptides, 64 RDKit+biophysical descriptors, and greedy independent-concept
deduplication (|r_desc| < 0.65). Also logs the secondary-correlation tier check (max-|r|).

Outputs:
  - results/sae_polysemanticity_two_bands_030_070_vs_070_100.json
  - figures/sae_grouping_audit/Fig3c_Polysemantic_Switches_Band_030_to_070.png
  - figures/sae_grouping_audit/Fig3d_Polysemantic_Switches_Band_070_to_100.png
"""
import json
import os
import time
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = "-1"

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
RES_DIR = ROOT / "results"
FIG_DIR = ROOT / "figures" / "sae_grouping_audit"
FIG_DIR.mkdir(parents=True, exist_ok=True)

CONCEPT_SPECS = [
    ("Acidic D/E (-COOH)", 58),
    ("2-Cys Disulfide (-SH)", 59),
    ("Arg Guanidinium", 56),
    ("Aromatic Rings / HA", 53),
    ("Molecular Weight (kDa)", 60),
    ("TPSA (Polar Area)", 62),
    ("H-Bond Donors / HA", 49),
    ("LogP (Lipophilicity)", 47),
]
SHORT_NAMES = ["Acidic\nD/E", "2-Cys\n(-SH)", "Arg\nGuanid.", "Arom.\nRings", "MolWt\n(kDa)", "TPSA\nPolar", "HBD\nDonors", "LogP\nLipoph."]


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
    Zf = Z.astype(np.float64)
    Yf = Y.astype(np.float64)
    Zc = Zf - Zf.mean(axis=0, keepdims=True)
    Yc = Yf - Yf.mean(axis=0, keepdims=True)
    zn = np.sqrt((Zc * Zc).sum(axis=0, keepdims=True)).T
    yn = np.sqrt((Yc * Yc).sum(axis=0, keepdims=True))
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(zn * yn > 1e-12, (Zc.T @ Yc) / (zn * yn), 0.0)


def render_band_plot(out_png, mat, flag_desc_corr, layer_stats, band_label, ylim_top=None):
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "axes.edgecolor": "#000000", "axes.labelcolor": "#000000",
        "xtick.color": "#000000", "ytick.color": "#000000", "text.color": "#000000",
        "figure.facecolor": "#FFFFFF", "axes.facecolor": "#FFFFFF",
    })
    fig = plt.figure(figsize=(14.4, 6.6), dpi=300)
    axH = fig.add_axes([0.13, 0.20, 0.34, 0.65])
    axL = fig.add_axes([0.56, 0.17, 0.41, 0.68])

    axH.imshow(np.log1p(mat.astype(float)), cmap="YlGnBu", aspect="equal")
    mx = max(1.0, float(np.log1p(mat.max())))
    for i in range(8):
        for j in range(8):
            val = int(mat[i, j])
            dc = float(flag_desc_corr[i, j])
            txt_c = "#FFFFFF" if np.log1p(val) > mx * 0.55 else "#000000"
            lbl = f"{val}" if i == j else (f"{val}\n({dc:.2f})" if dc >= 0.65 and val > 0 else f"{val}")
            axH.text(j, i, lbl, ha="center", va="center", fontsize=6.9, fontweight="bold", color=txt_c)
    axH.set_xticks(range(8)); axH.set_xticklabels(SHORT_NAMES, fontsize=7.2, fontweight="bold", rotation=35, ha="right")
    axH.set_yticks(range(8)); axH.set_yticklabels(SHORT_NAMES, fontsize=7.2, fontweight="bold")
    axH.set_title(f"A. Shared Switches ({band_label}, All 33 Layers)\n(parentheses = desc |r| ≥ 0.65 collinear)", fontsize=9.8, fontweight="bold", pad=12)

    lx = np.arange(1, 34)
    y_m = np.array([x["mono"] for x in layer_stats])
    y_d = np.array([x["dual"] for x in layer_stats])
    y_x = np.array([x["multi3"] for x in layer_stats])
    tm, td, tx = int(y_m.sum()), int(y_d.sum()), int(y_x.sum())
    tot = max(1, tm + td + tx)

    axL.bar(lx, y_m, color="#009E73", edgecolor="#000000", lw=0.45,
            label=f"Monosemantic (1 phen.): {tm:,} ({100*tm/tot:.1f}%)")
    axL.bar(lx, y_d, bottom=y_m, color="#E69F00", edgecolor="#000000", lw=0.45,
            label=f"Dual-Phenomenon (2 phen.): {td:,} ({100*td/tot:.1f}%)")
    axL.bar(lx, y_x, bottom=y_m + y_d, color="#D55E00", edgecolor="#000000", lw=0.45,
            label=f"Multi-Phenomenon (3+ phen.): {tx:,} ({100*tx/tot:.1f}%)")
    axL.set_xlim(0.2, 33.8)
    max_bar = int((y_m + y_d + y_x).max())
    axL.set_ylim(0, ylim_top if ylim_top else max(12, int(max_bar * 1.24)))
    axL.set_xticks([1, 4, 7, 10, 13, 16, 19, 22, 25, 28, 31, 33])
    axL.set_xlabel("ESM-2 650M Transformer Layer (L1–L33)", fontsize=9.2, fontweight="bold")
    axL.set_ylabel(f"Active Switches (n ≥ 10 pep., {band_label})", fontsize=9.2, fontweight="bold")
    axL.set_title(f"B. Switch Counts & Ratios Across Depth ({band_label})\n(Independent concepts: descriptor |r_desc| < 0.65; n = {tm+td+tx:,})", fontsize=9.8, fontweight="bold", pad=12)
    axL.legend(loc="upper center" if "0.70" in band_label and "1.00" in band_label else "upper right", fontsize=7.4, frameon=True, edgecolor="#000000")
    axL.grid(axis="y", linestyle=":", alpha=0.4)
    axL.spines["top"].set_visible(False)
    axL.spines["right"].set_visible(False)

    fig.savefig(out_png, dpi=300, facecolor="#FFFFFF")
    plt.close(fig)


def main():
    t0 = time.time()
    npz = np.load(ROOT / "data" / "feature_cache" / "stageB_features_all33.npz", allow_pickle=True)
    bundle = torch.load(ROOT / "checkpoints" / "stageC_sae" / "stageC_all33_sae_bundle.pt",
                        map_location="cpu", weights_only=False)
    parts = np.array([str(p) for p in npz["partition"]])
    tr_m = parts == "train_cv"
    Y_tr = np.hstack([
        npz["bio44_intensive"].astype(np.float64),
        npz["bio2_extensive"].astype(np.float64),
        npz["chem18"].astype(np.float64),
    ])[tr_m]
    X_tr = npz["esm_mean_all33"][tr_m]

    desc_corr = np.abs(fast_correl_mat(Y_tr, Y_tr))
    flag_cols = [c[1] for c in CONCEPT_SPECS]
    flag_desc_corr = desc_corr[np.ix_(flag_cols, flag_cols)]

    def count_band(r_row, lo, hi, incl_hi=False, max_dc=0.65):
        ar = np.abs(r_row)
        mask = (ar >= lo) & (ar <= hi if incl_hi else ar < hi)
        cand = np.where(mask)[0]
        if len(cand) == 0:
            return 0
        order = cand[np.argsort(ar[cand])[::-1]]
        acc = []
        for idx in order:
            if all(desc_corr[idx, a] < max_dc for a in acc):
                acc.append(int(idx))
        return len(acc)

    ls_mid, ls_hi = [], []
    mat_mid = np.zeros((8, 8), dtype=int)
    mat_hi = np.zeros((8, 8), dtype=int)
    tier_mid = [0, 0, 0]
    tier_hi = [0, 0, 0]

    for li in range(33):
        entry = bundle[f"L{li+1}"]
        Ztr = encode_topk_sae(X_tr[:, li, :], entry, k=int(entry.get("k_top", 32)))
        ac = (Ztr > 0).sum(axis=0)
        R = fast_correl_mat(Ztr, Y_tr)
        mm = dm = xm = 0
        mh = dh = xh = 0
        for sw in np.where(ac >= 10)[0]:
            row = R[sw]
            km = count_band(row, 0.30, 0.70, incl_hi=False)
            if km == 1: mm += 1
            elif km == 2: dm += 1
            elif km >= 3: xm += 1
            kh = count_band(row, 0.70, 1.00, incl_hi=True)
            if kh == 1: mh += 1
            elif kh == 2: dh += 1
            elif kh >= 3: xh += 1

            # Secondary max-|r| tier check across full |r|>=0.30
            mxr = float(np.abs(row).max())
            k_all = count_band(row, 0.30, 1.00, incl_hi=True)
            if 0.30 <= mxr < 0.70:
                if k_all == 1: tier_mid[0] += 1
                elif k_all == 2: tier_mid[1] += 1
                elif k_all >= 3: tier_mid[2] += 1
            elif mxr >= 0.70:
                if k_all == 1: tier_hi[0] += 1
                elif k_all == 2: tier_hi[1] += 1
                elif k_all >= 3: tier_hi[2] += 1

            rf = np.abs(row[flag_cols])
            for i in range(8):
                for j in range(8):
                    if (0.30 <= rf[i] < 0.70) and (0.30 <= rf[j] < 0.70):
                        mat_mid[i, j] += 1
                    if (rf[i] >= 0.70) and (rf[j] >= 0.70):
                        mat_hi[i, j] += 1

        ls_mid.append({"layer": li + 1, "mono": mm, "dual": dm, "multi3": xm})
        ls_hi.append({"layer": li + 1, "mono": mh, "dual": dh, "multi3": xh})

    t_mid = {"mono": sum(x["mono"] for x in ls_mid), "dual": sum(x["dual"] for x in ls_mid), "multi3": sum(x["multi3"] for x in ls_mid)}
    t_hi = {"mono": sum(x["mono"] for x in ls_hi), "dual": sum(x["dual"] for x in ls_hi), "multi3": sum(x["multi3"] for x in ls_hi)}

    summary = {
        "runtime_sec": round(time.time() - t0, 1),
        "band_030_070": t_mid,
        "band_070_100": t_hi,
        "max_r_tier_030_070_counted_at_030": {"mono": tier_mid[0], "dual": tier_mid[1], "multi3": tier_mid[2]},
        "max_r_tier_070_100_counted_at_030": {"mono": tier_hi[0], "dual": tier_hi[1], "multi3": tier_hi[2]},
        "mat_030_070_diag": [int(x) for x in np.diag(mat_mid)],
        "mat_070_100_diag": [int(x) for x in np.diag(mat_hi)],
        "layer_stats_030_070": ls_mid,
        "layer_stats_070_100": ls_hi,
    }
    (RES_DIR / "sae_polysemanticity_two_bands_030_070_vs_070_100.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    render_band_plot(
        FIG_DIR / "Fig3c_Polysemantic_Switches_Band_030_to_070.png",
        mat_mid, flag_desc_corr, ls_mid, "0.30 ≤ |r| < 0.70", ylim_top=255
    )
    render_band_plot(
        FIG_DIR / "Fig3d_Polysemantic_Switches_Band_070_to_100.png",
        mat_hi, flag_desc_corr, ls_hi, "0.70 ≤ |r| ≤ 1.00", ylim_top=17
    )
    print(f"Band [0.30, 0.70): {t_mid}")
    print(f"Band [0.70, 1.00]: {t_hi}")
    print(f"[DONE] Rendered Fig3c + Fig3d in {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
