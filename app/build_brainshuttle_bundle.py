#!/usr/bin/env python3
"""
Build the self-contained inference & analytics bundle for BrainShuttle-Explorer.
Strictly fits the lightweight CPU PureBBB_BioChem62 (Bio44 + Chem18) model on
train_cv.csv (n=557) and computes exact finite-sample conformal quantiles on
val_cal.csv (n=57), bundling all verified Paper 1 JSON/CSV atlases for instant
zero-GPU Streamlit + Google Cloud Run deployment.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

try:
    from rdkit import Chem
    from rdkit.Chem import Descriptors, Crippen, Lipinski, rdMolDescriptors
    HAS_RDKIT = True
except ImportError:
    HAS_RDKIT = False

APP_DIR = Path(__file__).resolve().parent
ROOT = APP_DIR.parent
DATA_DIR = ROOT / "data" / "curated_splits"
CACHE_DIR = ROOT / "data" / "feature_cache"
RES_DIR = ROOT / "results"

AA_LIST = list("ACDEFGHIKLMNPQRSTVWY")

# Exact Kyte-Doolittle, Hopp-Woods, Wimley-White interfacial, pKa, and steric tables
KD = {
    "A": 1.8, "C": 2.5, "D": -3.5, "E": -3.5, "F": 2.8, "G": -0.4, "H": -3.2,
    "I": 4.5, "K": -3.9, "L": 3.8, "M": 1.9, "N": -3.5, "P": -1.6, "Q": -3.5,
    "R": -4.5, "S": -0.8, "T": -0.7, "V": 4.2, "W": -0.9, "Y": -1.3,
}
BOMAN = {
    "A": -1.81, "C": -1.28, "D": 8.72, "E": 6.81, "F": -2.98, "G": -0.94, "H": 4.66,
    "I": -4.92, "K": 5.55, "L": -4.92, "M": -2.35, "N": 6.64, "P": 0.0, "Q": 5.54,
    "R": 14.92, "S": 3.40, "T": 2.57, "V": -4.04, "W": -2.33, "Y": 0.14,
}
HELIX = {
    "A": 1.42, "C": 0.70, "D": 1.01, "E": 1.51, "F": 1.13, "G": 0.57, "H": 1.00,
    "I": 1.08, "K": 1.16, "L": 1.21, "M": 1.45, "N": 0.67, "P": 0.57, "Q": 1.11,
    "R": 0.98, "S": 0.77, "T": 0.83, "V": 1.06, "W": 1.08, "Y": 0.69,
}
SHEET = {
    "A": 0.83, "C": 1.19, "D": 0.54, "E": 0.37, "F": 1.38, "G": 0.75, "H": 0.87,
    "I": 1.60, "K": 0.74, "L": 1.30, "M": 1.05, "N": 0.89, "P": 0.55, "Q": 1.10,
    "R": 0.93, "S": 0.75, "T": 1.19, "V": 1.70, "W": 1.37, "Y": 1.47,
}
TURN = {
    "A": 0.66, "C": 1.19, "D": 1.46, "E": 0.74, "F": 0.60, "G": 1.56, "H": 0.95,
    "I": 0.47, "K": 1.01, "L": 0.59, "M": 0.60, "N": 1.56, "P": 1.52, "Q": 0.98,
    "R": 0.95, "S": 1.43, "T": 0.96, "V": 0.50, "W": 0.96, "Y": 1.14,
}

BIOCHEM_FEATURE_NAMES = (
    [f"AA_Frac_{a}" for a in AA_LIST]
    + [
        "NetCharge_PerRes", "PosCharge_Frac", "Acidic_DE_Frac", "Arg_Frac_Extra",
        "Lys_Frac_Extra", "Arg_to_Lys_Ratio", "Aromatic_FWY_Frac", "Aliphatic_AILV_Frac",
        "Polar_STNQ_Frac", "Cys_Pair_Flag", "Cys_Count_Norm", "ArgTrp_Anchor_Frac",
        "GRAVY_KD", "Boman_Index", "Hydrophobic_Moment_Alpha", "Hydrophobic_Moment_Beta",
        "ChouFasman_Helix", "ChouFasman_Sheet", "ChouFasman_Turn", "Charge_Asymmetry_NTerm",
        "Hydro_Asymmetry_NTerm", "Seq_Entropy", "ProGly_Flex_Frac", "Cationic_Aromatic_Product",
    ]
    + [
        "RDKit_MW_PerRes", "RDKit_TPSA_PerRes", "RDKit_cLogP_PerRes", "RDKit_HBD_PerRes",
        "RDKit_HBA_PerRes", "RDKit_RotBonds_PerRes", "RDKit_FracCSP3", "RDKit_AromRings_PerRes",
        "RDKit_HeavyAtoms_PerRes", "RDKit_MR_PerRes", "RDKit_LabuteASA_PerRes",
        "RDKit_QED", "RDKit_BertzCT_PerRes", "RDKit_BalabanJ", "RDKit_HallKierAlpha_PerRes",
        "RDKit_Kappa1_PerRes", "RDKit_Kappa2_PerRes", "RDKit_ExactMW_PerRes",
    ]
)


def clean_sequence(seq: str) -> str:
    return "".join(ch for ch in str(seq).upper().strip() if ch in AA_LIST)


def compute_hydrophobic_moment(seq: str, angle_deg: float) -> float:
    n = len(seq)
    if n == 0:
        return 0.0
    rad = math.radians(angle_deg)
    sx = sum(KD[a] * math.cos(i * rad) for i, a in enumerate(seq))
    sy = sum(KD[a] * math.sin(i * rad) for i, a in enumerate(seq))
    return math.sqrt(sx * sx + sy * sy) / n


def featurize_peptide_biochem62(seq: str) -> tuple[np.ndarray, dict]:
    """Compute interpretable 44-biophysical + 18-RDKit intensive feature vector for any 5-30 AA peptide."""
    s = clean_sequence(seq)
    L = max(len(s), 1)
    counts = {a: s.count(a) for a in AA_LIST}
    fracs = [counts[a] / L for a in AA_LIST]

    n_pos = counts["R"] + counts["K"] + 0.1 * counts["H"]
    n_neg = counts["D"] + counts["E"]
    net_charge = n_pos - n_neg
    pos_frac = (counts["R"] + counts["K"]) / L
    acidic_frac = n_neg / L
    r_frac = counts["R"] / L
    k_frac = counts["K"] / L
    rk_ratio = counts["R"] / (counts["R"] + counts["K"] + 1e-6)
    arom_frac = (counts["F"] + counts["W"] + counts["Y"]) / L
    aliph_frac = (counts["A"] + counts["I"] + counts["L"] + counts["V"]) / L
    polar_frac = (counts["S"] + counts["T"] + counts["N"] + counts["Q"]) / L
    cys_pair = 1.0 if counts["C"] >= 2 else 0.0
    cys_norm = counts["C"] / L
    rw_anchor = (counts["R"] + counts["W"]) / L
    gravy = sum(KD[a] for a in s) / L
    boman = sum(BOMAN[a] for a in s) / L
    mu_alpha = compute_hydrophobic_moment(s, 100.0)
    mu_beta = compute_hydrophobic_moment(s, 160.0)
    cf_h = sum(HELIX[a] for a in s) / L
    cf_e = sum(SHEET[a] for a in s) / L
    cf_t = sum(TURN[a] for a in s) / L

    half = max(L // 2, 1)
    n_half, c_half = s[:half], s[half:] or s
    chg_asym = (
        (sum(1 for a in n_half if a in "RK") - sum(1 for a in n_half if a in "DE")) / len(n_half)
        - (sum(1 for a in c_half if a in "RK") - sum(1 for a in c_half if a in "DE")) / len(c_half)
    )
    hyd_asym = (sum(KD[a] for a in n_half) / len(n_half)) - (sum(KD[a] for a in c_half) / len(c_half))
    ent = -sum((c / L) * math.log2(c / L) for c in counts.values() if c > 0)
    pg_frac = (counts["P"] + counts["G"]) / L
    cat_arom = pos_frac * arom_frac

    bio44 = np.array(
        fracs
        + [
            net_charge / L, pos_frac, acidic_frac, r_frac, k_frac, rk_ratio,
            arom_frac, aliph_frac, polar_frac, cys_pair, cys_norm, rw_anchor,
            gravy, boman, mu_alpha, mu_beta, cf_h, cf_e, cf_t, chg_asym,
            hyd_asym, ent, pg_frac, cat_arom,
        ],
        dtype=np.float32,
    )

    mol = Chem.MolFromSequence(s) if HAS_RDKIT else None
    if mol is not None:
        mw = Descriptors.MolWt(mol)
        tpsa = rdMolDescriptors.CalcTPSA(mol)
        clogp = Crippen.MolLogP(mol)
        hbd = Lipinski.NumHDonors(mol)
        hba = Lipinski.NumHAcceptors(mol)
        rot = Lipinski.NumRotatableBonds(mol)
        fsp3 = rdMolDescriptors.CalcFractionCSP3(mol)
        arings = rdMolDescriptors.CalcNumAromaticRings(mol)
        heavy = mol.GetNumHeavyAtoms()
        mr = Crippen.MolMR(mol)
        asa = rdMolDescriptors.CalcLabuteASA(mol)
        qed = Descriptors.qed(mol)
        bertz = Descriptors.BertzCT(mol)
        balaban = Descriptors.BalabanJ(mol)
        hka = Descriptors.HallKierAlpha(mol)
        k1 = Descriptors.Kappa1(mol)
        k2 = Descriptors.Kappa2(mol)
        emw = Descriptors.ExactMolWt(mol)
        chem18 = np.array(
            [
                mw / L, tpsa / L, clogp / L, hbd / L, hba / L, rot / L, fsp3,
                arings / L, heavy / L, mr / L, asa / L, qed, bertz / L, balaban,
                hka / L, k1 / L, k2 / L, emw / L,
            ],
            dtype=np.float32,
        )
    else:
        mw, tpsa, clogp, hbd, hba = L * 110.0, L * 40.0, 0.0, L * 2.0, L * 2.0
        chem18 = np.zeros(18, dtype=np.float32)

    vec = np.concatenate([bio44, chem18]).astype(np.float32)

    # SPPS Developability Flags
    spps_flags = []
    if "M" in s:
        spps_flags.append("Met oxidation risk (M)")
    if "DG" in s or "DP" in s:
        spps_flags.append("Aspartimide / cleavage risk (DG/DP)")
    if s.startswith("Q") or s.startswith("N"):
        spps_flags.append("N-terminal pyroglutamate/deamidation risk (Q/N)")
    if any(run in s for run in ["IIII", "LLLL", "VVVV", "FFFF", "WWWW"]):
        spps_flags.append("Poly-hydrophobic aggregation stretch")
    if counts["C"] % 2 == 1:
        spps_flags.append("Unpaired Cys thiol (odd C count)")

    summary = {
        "seq": s,
        "length": len(s),
        "net_charge": round(float(net_charge), 2),
        "charge_density": round(float(net_charge / L), 3),
        "acidic_count": int(counts["D"] + counts["E"]),
        "acidic_frac": round(float(acidic_frac), 3),
        "cys_count": int(counts["C"]),
        "cys_pair_flag": bool(counts["C"] >= 2),
        "arg_count": int(counts["R"]),
        "trp_count": int(counts["W"]),
        "gravy": round(float(gravy), 3),
        "boman": round(float(boman), 3),
        "mu_alpha": round(float(mu_alpha), 3),
        "mw": round(float(mw), 1),
        "tpsa": round(float(tpsa), 1),
        "clogp": round(float(clogp), 2),
        "hbd": int(hbd),
        "hba": int(hba),
        "spps_flags": spps_flags,
        "spps_status": "CLEAN" if not spps_flags else f"CAUTION ({len(spps_flags)} flags)",
    }
    return vec, summary


def main():
    print("Building BrainShuttle-Explorer self-contained bundle...")
    tr_df = pd.read_csv(DATA_DIR / "train_cv.csv")
    vc_df = pd.read_csv(DATA_DIR / "val_cal.csv")
    te_df = pd.read_csv(DATA_DIR / "test_holdout.csv")

    X_tr = np.vstack([featurize_peptide_biochem62(s)[0] for s in tr_df["canonical_seq"]])
    y_tr = tr_df["label"].values.astype(int)
    X_vc = np.vstack([featurize_peptide_biochem62(s)[0] for s in vc_df["canonical_seq"]])
    y_vc = vc_df["label"].values.astype(int)

    scaler = StandardScaler()
    X_tr_s = scaler.fit_transform(X_tr)
    X_vc_s = scaler.transform(X_vc)

    clf = LogisticRegression(C=0.15, max_iter=2000, class_weight="balanced", random_state=42)
    clf.fit(X_tr_s, y_tr)

    vc_probs = clf.predict_proba(X_vc_s)[:, 1]
    s_vc = 1.0 - np.where(y_vc == 1, vc_probs, 1.0 - vc_probs)

    def fq(scores, alpha=0.10):
        n = len(scores)
        return float(np.quantile(scores, min(1.0, np.ceil((n + 1) * (1.0 - alpha)) / n), method="higher"))

    q90_std = fq(s_vc, 0.10)
    q90_m0 = fq(s_vc[y_vc == 0], 0.10)
    q90_m1 = fq(s_vc[y_vc == 1], 0.10)

    # Load verified Paper 1 JSON/CSV atlases
    def load_json_safe(p: Path):
        return json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}

    ldo_json = load_json_safe(RES_DIR / "stageB_leave_source_out_ood_results.json")
    conf_json = load_json_safe(RES_DIR / "stageB_distance_weighted_conformal_results.json")
    optB_json = load_json_safe(RES_DIR / "stageB_optionB_orthogonal_multimodal_results.json")
    prec_json = load_json_safe(RES_DIR / "stageB_precision_first_lowfp_results.json")
    test_json = load_json_safe(RES_DIR / "test_evaluation_results.json")

    probing_csv = RES_DIR / "stageC_all33_vs_64_biochem_probing_matrix.csv"
    probing_df = pd.read_csv(probing_csv) if probing_csv.exists() else pd.DataFrame()

    bundles_csv = RES_DIR / "stageC_within_layer_bundled_switch_families.csv"
    bundles_df = pd.read_csv(bundles_csv) if bundles_csv.exists() else pd.DataFrame()

    top24_csv = RES_DIR / "brainshuttle_gen_purebbb_top24_wetlab_shortlist.csv"
    top24_df = pd.read_csv(top24_csv) if top24_csv.exists() else pd.DataFrame()

    # Build complete 744-peptide curated corpus catalog with frozen M11/B4 probabilities
    optB_npz = np.load(RES_DIR / "stageB_optionB_preds.npz", allow_pickle=True)
    tr_cat = tr_df[["canonical_seq", "label", "split", "length", "source_dbs", "cluster_id"]].copy()
    tr_cat["m11_prob"] = optB_npz["oof_prob_M11_OptionB_GrandOrthogonalMultimodal"].astype(float)
    tr_cat["b4_prob"] = optB_npz["oof_prob_B4_TriPLM_Orthogonal_Consensus"].astype(float)

    vc_cat = vc_df[["canonical_seq", "label", "split", "length", "source_dbs", "cluster_id"]].copy()
    vc_cat["m11_prob"] = optB_npz["vc_prob_M11_OptionB_GrandOrthogonalMultimodal"].astype(float)
    vc_cat["b4_prob"] = optB_npz["vc_prob_B4_TriPLM_Orthogonal_Consensus"].astype(float)

    te_cat = te_df[["canonical_seq", "label", "split", "length", "source_dbs", "cluster_id"]].copy()
    te_cat["m11_prob"] = optB_npz["te_prob_M11_OptionB_GrandOrthogonalMultimodal"].astype(float)
    te_cat["b4_prob"] = optB_npz["te_prob_B4_TriPLM_Orthogonal_Consensus"].astype(float)

    corpus_df = pd.concat([te_cat, vc_cat, tr_cat], ignore_index=True)

    pdb_candidates = list((ROOT / "structures").glob("*BSGP*09*.pdb")) + list((ROOT / "structures").glob("*.pdb"))
    bsgp09_pdb_text = pdb_candidates[0].read_text(encoding="utf-8") if pdb_candidates else ""

    bundle = {
        "scaler": scaler,
        "clf": clf,
        "feature_names": BIOCHEM_FEATURE_NAMES,
        "q90_std": q90_std,
        "q90_m0": q90_m0,
        "q90_m1": q90_m1,
        "prec85_thresh": 0.68,
        "prec90_thresh": 0.78,
        "train_seqs": tr_df["canonical_seq"].tolist(),
        "train_labels": y_tr.tolist(),
        "corpus_df": corpus_df,
        "ldo_results": ldo_json,
        "conformal_results": conf_json,
        "optB_results": optB_json,
        "prec_results": prec_json,
        "test_results": test_json,
        "probing_df": probing_df,
        "bundles_df": bundles_df,
        "top24_df": top24_df,
        "bsgp09_pdb_text": bsgp09_pdb_text,
    }

    out_path = APP_DIR / "brainshuttle_explorer_bundle.joblib"
    joblib.dump(bundle, out_path, compress=3)
    print(f"Saved bundle: {out_path} ({out_path.stat().st_size / 1024:.1f} KB)")
    print(f"  Val_Cal q90_std={q90_std:.3f}, q90_m0={q90_m0:.3f}, q90_m1={q90_m1:.3f}")


if __name__ == "__main__":
    main()
