"""
Stage B Part 1: Deterministic Feature, 2D Graph & All-33-Layer ESM-2 650M Embedding Extraction
for the Gate-A-Locked Pure-BBB (5-30 aa) Corpus (N = 744: train_cv=557, val_cal=57, test_holdout=130).

Enforces Gate A SHA-256 verification before loading, and Gate B Assertion 11
(deterministic single-vs-batched ESM-2 embedding parity max_abs_diff < 1e-5, peak CUDA VRAM logging,
and environment_lock.txt export).
"""

import hashlib
import json
import math
import os
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path

os.environ["PYTHONHASHSEED"] = "42"
os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"

import numpy as np
import pandas as pd
import torch
from rdkit import Chem, DataStructs
from rdkit.Chem import AllChem, Crippen, Descriptors, Lipinski, rdMolDescriptors
from transformers import AutoModel, AutoTokenizer

BASE_DIR = Path(__file__).resolve().parents[1]
SPLIT_DIR = BASE_DIR / "data" / "curated_splits"
CACHE_DIR = BASE_DIR / "data" / "feature_cache"
CACHE_DIR.mkdir(parents=True, exist_ok=True)


def sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


# ==============================================================================
# 1. Intensive Biophysical Feature Engineering (Bio44_Intensive + Bio46 extras)
# ==============================================================================
AA20 = "ACDEFGHIKLMNPQRSTVWY"
KD_HYDRO = {
    "A": 1.8, "C": 2.5, "D": -3.5, "E": -3.5, "F": 2.8, "G": -0.4, "H": -3.2,
    "I": 4.5, "K": -3.9, "L": 3.8, "M": 1.9, "N": -3.5, "P": -1.6, "Q": -3.5,
    "R": -4.5, "S": -0.8, "T": -0.7, "V": 4.2, "W": -0.9, "Y": -1.3,
}
EISENBERG = {
    "A": 0.62, "C": 0.29, "D": -0.90, "E": -0.74, "F": 1.19, "G": 0.48, "H": -0.40,
    "I": 1.38, "K": -1.50, "L": 1.06, "M": 0.64, "N": -0.78, "P": 0.12, "Q": -0.85,
    "R": -2.53, "S": -0.18, "T": -0.05, "V": 1.08, "W": 0.81, "Y": 0.26,
}
MW_AA = {
    "A": 89.09, "C": 121.16, "D": 133.10, "E": 147.13, "F": 165.19, "G": 75.07,
    "H": 155.16, "I": 131.17, "K": 146.19, "L": 131.17, "M": 149.21, "N": 132.12,
    "P": 115.13, "Q": 146.15, "R": 174.20, "S": 105.09, "T": 119.12, "V": 117.15,
    "W": 204.23, "Y": 181.19,
}
BULKINESS = {
    "A": 11.5, "C": 13.46, "D": 11.68, "E": 13.57, "F": 19.8, "G": 3.4, "H": 13.69,
    "I": 21.4, "K": 15.71, "L": 21.4, "M": 16.25, "N": 12.82, "P": 17.43, "Q": 14.45,
    "R": 14.28, "S": 9.47, "T": 15.77, "V": 21.57, "W": 21.67, "Y": 18.03,
}
POLARITY = {
    "A": 8.1, "C": 5.5, "D": 13.0, "E": 12.3, "F": 5.2, "G": 9.0, "H": 10.4,
    "I": 5.2, "K": 11.3, "L": 4.9, "M": 5.7, "N": 11.6, "P": 8.0, "Q": 10.5,
    "R": 10.5, "S": 9.2, "T": 8.6, "V": 5.9, "W": 5.4, "Y": 6.2,
}
FLEXIBILITY = {
    "A": 0.357, "C": 0.346, "D": 0.511, "E": 0.497, "F": 0.314, "G": 0.544, "H": 0.323,
    "I": 0.462, "K": 0.466, "L": 0.365, "M": 0.295, "N": 0.463, "P": 0.509, "Q": 0.493,
    "R": 0.529, "S": 0.507, "T": 0.444, "V": 0.386, "W": 0.305, "Y": 0.420,
}
BOMAN = {
    "L": -4.92, "I": -4.92, "V": -4.04, "F": -2.98, "M": -2.35, "W": -2.33, "A": -1.81,
    "C": -1.28, "G": -0.94, "Y": -0.14, "T": -0.08, "S": 0.84, "H": 2.06, "Q": 2.36,
    "K": 2.81, "N": 2.95, "E": 3.08, "D": 3.81, "R": 4.38, "P": 0.0,
}


def estimate_pI(seq: str) -> float:
    cnt = Counter(seq)
    lo, hi = 1.0, 13.5
    for _ in range(30):
        ph = 0.5 * (lo + hi)
        pos = (
            1.0 / (1.0 + 10 ** (ph - 8.0))
            + cnt["K"] / (1.0 + 10 ** (ph - 10.5))
            + cnt["R"] / (1.0 + 10 ** (ph - 12.5))
            + cnt["H"] / (1.0 + 10 ** (ph - 6.0))
        )
        neg = (
            1.0 / (1.0 + 10 ** (3.1 - ph))
            + cnt["D"] / (1.0 + 10 ** (3.9 - ph))
            + cnt["E"] / (1.0 + 10 ** (4.3 - ph))
            + cnt["C"] / (1.0 + 10 ** (8.3 - ph))
            + cnt["Y"] / (1.0 + 10 ** (10.1 - ph))
        )
        if pos - neg > 0:
            lo = ph
        else:
            hi = ph
    return 0.5 * (lo + hi)


def hydrophobic_moment(seq: str, angle_deg: float) -> float:
    L = len(seq)
    rad = math.radians(angle_deg)
    sx = sum(EISENBERG[c] * math.cos(i * rad) for i, c in enumerate(seq))
    sy = sum(EISENBERG[c] * math.sin(i * rad) for i, c in enumerate(seq))
    return math.sqrt(sx * sx + sy * sy) / L


def compute_bio44_and_ext(seq: str):
    """Returns (bio44_intensive [44d], bio2_extensive [length, mw_kda], interpretable_motifs_dict)."""
    L = len(seq)
    cnt = Counter(seq)
    # 1..20: 20 AA fractions (intensive)
    aa_fracs = [cnt[a] / L for a in AA20]
    # Charge & local terminal charge densities (intensive)
    pos_chg = cnt["R"] + cnt["K"] + 0.1 * cnt["H"]
    neg_chg = cnt["D"] + cnt["E"]
    net_chg = pos_chg - neg_chg
    chg_per_res = net_chg / L
    pos_frac = pos_chg / L
    neg_frac = neg_chg / L
    abs_chg_frac = (pos_chg + neg_chg) / L

    half = max(1, L // 2)
    s_nt, s_ct = seq[:half], seq[-half:]
    nt_chg_density = (s_nt.count("R") + s_nt.count("K") + 0.1 * s_nt.count("H") - s_nt.count("D") - s_nt.count("E")) / len(s_nt)
    ct_chg_density = (s_ct.count("R") + s_ct.count("K") + 0.1 * s_ct.count("H") - s_ct.count("D") - s_ct.count("E")) / len(s_ct)
    nt_ct_chg_asym = nt_chg_density - ct_chg_density

    # Hydropathy, moments, bulkiness, polarity, flexibility
    hyd = [KD_HYDRO[c] for c in seq]
    mean_hyd = float(np.mean(hyd))
    std_hyd = float(np.std(hyd))
    nt_hyd = float(np.mean([KD_HYDRO[c] for c in s_nt]))
    ct_hyd = float(np.mean([KD_HYDRO[c] for c in s_ct]))
    hyd_asym = nt_hyd - ct_hyd
    mu_alpha = hydrophobic_moment(seq, 100.0)
    mu_beta = hydrophobic_moment(seq, 160.0)
    mean_bulk = sum(BULKINESS[c] for c in seq) / L
    mean_pol = sum(POLARITY[c] for c in seq) / L
    mean_flex = sum(FLEXIBILITY[c] for c in seq) / L
    boman_idx = sum(BOMAN[c] for c in seq) / L
    aliphatic_idx = 100.0 * (cnt["A"] + 2.9 * cnt["V"] + 3.9 * (cnt["I"] + cnt["L"])) / L
    pI = estimate_pI(seq)

    # Functional motif fractions (intensive)
    arom_frac = (cnt["F"] + cnt["W"] + cnt["Y"]) / L
    arg_trp_frac = (cnt["R"] + cnt["W"]) / L
    cys_ge2_flag = 1.0 if cnt["C"] >= 2 else 0.0
    shannon_ent = -sum((c / L) * math.log2(c / L) for c in cnt.values())

    bio44 = np.array(
        aa_fracs
        + [
            chg_per_res, pos_frac, neg_frac, abs_chg_frac,
            nt_chg_density, ct_chg_density, nt_ct_chg_asym,
            mean_hyd, std_hyd, nt_hyd, ct_hyd, hyd_asym,
            mu_alpha, mu_beta, mean_bulk, mean_pol, mean_flex,
            boman_idx, aliphatic_idx / 100.0, pI / 14.0,
            arom_frac, arg_trp_frac, cys_ge2_flag, shannon_ent / 4.32,
        ],
        dtype=np.float32,
    )
    assert len(bio44) == 44
    mw_kda = (sum(MW_AA[c] for c in seq) - 18.015 * (L - 1)) / 1000.0
    bio2_ext = np.array([float(L), float(mw_kda)], dtype=np.float32)
    motifs = {
        "Arg_Trp_Fraction": float(arg_trp_frac),
        "Net_Charge_pH74": float(net_chg),
        "Charge_Per_Residue": float(chg_per_res),
        "Cys_ge2_Flag": float(cys_ge2_flag),
        "Mean_Hydropathy": float(mean_hyd),
        "Acidic_Fraction": float(neg_frac),
        "Proline_Fraction": float(cnt["P"] / L),
        "NTerm_Chg_Asym": float(nt_ct_chg_asym),
        "Peptide_Length": float(L),
    }
    return bio44, bio2_ext, motifs


# ==============================================================================
# 2. RDKit 2D Heavy-Atom Molecular Graph (26d Node, 6d Edge) + 18 Chem Desc + ECFP
# ==============================================================================
ATOM_TYPES = [6, 7, 8, 16]  # C, N, O, S
HYB_TYPES = [
    Chem.rdchem.HybridizationType.SP,
    Chem.rdchem.HybridizationType.SP2,
    Chem.rdchem.HybridizationType.SP3,
]
BOND_TYPES = [
    Chem.rdchem.BondType.SINGLE,
    Chem.rdchem.BondType.DOUBLE,
    Chem.rdchem.BondType.TRIPLE,
    Chem.rdchem.BondType.AROMATIC,
]


def atom_features_26d(atom) -> list:
    z = atom.GetAtomicNum()
    oh_z = [1.0 if z == t else 0.0 for t in ATOM_TYPES] + [1.0 if z not in ATOM_TYPES else 0.0]  # 5
    deg = min(atom.GetDegree(), 4)
    oh_deg = [1.0 if deg == d else 0.0 for d in range(5)]  # 5
    hs = min(atom.GetTotalNumHs(), 3)
    oh_hs = [1.0 if hs == h else 0.0 for h in range(4)]  # 4
    hyb = atom.GetHybridization()
    oh_hyb = [1.0 if hyb == h else 0.0 for h in HYB_TYPES] + [1.0 if hyb not in HYB_TYPES else 0.0]  # 4
    chg = atom.GetFormalCharge()
    oh_chg = [1.0 if chg == -1 else 0.0, 1.0 if chg == 0 else 0.0, 1.0 if chg == 1 else 0.0]  # 3
    extras = [
        1.0 if atom.GetIsAromatic() else 0.0,
        1.0 if atom.IsInRing() else 0.0,
        1.0 if atom.GetChiralTag() != Chem.rdchem.ChiralType.CHI_UNSPECIFIED else 0.0,
        atom.GetMass() / 32.0,
        atom.GetTotalValence() / 6.0,
    ]  # 5
    feat = oh_z + oh_deg + oh_hs + oh_hyb + oh_chg + extras
    assert len(feat) == 26
    return feat


def bond_features_6d(bond) -> list:
    bt = bond.GetBondType()
    oh_bt = [1.0 if bt == b else 0.0 for b in BOND_TYPES]  # 4
    extras = [1.0 if bond.GetIsConjugated() else 0.0, 1.0 if bond.IsInRing() else 0.0]  # 2
    return oh_bt + extras


SMARTS_GUANIDINIUM = Chem.MolFromSmarts("[NX3][CX3](=[NX2])[NX3]")
SMARTS_AMIDE = Chem.MolFromSmarts("[CX3](=O)[NX3]")
SMARTS_CARBOXYL = Chem.MolFromSmarts("[CX3](=O)[OX2H1,OX1-]")
SMARTS_THIOL = Chem.MolFromSmarts("[SX2H]")


def extract_rdkit_graph_and_chem(seq: str):
    mol = Chem.MolFromSequence(seq)
    assert mol is not None, f"RDKit failed on {seq}"
    n_atoms = max(1, mol.GetNumAtoms())

    node_x = np.array([atom_features_26d(a) for a in mol.GetAtoms()], dtype=np.float32)
    src_list, dst_list, edge_attr = [], [], []
    for b in mol.GetBonds():
        u, v = b.GetBeginAtomIdx(), b.GetEndAtomIdx()
        bf = bond_features_6d(b)
        src_list.extend([u, v])
        dst_list.extend([v, u])
        edge_attr.extend([bf, bf])
    edge_index = np.array([src_list, dst_list], dtype=np.int64)
    edge_attr = np.array(edge_attr, dtype=np.float32)

    # 18 normalized chemical descriptors (explicitly logging intensive per-heavy-atom normalizations)
    mw = Descriptors.MolWt(mol)
    logp = Crippen.MolLogP(mol)
    tpsa = rdMolDescriptors.CalcTPSA(mol)
    hbd = Lipinski.NumHDonors(mol)
    hba = Lipinski.NumHAcceptors(mol)
    rotb = Lipinski.NumRotatableBonds(mol)
    rings = rdMolDescriptors.CalcNumRings(mol)
    arom_rings = rdMolDescriptors.CalcNumAromaticRings(mol)
    fsp3 = rdMolDescriptors.CalcFractionCSP3(mol)
    labute = rdMolDescriptors.CalcLabuteASA(mol)
    n_guan = len(mol.GetSubstructMatches(SMARTS_GUANIDINIUM))
    n_amide = len(mol.GetSubstructMatches(SMARTS_AMIDE))
    n_carb = len(mol.GetSubstructMatches(SMARTS_CARBOXYL))
    n_thiol = len(mol.GetSubstructMatches(SMARTS_THIOL))

    chem18 = np.array([
        mw / n_atoms,             # Intensive mean atomic weight
        logp / n_atoms,           # Intensive LogP per heavy atom
        tpsa / n_atoms,           # Intensive TPSA per heavy atom
        hbd / n_atoms,            # Intensive HBD per heavy atom
        hba / n_atoms,            # Intensive HBA per heavy atom
        rotb / n_atoms,           # Intensive rotatable bonds per heavy atom
        rings / n_atoms,          # Intensive rings per heavy atom
        arom_rings / n_atoms,     # Intensive aromatic rings per heavy atom
        fsp3,                     # Fraction Csp3 (intensive)
        labute / n_atoms,         # Intensive ASA per heavy atom
        n_guan / len(seq),        # Guanidinium per residue
        n_amide / len(seq),       # Amide bonds per residue
        n_carb / len(seq),        # Carboxyl per residue
        n_thiol / len(seq),       # Thiol per residue
        mw / 1000.0,              # Extensive MolWt (kDa, flagged per M4)
        float(n_atoms) / 100.0,   # Extensive HeavyAtomCount (flagged per M4)
        tpsa / 100.0,             # Extensive TPSA (flagged per M4)
        labute / 100.0,           # Extensive LabuteASA (flagged per M4)
    ], dtype=np.float32)

    fp4 = AllChem.GetMorganFingerprintAsBitVect(mol, radius=2, nBits=1024)
    fp6 = AllChem.GetMorganFingerprintAsBitVect(mol, radius=3, nBits=1024)
    arr4 = np.zeros((1024,), dtype=np.float32)
    arr6 = np.zeros((1024,), dtype=np.float32)
    DataStructs.ConvertToNumpyArray(fp4, arr4)
    DataStructs.ConvertToNumpyArray(fp6, arr6)
    ecfp = np.concatenate([arr4, arr6])
    return node_x, edge_index, edge_attr, chem18, ecfp


def main():
    t0 = time.time()
    print("=== STAGE B PART 1: FEATURE, 2D GRAPH & ALL-33-LAYER ESM-2 650M EXTRACTION ===")

    # 1. Verify Gate A SHA-256 Lock Manifest FIRST
    manifest = json.loads((SPLIT_DIR / "split_lock_manifest.json").read_text(encoding="utf-8"))
    dfs = []
    for k in ["train_cv", "val_cal", "test_holdout"]:
        p = SPLIT_DIR / f"{k}.csv"
        assert sha256_file(p) == manifest["splits"][k]["sha256"], f"SHA-256 lock violation on {k}.csv!"
        df_k = pd.read_csv(p)
        df_k["partition"] = k
        dfs.append(df_k)
    df_all = pd.concat(dfs, ignore_index=True)
    seqs = df_all["canonical_seq"].tolist()
    n_total = len(seqs)
    print(f"[1] Verified Gate A SHA-256 locks across all splits (N = {n_total}: train_cv=557, val_cal=57, test_holdout=130)")

    # 2. Extract Bio44_Intensive, Bio2_Extensive, Motifs, 2D Graphs, Chem18, ECFP2048
    bio44_list, bio2_list, motifs_list = [], [], []
    chem18_list, ecfp_list = [], []
    graphs_list = []

    for s in seqs:
        b44, b2, mot = compute_bio44_and_ext(s)
        bio44_list.append(b44)
        bio2_list.append(b2)
        motifs_list.append(mot)
        nx_arr, ei_arr, ea_arr, c18, fp = extract_rdkit_graph_and_chem(s)
        chem18_list.append(c18)
        ecfp_list.append(fp)
        graphs_list.append({"node_x": nx_arr, "edge_index": ei_arr, "edge_attr": ea_arr})

    bio44_mat = np.stack(bio44_list, axis=0)
    bio2_mat = np.stack(bio2_list, axis=0)
    chem18_mat = np.stack(chem18_list, axis=0)
    ecfp_mat = np.stack(ecfp_list, axis=0)
    df_motifs = pd.DataFrame(motifs_list)
    print(f"[2] Extracted Bio44_Intensive {bio44_mat.shape}, Chem18 {chem18_mat.shape}, ECFP {ecfp_mat.shape}, and {len(graphs_list)} 2D graphs")

    # 3. Extract All-33-Layer ESM-2 650M Embeddings in float32 + Verify Gate B Assertion 11 Parity
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    assert device.type == "cuda", "CUDA GPU required!"
    torch.cuda.reset_peak_memory_stats()

    model_name = "facebook/esm2_t33_650M_UR50D"
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModel.from_pretrained(model_name).to(device).eval()

    # Compute pristine pretrained backbone SHA-256 (for Gate B Assertion 9 verification!)
    h_bb = hashlib.sha256()
    for name, param in sorted(model.named_parameters()):
        h_bb.update(name.encode("utf-8"))
        h_bb.update(param.detach().cpu().numpy().tobytes())
    pristine_backbone_sha256 = h_bb.hexdigest()
    print(f"[3] Loaded {model_name} on {torch.cuda.get_device_name(0)} | pristine_backbone_sha256={pristine_backbone_sha256[:16]}")

    # Gate B Assertion 11: Single-sequence vs batched forward-pass embedding parity check (in float32)
    test_16 = seqs[:16]
    with torch.no_grad():
        # Single-sequence inference
        single_l33 = []
        for s in test_16:
            tok = tokenizer([s], return_tensors="pt", padding=False).to(device)
            out = model(**tok, output_hidden_states=True)
            # Exclude BOS (idx 0) and EOS (last token)
            h_res = out.hidden_states[33][0, 1 : 1 + len(s), :]
            single_l33.append(h_res.mean(dim=0).cpu().numpy())
        single_l33 = np.stack(single_l33, axis=0)

        # Batched inference with attention-mask residue pooling
        tok_b = tokenizer(test_16, return_tensors="pt", padding=True).to(device)
        out_b = model(**tok_b, output_hidden_states=True)
        batch_l33 = []
        for i, s in enumerate(test_16):
            batch_l33.append(out_b.hidden_states[33][i, 1 : 1 + len(s), :].mean(dim=0).cpu().numpy())
        batch_l33 = np.stack(batch_l33, axis=0)

    max_abs_diff = float(np.max(np.abs(single_l33 - batch_l33)))
    print(f"[4] Gate B Assertion 11 (single vs batched float32 parity): max_abs_diff = {max_abs_diff:.2e} (< 1e-5)")
    assert max_abs_diff < 1e-5, f"Single vs batched embedding parity failed: {max_abs_diff}"

    # Full extraction across all 744 peptides: mean-pooled [744, 33, 1280] AND max-pooled [744, 16, 1280] (for L17-L32 M5b)
    esm_mean_all33 = np.zeros((n_total, 33, 1280), dtype=np.float32)
    esm_max_l17_32 = np.zeros((n_total, 16, 1280), dtype=np.float32)

    batch_size = 32
    with torch.no_grad():
        for start in range(0, n_total, batch_size):
            end = min(n_total, start + batch_size)
            b_seqs = seqs[start:end]
            tok = tokenizer(b_seqs, return_tensors="pt", padding=True).to(device)
            out = model(**tok, output_hidden_states=True)
            # hidden_states[0] is embeddings, hidden_states[1..33] are transformer layers L1..L33
            for bi, s in enumerate(b_seqs):
                L = len(s)
                for layer_idx in range(1, 34):
                    h_res = out.hidden_states[layer_idx][bi, 1 : 1 + L, :]  # [L, 1280]
                    esm_mean_all33[start + bi, layer_idx - 1, :] = h_res.mean(dim=0).cpu().numpy()
                    if 17 <= layer_idx <= 32:
                        esm_max_l17_32[start + bi, layer_idx - 17, :] = h_res.max(dim=0).values.cpu().numpy()

    peak_vram_gb = torch.cuda.max_memory_allocated() / (1024 ** 3)
    print(f"[5] Extracted all 33 layers for {n_total} peptides | Peak CUDA VRAM = {peak_vram_gb:.4f} GB | elapsed = {time.time()-t0:.1f}s")

    # Save feature cache + graphs + metadata
    np.savez_compressed(
        CACHE_DIR / "stageB_features_all33.npz",
        canonical_seq=np.array(seqs),
        partition=df_all["partition"].values,
        label=df_all["label"].values.astype(np.int64),
        cluster_id=df_all["cluster_id"].values.astype(np.int64),
        length=df_all["length"].values.astype(np.int64),
        starts_with_M=df_all["starts_with_M"].values.astype(np.int64),
        bio44_intensive=bio44_mat,
        bio2_extensive=bio2_mat,
        chem18=chem18_mat,
        ecfp2048=ecfp_mat,
        esm_mean_all33=esm_mean_all33,
        esm_max_l17_32=esm_max_l17_32,
        motifs_matrix=df_motifs.values.astype(np.float32),
        motif_names=np.array(list(df_motifs.columns)),
    )
    torch.save(graphs_list, CACHE_DIR / "stageB_rdkit_2d_graphs.pt")

    # Export environment_lock.txt per AGENTS.md Rule 4 / Gate B Assertion 11
    env_lock = subprocess.check_output([sys.executable, "-m", "pip", "freeze"], text=True)
    (BASE_DIR / "environment_lock.txt").write_text(env_lock, encoding="utf-8")

    meta = {
        "n_total": n_total,
        "pristine_backbone_sha256": pristine_backbone_sha256,
        "single_vs_batched_max_abs_diff": max_abs_diff,
        "peak_cuda_vram_gb_extraction": round(peak_vram_gb, 4),
        "elapsed_sec": round(time.time() - t0, 2),
        "features_npz_sha256": sha256_file(CACHE_DIR / "stageB_features_all33.npz"),
        "graphs_pt_sha256": sha256_file(CACHE_DIR / "stageB_rdkit_2d_graphs.pt"),
    }
    (CACHE_DIR / "stageB_extraction_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print("[6] Saved stageB_features_all33.npz, stageB_rdkit_2d_graphs.pt, environment_lock.txt, and stageB_extraction_meta.json")


if __name__ == "__main__":
    main()
