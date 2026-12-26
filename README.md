<div align="center">

# BrainShuttle: Mechanistic Circuit Disentanglement and Homology-Isolated Modeling of Blood-Brain Barrier Shuttle Peptides

**Bharath Kumar Bolla** (Novartis, Hyderabad, India), **Raghavender Surya Upadhyayula** (Amgen, Hyderabad, India), & **Pratiti Bhadra\*** (CEN-ASAI, Amrita Vishwa Vidyapeetham, Coimbatore, India; `b_pratiti@cb.amrita.edu`)

**100% open-source, four-criterion homology-isolated blood-brain barrier (BBB) peptide benchmarking (`N = 744` linear 5–30 aa L-peptides, 111,569 pairs audited), a cross-architecture intermediate-layer peak law across `ESM-2 650M`, `ProtT5-XL`, and `ESM-C 600M`, precision-first wet-lab screening (`0–3` FP), four-regime Leave-Database-Out OOD validation, Mondrian & distance-weighted conformal calibration, an all-33-layer Top-K Sparse Autoencoder causal circuit atlas (`135,168` switches + single-head `L30H4` disulfide patching), and a live interactive web platform (`BrainShuttle-Explorer`).**

[![Manuscript](https://img.shields.io/badge/Manuscript-JCIM_v5_DOCX-0F2942?style=for-the-badge)](paper/BrainShuttle_PureBBB_Manuscript_v5.docx)
[![Supporting Info](https://img.shields.io/badge/Supplement-Tables_S1--S21_%2B_Figs_S1--S25-047857?style=for-the-badge)](paper/BrainShuttle_PureBBB_Supporting_Information_v5.docx)
[![Live Web App](https://img.shields.io/badge/Live_App-BrainShuttle--Explorer-003366?style=for-the-badge&logo=streamlit&logoColor=white)](https://brainshuttle-explorer-189627569441.us-central1.run.app)
[![Datasets](https://img.shields.io/badge/Datasets-N%3D744_SHA256_Locked-0F766E?style=for-the-badge)](data/curated_splits/)
[![All-33-Layer Atlas](https://img.shields.io/badge/Excel_Atlases-135%2C168_SAE_Switches-7C3AED?style=for-the-badge)](paper/)
[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-3776AB?style=for-the-badge&logo=python&logoColor=white)](environment_lock.txt)
[![License: MIT](https://img.shields.io/badge/License-MIT-334155?style=for-the-badge)](LICENSE)

</div>

<p align="center">
  <img src="figures/Scheme1_EndToEnd_Workflow_v3.png" width="96%" alt="BrainShuttle End-to-End Homology-Isolated Modeling and Mechanistic Interpretability Workflow"/>
</p>
<p align="center">
  <em><b>Scheme 1. End-to-End Open-Source Framework.</b> Four-criterion homology-isolated dataset curation (N = 744), multi-architecture intermediate-layer probing across ESM-2 650M, ProtT5-XL, and ESM-C 600M, precision-first wet-lab triage with Mondrian and distance-weighted conformal calibration, Leave-Database-Out OOD stress testing, and all-33-layer Top-K Sparse Autoencoder (SAE) causal circuit verification.</em>
</p>

---

## Visual Walkthrough of Core Scientific Findings

### 1. Homology-Isolated Curation Eliminates Length, Initiator-Methionine, and Sequence-Identity Shortcuts
Legacy BBB peptide benchmarks suffer from severe train-test homology leakage (`53.7%` near-duplicates) and artificial negative-set shortcuts (initiator methionines, length imbalance). Enforcing a **four-criterion connected-component homology barrier** (`<50%` global identity, `<80%` semi-global identity, `0` shared 5-mers, retro-inverso barrier) alongside mature cleaved Swiss-Prot negative matching yields **744 curated canonical L-peptides** (`Train_CV = 557`, `Val_Cal = 57`, SHA-256 locked `Test_Holdout = 130`, including `n = 79` ultra-strict `<40%` identity scaffolds). All **111,569 cross-split pairs** are verified leak-free (length-only nonlinear CV AUROC drops to `0.41`, below chance).

<p align="center">
  <img src="figures/Fig1_Curation_and_Split_Protocol_v3.png" width="94%" alt="Dataset Curation and Four-Criterion Homology-Isolated Split Protocol"/>
</p>
<p align="center">
  <em><b>Figure 1. Forensic Curation and Zero-Leakage Split Design.</b> Connected-component homology isolation across Train_CV (557), Val_Cal (57), and locked Test_Holdout (130), eliminating length and initiator-methionine shortcuts.</em>
</p>

---

### 2. Cross-Architecture Intermediate-Layer Peak Law & Pure-BBB Classification Spectrum
Across **three completely independent protein language model families** (`ESM-2 650M`, `ProtT5-XL`, and `ESM-C 600M`), BBB discriminative signal peaks consistently in **intermediate transformer layers** (`ESM-2 L7 = 0.81`, `ProtT5-XL L12 = 0.79`, `ESM-C L16 = 0.77`) rather than terminal masked-language-modeling layers. Combining orthogonal multi-station pLMs (`Tri-PLM Consensus` and `Grand Multimodal Stack`) achieves **`0.76` locked holdout AUROC**, **`0.73` AUPRC**, and **`0.73` AUROC on ultra-strict `<40%` identity scaffolds**, while our compact 62-descriptor zero-pLM baseline (`Bio44 + RDKit Chem18`) reaches `0.75` AUROC without any foundation model.

<p align="center">
  <img src="figures/Fig2_PeakLaw_and_TestGeneralization_v3.png" width="94%" alt="Cross-Architecture Intermediate-Layer Peak Law and Locked Holdout Generalization"/>
</p>
<p align="center">
  <em><b>Figure 2. Cross-Architecture Intermediate-Layer Peak Law &amp; Unseen Generalization.</b> (A) Full 0%–100% relative depth trajectories across ESM-2 650M, ProtT5-XL, and ESM-C 600M highlighting the terminal [MASK] drop zone. (B) Ranked locked holdout test AUROC on full holdout (n = 130) and ultra-strict &lt;40% identity scaffolds (n = 79).</em>
</p>

---

### 3. Precision-First Wet-Lab Screening (`0–3` FP) & Legacy-to-Clean Causal Rewiring
Standard F1-balanced thresholds emit 12–15 false positives across 78 unseen holdout negatives, wasting solid-phase peptide synthesis (SPPS) budgets. Tuning precision-first operating gates (`Prec85`, `Prec90`, `F0.5`) strictly inside training CV cuts unseen false positives to **0–3 / 78**: **`ProtT5-XL Multi-Station` at `Prec90` reaches `100.0%` PPV (`9 TP / 0 FP`, `0/18` hard-negative FPs)**, and **`ESM-2 Multi-Station + Soft-APD3` at `Prec85` reaches `87.0%` PPV (`20 TP / 3 FP`)** while penalizing membrane-lytic AMP decoys.

<p align="center">
  <img src="figures/Fig3_PrecisionFirst_and_CircuitShift_v3.png" width="94%" alt="Precision-First Wet-Lab Screening Frontier and Legacy vs Clean Causal Shift"/>
</p>
<p align="center">
  <em><b>Figure 3. Precision-First Triage &amp; Causal Rewiring After Shortcut Removal.</b> (A) False-positive reduction across 78 unseen holdout negatives from 12–15 FP down to 0–3 FP. (B) All-33-layer causal persistence shift from legacy B3Pred (N = 1,351) to homology-isolated Pure-BBB (N = 744) on identical frozen ESM-2 650M weights.</em>
</p>

---

### 4. All-33-Layer Sparse Autoencoders: Separating Active Causal Drivers from Inert Thermometers
Auditing all **135,168 Top-K SAE switches** (`K = 32`, `99.2%` sparse, mean reconstruction `R² = 0.97`) across every layer of frozen `ESM-2 650M` matches equal-bandwidth `Dense PCA-32` controls (`0.74` OOF AUROC) while exposing a sharp dissociation between **passive linear readability ("thermometers")** and **active causal necessity ("thermostats")** verified against 50 frequency- and norm-matched random controls:
- **Inert Thermometers:** Peptide Length (`D = 0.98` readability, active in only `2/33` layers) and Proline Fraction (`4/33`).
- **Primary Causal Filter — Acidic Asp/Glu Brake (`L28 #3152`):** Active across **`17/33` layers** (`C_exc = 0.83`, holdout `r = +0.79`, `96.9%` non-BBB rejection in top-32 activating peptides), reflecting electrostatic repulsion by the anionic BBB glycocalyx.
- **Secondary Persistent Driver — 2-Cys Disulfide Loops (`L27 #588` + Attention Head `L30H4`):** Active across **`12/33` layers** (`C_exc = 0.62`, `35.2×` paired-Cys enrichment), where single attention head **`L30H4`** focuses **`4.08×`** higher attention onto `Cys↔Cys` pairs (`p < 10⁻⁶`) and recovers `26.8%` of full-block shift alone.
- **6×6 Gram-Schmidt Orthogonalized Steering:** Reaches **`47.2×` selectivity** at Layer 32 (`6.9×` over raw CAA), with double-mutant 2-Cys AND-gate epistasis (`VecNA = 0.62`, `LinDD = +0.34`) and universal intermediate-layer superiority across `8M–650M` scales.

<p align="center">
  <img src="figures/Fig4_All33_Causal_Circuits_v3.png" width="94%" alt="All-33-Layer SAE Dynamics, Causal Necessity, Orthogonal Steering, and Cross-Scale Audit"/>
</p>
<p align="center">
  <em><b>Figure 4. All-33-Layer Top-K SAE Dynamics &amp; White-Box Causal Verification.</b> (A) Dense 1,280-d vs. PCA-32 vs. Top-K SAE OOF AUROC across all 33 layers. (B) Excess causal necessity separating Acidic D/E (L28 = 0.83) and 2-Cys Loops (L27 = 0.62) from inert Peptide Length. (C) 6×6 Gram-Schmidt orthogonalized steering reaching 47.2× selectivity at L32. (D) Three-seed cross-scale audit across ESM-2 8M to 650M.</em>
</p>

<p align="center">
  <img src="figures/Fig5_Live_Acidic_DE_Driver_Deciphering_v3.png" width="92%" alt="Live Sequence Verification of Acidic Asp/Glu Causal Filter L28 #3152"/>
</p>
<p align="center">
  <em><b>Figure 5. Live Peptide-Sequence Verification of the Primary Causal Filter (Acidic Asp/Glu Brake, ESM-2 L28 #3152).</b> Continuous activation barcode, acidic residue enrichment (36.6% vs. 4.8%, 96.9% non-BBB rejection), and anchor-aligned training and unseen holdout sequences countable by eye.</em>
</p>

---

### 5. Cross-Source Leave-Database-Out (LDO) OOD Stress Test & Covariate-Shift Conformal Calibration
Although handcrafted `Bio44 + Chem18` looks competitive on mixed-source `Test_Holdout` (`0.75` vs. `0.76`), **four zero-cluster-leakage Leave-Database-Out holdouts** (`B3Pdb`, `DeepB3P3`, `Non-DeepB3P3`, `Non-B3Pred`) prove where orthogonal protein language models are decisive: **`Bio44 + Chem18` collapses to random chance (`0.48` AUROC, `MCC = −0.004`) on unseen `Non-B3Pred` peptides** (mean `0.61`), whereas **`Tri-PLM Orthogonal Consensus` and `Grand Multimodal Stack` preserve `0.70` mean LDO AUROC (`+0.15` on `Non-B3Pred`) and lowest calibration error (`0.24` Brier)**. Meanwhile, **Mondrian and Mondrian + Distance-Weighted conformal calibration** restore **`0.89–0.91` empirical coverage** on `<40%` low-homology peptides (`n = 89`), resolving standard split-conformal under-coverage (`0.83`).

<p align="center">
  <img src="figures/Fig7_LDO_CrossSource_OOD_v4.png" width="94%" alt="Four-Regime Zero-Cluster-Leakage Cross-Source Leave-Database-Out OOD Stress Test"/>
</p>
<p align="center">
  <em><b>Figure 7. Four-Regime Cross-Source Leave-Database-Out (LDO) OOD Stress Test.</b> (A) Zero-cluster-leakage OOD AUROC (2,000-rep bootstrap 95% CIs) exposing Bio44+Chem18 collapse to 0.48 on unseen Non-B3Pred peptides vs. robust Tri-PLM Consensus (0.64–0.77). (B) Cross-source discrimination vs. calibration frontier (Mean AUROC vs. Mean Brier).</em>
</p>

<p align="center">
  <img src="figures/Fig8_DistanceWeighted_Conformal_v4.png" width="94%" alt="Mondrian and Distance-Weighted Covariate-Shift Conformal Calibration"/>
</p>
<p align="center">
  <em><b>Figure 8. Covariate-Shift Conformal Calibration on Frozen Holdout Predictions (Val_Cal n = 57, Nominal 90%).</b> (A) Low-homology (&lt;40% ID, n = 89) coverage restoration under Mondrian (0.90) and Mondrian + Distance-Weighted (0.89) calibration. (B) Coverage and actionable singleton efficiency across overall, moderate-homology, and low-homology slices.</em>
</p>

---

## Live Interactive Platform: `BrainShuttle-Explorer`

**Live Google Cloud Run App (Mobile-Responsive, Zero-GPU Serverless CPU):** [https://brainshuttle-explorer-189627569441.us-central1.run.app](https://brainshuttle-explorer-189627569441.us-central1.run.app)

- **Tab 1 — Live Triage & Mutation Lab:** Browse all **744 curated dataset peptides** (filter by split & ground-truth label) or paste any 5–30 aa sequence; toggle **5 white-box circuit counterfactuals** (`Acidic Brake OFF`, `2-Cys Disulfide Loop`, `Arg/Trp Anchor`, `Soft-APD3 Non-Lytic Charge Cap`, `SPPS Clean Polish`) with **cumulative horizontal sequence alignment**, exact 62-descriptor log-odds attribution, Mondrian 90% conformal sets, and **real all-atom RDKit `ETKDGv3 + MMFF94` 3D viewing** with an explicit golden-yellow `S–S` disulfide bond cylinder and toggleable feature overlays.
- **Tab 2 — 33-Layer Causal Circuits:** Trace any biophysical/RDKit property across all 33 layers of `ESM-2 650M`.
- **Tab 3 — LDO & Conformal Diagnostics:** Interactive Leave-Database-Out OOD and low-homology conformal Pareto charts.
- **Tab 4 — De Novo Masked Synthesis & 3D Viewer:** 3-step interactive masked peptide design (`Step 1: Random Seed` → `Step 2: Auto-Mask (*)` → `Step 3: Generate BBB Peptide & 3D Structure`) with live 3D rendering at every step.
- **Tabs 5–7:** Curated Top-24 Atlas, Locked Holdout Benchmarks, and Full Model Card.

```bash
# Run BrainShuttle-Explorer locally
pip install -r app/requirements.txt
streamlit run app/brainshuttle_explorer.py --server.port=8501
```

---

## Repository Structure

```text
BrainShuttle-PureBBB/
├── paper/                      # Manuscript DOCX, Supporting Information DOCX, and Excel SAE Atlases (S1, S2)
├── data/curated_splits/        # SHA-256 locked train_cv (557), val_cal (57), test_holdout (130), and lock manifests
├── scripts/                    # Reproducible curation, multi-pLM training, LDO OOD, conformal, and 33-layer SAE scripts
├── figures/                    # Clean 300-DPI main manuscript figures, Scheme 1, and TOC graphic
├── supplementary_figures/      # Complete 300-DPI supporting figures and mechanistic deciphering plates
├── app/                        # Deployed BrainShuttle-Explorer Streamlit web app, joblib bundle, and Dockerfile
├── results/                    # Verified JSON & CSV benchmark artifacts backing every table and figure
├── audit/                      # Forensic code, data hygiene, and visual audit reports
├── environment_lock.txt        # Exact pinned Python environment
└── LICENSE                     # MIT License
```

## Citation

```bibtex
@article{bolla2026brainshuttle,
  title   = {Mechanistic Circuit Disentanglement and Homology-Isolated Modeling of Blood-Brain Barrier Shuttle Peptides},
  author  = {Bolla, Bharath Kumar and Upadhyayula, Raghavender Surya},
  year    = {2026},
  note    = {Code, homology-isolated splits, 33-layer SAE atlases, and live BrainShuttle-Explorer at https://github.com/bharathbolla/BrainShuttle-PureBBB}
}
```

## License
Released under the [MIT License](LICENSE).
