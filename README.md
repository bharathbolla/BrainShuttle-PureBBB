<div align="center">

# BrainShuttle: Mechanistic Circuit Disentanglement and Homology-Isolated Modeling of Blood-Brain Barrier Shuttle Peptides

**Bharath Kumar Bolla** (Novartis, Hyderabad, India), **Raghavender Surya Upadhyayula** (Amgen, Hyderabad, India), & **Pratiti Bhadra\*** (CEN-ASAI, Amrita Vishwa Vidyapeetham, Coimbatore, India; `b_pratiti@cb.amrita.edu`)

**100% open-source, four-criterion homology-isolated blood-brain barrier (BBB) peptide benchmarking (`N = 744` linear 5–30 aa L-peptides, 276,396 pairs audited, 0 leaks), a cross-architecture intermediate-layer peak law across `ESM-2 650M`, `ProtT5-XL`, and `ESM-C 600M`, official `iFeature` negative ablation, precision-first wet-lab screening (`0–3` FP), four-regime Leave-Database-Out OOD validation, Mondrian & distance-weighted conformal calibration, an all-33-layer Top-K Sparse Autoencoder causal circuit atlas (`135,168` switches + live `α = 0–50` encoder-only steering + LinearDML/TreeSHAP), and a live interactive web platform (`BrainShuttle-Explorer`).**

[![Manuscript](https://img.shields.io/badge/Manuscript-JCIM_v5_DOCX-7A1F2B?style=for-the-badge)](paper/BrainShuttle_PureBBB_Manuscript_v5.docx)
[![Supporting Info](https://img.shields.io/badge/Supplement-Tables_S1--S21_%2B_Figs_S1--S25-2B455E?style=for-the-badge)](paper/BrainShuttle_PureBBB_Supporting_Information_v5.docx)
[![Live Web App](https://img.shields.io/badge/Live_App-BrainShuttle--Explorer-0F766E?style=for-the-badge&logo=streamlit&logoColor=white)](https://brainshuttle-explorer-189627569441.us-central1.run.app)
[![Datasets](https://img.shields.io/badge/Datasets-N%3D744_SHA256_Locked-1E5631?style=for-the-badge)](data/curated_splits/)
[![All-33-Layer Atlas](https://img.shields.io/badge/Excel_Atlases-135%2C168_SAE_Switches-6D28D9?style=for-the-badge)](paper/)
[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-3776AB?style=for-the-badge&logo=python&logoColor=white)](environment_lock.txt)
[![License: MIT](https://img.shields.io/badge/License-MIT-334155?style=for-the-badge)](LICENSE)

</div>

<p align="center">
  <img src="figures/readme_v5/Scheme1_Editorial_Workflow_v5.png" width="96%" alt="BrainShuttle Four-Stage Leak-Free Experimental Workflow (Editorial v5)"/>
</p>
<p align="center">
  <em><b>Scheme 1. Four-Stage Leak-Free Experimental Workflow (JCIM v5 Editorial Overview).</b> Homology-isolated curation (N = 744, 407 islands), multi-pLM intermediate-layer probing and precision-first conformal triage, all-33-layer Top-K SAE causal patching and live steering, and anti-Goodhart blind verification.</em>
</p>

---

## Visual Walkthrough of Core Scientific Findings (JCIM v5)

### 1. Four-Rule Homology Isolation, 407 Disconnected Islands & Random-CV Leakage Audit
Standard protein splitting tools (`CD-HIT`, `MMseqs2`, `GraphPart`) rely on global alignment alone and miss three real short-peptide leakage pathways: short-inside-long carriers, shared bioactive 5-mers, and reversed retro-peptides. Our four-rule connected-component graph locks all **744 curated linear L-peptides** into **407 disconnected islands** (`Train_CV = 557` across 263 islands, `Val_Cal = 57` across 47 islands, SHA-256 locked `Test_Holdout = 130` across 97 islands) with **0 cross-split edges** across all `276,396` pairs (`111,569` cross-split pairs audited). Leave-rule-out ablation proves Rules 1+2 alone miss **376 direct edges (160 component links)** caught by Rule 3 (5-mer LCS) and **6 unique retro-peptide links** caught by Rule 4, while naive random 5-fold CV inflates pLM AUROC by **`+0.06` to `+0.08`**.

<p align="center">
  <img src="figures/readme_v5/Table_GraphPart_vs_4Rule_Editorial_v5.png" width="94%" alt="Why Standard Splitting Tools Fail: GraphPart vs 4-Rule Short-Peptide Graph"/>
</p>

<p align="center">
  <img src="figures/readme_v5/Fig_407Island_Homology_Network_v5.png" width="94%" alt="Real 744-Peptide Homology Network: 407 Disconnected Islands and Zero Cross-Split Edges"/>
</p>

<p align="center">
  <img src="supplementary_figures/FigS14_4Rule_Ablation_and_RandomCV_Inflation.png" width="94%" alt="4-Rule Homology Ablation and Random-CV Leakage Inflation"/>
</p>
<p align="center">
  <em><b>Data Integrity &amp; Leakage Audit (Main Figure 1; Supporting Figures S12–S15).</b> Top: GraphPart vs. 4-Rule short-peptide comparison. Middle: Realized 407-island network with zero cross-split edges. Bottom: 4-rule ablation and random-CV inflation (+0.06 to +0.08 for pLMs vs. +0.04 for Bio44).</em>
</p>

---

### 2. Cross-Architecture Intermediate-Layer Peak Law, Reconciled Table 3 & Official `iFeature` Negative Control
Across **three independent protein language model families** (`ESM-2 650M`, `ProtT5-XL`, `ESM-C 600M`), BBB discriminative signal peaks in **intermediate transformer layers** (`ESM-2 L7 = 0.81`, `ProtT5-XL L12 = 0.79`, `ESM-C L16 = 0.77`) rather than terminal `[MASK]` layers. On the SHA-256 locked holdout (`n = 130`), **Multi-Station ESM-2 Multimodal**, **Tri-PLM Consensus**, and **Tri-PLM Orthogonal Multimodal** reach **`0.76` AUROC** (`0.73` on `<40%` ID scaffolds, `0.48` calibrated MCC for Multi-Station ESM-2). As an external negative control, 19 peptide-safe descriptor blocks from the official **`iFeature`** package (Chen et al., *Bioinformatics* 2018) scored only **`0.67` (`iFeature-Core 596D`)** and **`0.68` (`iFeature-Full 3,464D`)** vs. **`0.75`** for compact `BioChem-62`, and improved **`0 / 16`** top-model fusions.

| Model Architecture | Inputs / Layers Used | Test AUROC ± Boot SE | 3-Seed SEM | <40% ID | Cal. F1 | Cal. MCC | Test AUPRC | Test Brier |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Static 3D Conformer Control (`ETKDGv3`) | 35 Wimley-White 3D vacuum descriptors | 0.66 ± 0.05 | n/a | 0.57 | 0.59 | 0.26 | 0.56 | 0.23 |
| `iFeature-Core` (External Control, 596D) | 12 peptide-safe `iFeature` blocks (LR+RF+XGB) | 0.67 | n/a | — | 0.53 | 0.26 | 0.55 | 0.22 |
| `iFeature-Full` (External Control, 3,464D) | 19 peptide-safe `iFeature` blocks (LR+RF+XGB) | 0.68 | n/a | — | 0.53 | 0.32 | 0.59 | 0.22 |
| 2D Graph `Edge-MPNN` | Pure 2D all-atom RDKit graph (18D atom + 6D bond) | 0.70 ± 0.05 | 0.008 | 0.60 | 0.57 | 0.34 | 0.64 | 0.21 |
| **Zero-pLM `BioChem-62` Ensemble** | **Bio44 + RDKit Chem18 (62D; LR + CatBoost)** | **0.75 ± 0.05** | **n/a** | **0.71** | **0.66** | **0.39** | **0.66** | **0.19** |
| `ESM-2 650M` (LoRA Fine-Tuned) | Top 4 blocks (`r = 8`, `α = 16`) | 0.69 ± 0.05 | 0.006 | 0.63 | 0.61 | 0.32 | 0.60 | 0.22 |
| `ESM-2 650M` (Terminal L33) | Frozen L33 dense embeddings (1,280D) | 0.74 ± 0.04 | 0.000 | 0.71 | 0.60 | 0.27 | 0.69 | 0.20 |
| `ESM-2` Top-K SAE (Peak Layer) | Frozen peak-layer Top-K SAE (4,096D, `K = 32`) | 0.74 ± 0.05 | 0.005 | 0.67 | 0.58 | 0.31 | 0.63 | 0.20 |
| `ProtT5-XL` (Multi-Station) | Intermediate + deep layers (1,024D) | 0.75 ± 0.04 | n/a | 0.71 | 0.64 | 0.32 | 0.73 | 0.19 |
| **Multi-Station `ESM-2` Multimodal** | **LOFO stack: Bio44/RDKit + ESM-2 L6–8, L24–32 + SAE + LoRA** | **0.76 ± 0.04** | **n/a** | **0.71** | **0.67** | **0.48** | **0.69** | **0.19** |
| **Tri-PLM Consensus** | **LOFO stack: ESM-2 650M + ProtT5-XL + ESM-C 600M** | **0.76 ± 0.04** | **n/a** | **0.73** | **0.65** | **0.40** | **0.73** | **0.19** |
| **Tri-PLM Orthogonal Multimodal** | **LOFO stack: Bio44/RDKit + ESM-2 + SAE + ProtT5 + ESM-C** | **0.76 ± 0.04** | **n/a** | **0.72** | **0.65** | **0.39** | **0.71** | **0.19** |

<p align="center">
  <img src="figures/Fig2_PeakLaw_and_TestGeneralization_v3.png" width="94%" alt="Cross-Architecture Intermediate-Layer Peak Law and Locked Holdout Generalization"/>
</p>

<p align="center">
  <img src="supplementary_figures/FigS16_iFeature_Standalone_and_TopModel_Fusion.png" width="94%" alt="Official iFeature Standalone and Top-Model Logit Fusion Benchmark"/>
</p>
<p align="center">
  <em><b>Main Figure 2 &amp; Supporting Figure S16.</b> Top: Intermediate-layer peak law across ESM-2, ProtT5-XL, and ESM-C and locked holdout generalization. Bottom: Official iFeature negative ablation showing BioChem-62 (0.75) outperforming iFeature-Core (0.67) and iFeature-Full (0.68) with 0/16 fusions improved.</em>
</p>

---

### 3. Precision-First Wet-Lab Triage (`0–3` FP) & Covariate-Shift Conformal Calibration
Tuning precision-first operating points strictly inside training CV cuts unseen false positives across 78 holdout negatives from 12–15 down to **0–3 FP**: **`ProtT5-XL` at `Prec90` reaches `100.0%` PPV (`9 TP / 0 FP`)**, **`ESM-2 + Soft-APD3` at `Prec85` delivers `87.0%` PPV (`20 TP / 3 FP`)**, and **`ProtT5-XL F0.5` reaches `24 TP / 4 FP` (`85.7%` PPV)**. Under low-homology shift (`<40%` ID, `n = 89`), **Mondrian and Mondrian + Distance-Weighted conformal calibration** restore **`0.89–0.91` empirical coverage** without touching the locked test set.

<p align="center">
  <img src="figures/Fig3_PrecisionFirst_and_CircuitShift_v3.png" width="94%" alt="Precision-First Wet-Lab Screening Frontier and Legacy vs Clean Causal Shift"/>
</p>

<p align="center">
  <img src="figures/Fig8_DistanceWeighted_Conformal_v4.png" width="94%" alt="Mondrian and Distance-Weighted Covariate-Shift Conformal Calibration (Main Figure 4)"/>
</p>
<p align="center">
  <em><b>Main Figures 3 &amp; 4.</b> Top: Precision-first synthesis triage (0–3 FP) and legacy-to-clean causal rewiring. Bottom: Mondrian and distance-weighted covariate-shift conformal coverage restoration on low-homology (&lt;40% ID) scaffolds.</em>
</p>

---

### 4. All-33-Layer Top-K SAEs, Grouped-Switch Fix & Split-Band Polysemanticity
Auditing all **135,168 Top-K SAE switches** (`K = 32`, `99.2%` sparse) across all 33 layers of `ESM-2 650M` separates passive length thermometers (`2/33` layers) from two causally persistent thermostats: the **Acidic Asp/Glu Rejection Brake (`L28 #3152`, `17/33` layers, `C_exc = 0.83`, `96.9%` non-BBB)** and **2-Cys Disulfide Loops (`L27 #588` + Attention Head `L30H4`, `12/33` layers, `4.08×` Cys↔Cys attention)**.

Our v5 audit further resolved grouped-SAE regression and polysemanticity across all 33 layers:
- **Grouped-SAE Root-Cause Fix (`Fig S17–S18`):** An earlier drop on Acidic D/E L26 (`0.81 → 0.50`) was caused by `StandardScaler` exploding rare switches active on `<5` peptides (`|z|` up to `133–245`). Dropping standardization with `min_active ≥ 10` restores and beats single-switch accuracy across **8/8 concepts** (`0.86` Ridge, `0.88` Random Forest).
- **Two Split-Band Polysemanticity Audits (`Fig S19–S20`):** Inside `0.30 ≤ |r| < 0.70` (`n = 5,335`), switches split into `47.2%` mono, `23.0%` dual, and `29.8%` 3+ phenomena; inside **`0.70 ≤ |r| ≤ 1.00` (`n = 176`), `176 / 176` (`100.0%`) are strictly monosemantic** along the diagonal with zero off-diagonal overlaps.
- **3-Seed Top-K Sparsity Sweep (`k = 16, 32, 64`, `Fig S23`):** Higher `k` lifts unseen test `R²` (`L7: 0.29 → 0.38`; `L26–L29: 0.55–0.60 → 0.62–0.65`) while preserving `L7` as peak purity margin (`0.13–0.14`), with near-ceiling `0.99` train `R²` documenting expected finite-sample overfitting.

<p align="center">
  <img src="figures/Fig4_All33_Causal_Circuits_v3.png" width="94%" alt="All-33-Layer SAE Dynamics, Causal Necessity, Orthogonal Steering, and Cross-Scale Audit (Main Figure 5)"/>
</p>

<p align="center">
  <img src="supplementary_figures/FigS18_GroupedSAE_8Concept_Unstandardized_Rule.png" width="94%" alt="8-Concept Comparison of Single Switch vs Old Bundle vs Pruned Unstandardized Rule"/>
</p>

<p align="center">
  <img src="supplementary_figures/FigS20_Polysemanticity_HighPurity_Band_070_to_100.png" width="94%" alt="High-Purity Polysemanticity Band (0.70 to 1.00): 176/176 Strictly Diagonal"/>
</p>

---

### 5. Encoder-Only Live Steering (`α = 0–50`, Zero AA Changes), Observational LinearDML & Exact TreeSHAP
We draw a strict methodological boundary between **encoder-only diagnostic activation steering** (Paper 1: `model.esm(...)`, zero `[MASK]`, zero `lm_head`, **zero amino acids changed**) and **masked-language de novo generation** (Paper 3: `[MASK]` + `lm_head` writing novel sequences). Because live ESM-2 residue-stream L2 norms grow steeply with depth (`L4 = 115`, `L16 = 232`, `L28 = 412`, `L32 = 714`), scaling to `α = 50` (a gentle `7.0%` of `||h_L32||`) lifts L32 orthogonalized median `P(BBB+)` from `0.26 → 0.59` and flips **`45.8%`** of `n = 96` initially negative peptides (`76.0%` raw CAA vs. `2.1%` random control, `p = 1.00 × 10⁻³`), while extreme poly-acidic negatives resist (`0.01 → 0.03`). Cross-fitted **LinearDML** (`3/3` refutations passed) confirms causal effects for **Arg/Trp (`+0.44`)** and **Acidic D/E (`−0.18`)**, while exact **TreeSHAP** shows `SAE-32` cuts length-proxy split hijacking **`2.4×`** relative to `PCA-32` (`18.4%` vs. `43.6%`).

<p align="center">
  <img src="figures/readme_v5/Scheme_Diagnostic_vs_Generative_Steering_v5.png" width="94%" alt="Diagnostic Activation Steering vs Generative De Novo Design (Editorial v5)"/>
</p>

<p align="center">
  <img src="supplementary_figures/FigS21_LiveSteering_Alpha_DoseResponse_Cohort.png" width="94%" alt="Live Encoder-Only Steering Dose-Response Across Alpha = 0 to 50"/>
</p>

<p align="center">
  <img src="supplementary_figures/FigS25_LinearDML_Causality_and_Exact_TreeSHAP.png" width="94%" alt="Cross-Fitted LinearDML Observational Causality and Exact TreeSHAP"/>
</p>

---

### 6. Cross-Source Leave-Database-Out (LDO) OOD Stress Test (Main Figure 8)
Although handcrafted `BioChem-62` nearly matches pLMs on mixed holdout (`0.75` vs. `0.76`), **four zero-cluster-leakage Leave-Database-Out holdouts** (`B3Pdb`, `DeepB3P3`, `Non-DeepB3P3`, `Non-B3Pred`) prove why orthogonal language models are essential: **`Bio44 + Chem18` collapses to `0.48` AUROC (`MCC = −0.004`) on unseen `Non-B3Pred` peptides**, whereas **`Tri-PLM Orthogonal Consensus` and `Grand Multimodal Stack` preserve `0.70` mean LDO AUROC (`+0.15` on `Non-B3Pred`) and lowest calibration error (`0.24` Brier)**.

<p align="center">
  <img src="figures/Fig7_LDO_CrossSource_OOD_v4.png" width="94%" alt="Four-Regime Zero-Cluster-Leakage Cross-Source Leave-Database-Out OOD Stress Test (Main Figure 8)"/>
</p>

---

## Live Interactive Platform: `BrainShuttle-Explorer`

**Live Google Cloud Run App (Mobile-Responsive, Zero-GPU Serverless CPU):** [https://brainshuttle-explorer-189627569441.us-central1.run.app](https://brainshuttle-explorer-189627569441.us-central1.run.app)

- **Tab 1 — Live Triage & Mutation Lab:** Browse all **744 curated dataset peptides** or paste any 5–30 aa sequence; toggle **5 white-box circuit counterfactuals** with cumulative horizontal alignment, 62-descriptor log-odds attribution, Mondrian 90% conformal sets, and **RDKit `ETKDGv3 + MMFF94` 3D viewing** with explicit `S–S` disulfide bonds.
- **Tab 2 — 33-Layer Causal Circuits:** Trace any biophysical/RDKit property across all 33 layers of `ESM-2 650M`.
- **Tab 3 — LDO & Conformal Diagnostics:** Interactive Leave-Database-Out OOD and low-homology conformal Pareto charts.
- **Tab 4 — De Novo Masked Synthesis & 3D Viewer:** 3-step interactive masked peptide design with live 3D rendering.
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
├── paper/                      # JCIM v5 & v4 Manuscript DOCX, Supporting Information DOCX, and Excel SAE Atlases (S1, S2)
├── data/curated_splits/        # SHA-256 locked train_cv (557), val_cal (57), test_holdout (130), and lock manifests
├── scripts/                    # Reproducible curation, multi-pLM, iFeature, LDO OOD, conformal, SAE, steering & DML scripts
├── figures/                    # 300-DPI main manuscript figures, editorial v5 PPT-style showcase visuals, and TOC graphic
├── supplementary_figures/      # Complete 300-DPI supporting figures (Figures S1–S25) and Schemes S1–S4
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
  author  = {Bolla, Bharath Kumar and Upadhyayula, Raghavender Surya and Bhadra, Pratiti},
  year    = {2026},
  note    = {Code, homology-isolated splits, 33-layer SAE atlases, and live BrainShuttle-Explorer at https://github.com/bharathbolla/BrainShuttle-PureBBB}
}
```

## License
Released under the [MIT License](LICENSE).
