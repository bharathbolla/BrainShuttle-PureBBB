# BrainShuttle: Zero-Leakage Blood-Brain Barrier Peptide Prediction, Conformal Triage & 33-Layer Causal Circuit Discovery

[![License: MIT](https://img.shields.io/badge/License-MIT-009E73.svg)](LICENSE)
[![Python 3.11](https://img.shields.io/badge/Python-3.11-0072B2.svg)](environment_lock.txt)
[![Live Web App](https://img.shields.io/badge/Live_App-BrainShuttle--Explorer-E69F00.svg)](https://brainshuttle-explorer-189627569441.us-central1.run.app)

**Live Interactive Web App:** [https://brainshuttle-explorer-189627569441.us-central1.run.app](https://brainshuttle-explorer-189627569441.us-central1.run.app)

Official reproducible code, SHA-256-locked homology-isolated datasets (`N = 744` linear 5-30 AA pure-BBB peptides), verified JSON benchmarks, `JCIM_Submission_v4` manuscript & SI (`paper/`), and interactive **BrainShuttle-Explorer** web application.

## Key Scientific Contributions
1. **Strict 4-Criterion Zero-Leakage Benchmark (`N = 744`):** Connected-component homology isolation (`<50%` global identity, `<80%` semi-global identity, `0` shared 5-mers, retro-inverso barrier) across `Train_CV (557)`, `Val_Cal (57)`, and `Test_Holdout (130)`.
2. **Cross-Architecture Intermediate-Layer Peak Law:** Across `ESM-2 650M`, `ProtT5-XL`, and `ESM-C 600M`, BBB discriminative signal peaks in intermediate layers rather than final masked-language-modeling heads.
3. **Cross-Source Leave-Database-Out (LDO) OOD Stress Test:** Zero-cluster-leakage generalization across held-out `B3Pdb`, `DeepB3P3`, `Non-DeepB3P3`, and `Non-B3Pred` cohorts (`scripts/run_leave_source_out_ood.py`).
4. **Mondrian & Distance-Weighted Conformal Calibration:** Finite-sample conformal sets calibrated on `Val_Cal` restoring `89.9%–90.8%` coverage on `<40%` low-homology peptides (`scripts/run_distance_weighted_conformal.py`).
5. **All-33-Layer White-Box Causal Circuit Atlas:** `135,168` Top-K SAE switches isolating the dominant Acidic D/E Brake (`L28 #3152`), 2-Cys Disulfide Loop (`L27 #588` + Attention Head `L30H4`), and Arg/Trp Anchor (`L29 #3346`).

## Quick Start: Launch BrainShuttle-Explorer Locally
```bash
pip install -r app/requirements.txt
streamlit run app/brainshuttle_explorer.py
```

## Deploy to Google Cloud Run (Zero-GPU CPU Container)
```bash
cd app
gcloud run deploy brainshuttle-explorer --source . --region us-central1 --allow-unauthenticated
```

## Repository Structure
- `data/curated_splits/` — SHA-256 locked `train_cv.csv`, `val_cal.csv`, `test_holdout.csv`
- `scripts/` — Reproducible curation, multi-pLM training, LDO OOD, conformal calibration, and 33-layer SAE scripts
- `results/` — Audited JSON & CSV metric artifacts
- `app/` — Self-contained `BrainShuttle-Explorer` Streamlit app, pre-built `joblib` bundle, `Dockerfile`
- `figures/` — 300-DPI publication figures
