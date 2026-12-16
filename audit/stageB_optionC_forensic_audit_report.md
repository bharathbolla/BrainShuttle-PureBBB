# Stage B Option C Forensic Code, Run-Log & Metric Audit Report

- **Scope:** `BrainShuttle_Research/11_Expanded_PureBBB_5to30_Protocol/` (100% isolated; zero legacy files modified in Folders 01–10)
- **Final Release Verdict:** **`PASS_CLEAN` (`0 HIGH`, `0 MEDIUM`, `0 LOW` blocking defects)**
- **Audited Artifacts:**
  - `data/raw_sources/optionC/optionC_raw_download_manifest.json` (`CycPeptMPDB_Peptide_All.csv` `7,451` rows; `naturalAMPs_APD2024a.fasta` `3,306` peptides)
  - `scripts/prepare_stageB_optionC_external_corpora.py` (`data/feature_cache/stageB_optionC_curation_audit.json`, `logs/stageB_optionC_curation.log`)
  - `scripts/run_stageB_optionC_biophysical_transfer.py` (`logs/stageB_optionC_run.log`, `results/stageB_optionC_biophysical_transfer_results.json`)
  - `results/locked_M9_M10_baseline_manifest.json` (8/8 SHA-256 locks verified pre-run, post-run, and out-of-process)

## 2-Pass Hostile Audit Remediation Chain

| Pass | Auditor Subagent | Verdict | Findings & Resolution |
| :--- | :--- | :---: | :--- |
| **Pass 1** | `forensic-code-log-auditor` (`657bd71d-d503-47dd-9da4-86b93aae45a3`) | `BLOCK_RELEASE` | Verified **0 `Val_Cal`/`Test_Holdout` leakage**, **100% leak-free `C1b_CycPept_Transfer_BioChem`**, **`f_val_cal == f_test`**, and **100% Log-to-JSON parity**. Flagged **1 HIGH** (`F01`: global class-asymmetric `APD3` Train_CV purge prior to CV splitting), **3 MEDIUM** (`F02`: `;R0` in `PAT_NME_AMIDE` zeroing macrocyclic backbone N-Me amides; `F03`: missing matched `Bio44+Chem18`-only control for `C1b`; `F04`: exploratory statistical significance framing), and **2 LOW** (`F05`: coordinate-wise averaging of 3 unaligned `CycPeptNet` seeds; `F06`: `M8` runtime parity assert, `partial_ratio` docs, subgroup denominators). |
| **Pass 2** | `forensic-code-log-auditor` (`611f32ce-26dc-412b-a8d1-e49ff095b058`) | **`PASS_CLEAN`** | Verified all `F01–F06` closed: eval-only symmetric `APD3` purge (`1,709` kept, max eval ID `0.4762`, `partial_ratio 77.78%`) + strictly fold-local symmetric `tr U va` (`itr U iva`) purge & train-positive length weighting (`mean kept = 1,394.0`); `PAT_NME_AMIDE` fixed (`17` implicit-H SMARTS tests incl. macrocyclic `cyclo(Ala-NMeGly)` and Proline rejection); matched `C1b_Control_Bio44_Chem18_Only` paired ablation executed (`dAUROC = +0.0145`, `p_strat = 0.063`, `p_clust = 0.173`; `dF1 = +0.0235`); 3-seed concatenated `Z_cyc192` before fold-local SVD; `M8`/`M9` parity asserts; explicit subgroup denominators; `81/81` runtime assertions & **100% Log-to-JSON parity across all 9 tracks**. |

## Scientific Conclusion
Option C is certified as an **`exploratory_post_gateC_transfer_ablation`**:
- **Strongest Directional Breakthrough (`C1b_CycPept_Transfer_BioChem`, ZERO protein language model):** Adding `7,334` CycPeptMPDB experimental $\log P_{\text{app}}$ transfer features on top of `Bio44 + Chem18` delivered **new all-time study highs** for **full-set Test F1 (`0.6847` vs `0.6612` matched control / `0.6667` locked `M9` / `0.6327` `M8`)** and **ultra-strict `<40%` ID AUROC (`0.7381` vs `0.7143` matched control / `0.7082` locked `M9` / `0.6986` `M8`)**, with **Test AUROC `0.7641` (`+0.0145` vs matched control, `p_strat = 0.063`)**, **MCC `0.4542` (`+0.0641` vs matched control)**, **`91.5%` Mondrian coverage**, and **`0.8197` Singleton F1** — while honestly disclosing that none of the positive deltas vs locked `M8`/`M9` cross `p < 0.05` on `n = 130` (`97` clusters) and `C1b` trades off Hard-Negative Specificity (`38.9%` vs `61.1%` in `M9`).
- **Dual Transfer & Grand Stack (`C3_DualTransfer_Only` & `M12c_OptionC_TriPLM_DualTransfer`):** `C3_DualTransfer_Only` reached **`0.7660` Test AUROC / `0.6724` Test F1** (also edging past `M9`'s `0.6667` F1) and **`60.0%` Neutral/Acidic passive shuttle recall** (`+16.7 pp` over `M8`/`M9`), while `M12c` reached the highest multimodal stack Test AUROC (**`0.7673`**, `+0.0207` over `M8`).
- **Locked Primary Champions Preserved:** Locked **`M9`** (`MCC = 0.4778`, `HNeg Spec = 61.1%`, `F1 = 0.6667`), **`Station3`** (`Test AUROC = 0.7727`), and **`M10`** (`Conformal Singleton F1 = 0.8302`) remain our immutable pre-registered/locked primary references.
