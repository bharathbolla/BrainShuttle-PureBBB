# Stage B Option B Forensic Code, Run-Log & Metric Audit Report

- **Scope:** `BrainShuttle_Research/11_Expanded_PureBBB_5to30_Protocol/` (100% isolated; zero legacy files modified in Folders 01–10)
- **Final Release Verdict:** **`PASS_CLEAN` (`0 HIGH`, `0 MEDIUM`, `0 LOW` blocking defects)**
- **Audited Artifacts:**
  - `results/locked_M9_M10_baseline_manifest.json` (8 cryptographic SHA-256 locks verified pre-run, post-run, and out-of-process; Gate C `test_evaluation_results.json` SHA-256 `0b738e7653a243448a33598eb203f4133c802606b57c6ebf83757d744b9c282e` untouched)
  - `scripts/extract_stageB_optionB_orthogonal_plms.py` (`data/feature_cache/stageB_optionB_orthogonal_plms_meta.json`)
  - `scripts/extract_stageB_optionB_3d_ww_biophysics.py` (`data/feature_cache/stageB_optionB_bio3d_ww35_meta.json`)
  - `scripts/run_stageB_optionB_orthogonal_multimodal.py`
  - `logs/stageB_optionB_run.log`
  - `results/stageB_optionB_orthogonal_multimodal_results.json` (`runtime_assertions_verified = 90`, `elapsed_sec = 1008.4s`)

## 3-Pass Hostile Audit Remediation Chain

| Pass | Auditor Subagent | Verdict | Findings & Resolution |
| :--- | :--- | :---: | :--- |
| **Pass 1** | `forensic-code-log-auditor` (`09fa02fb-9599-4b63-9752-c56bc40e78d0`) | `BLOCK_RELEASE` | Flagged **2 HIGH** (`F01` silent `n=130` `<40%` ID fallback; `F02` `Val_Cal` vs `Test_Holdout` Platt-logit scale mismatch on frozen Stage B views), **3 MEDIUM** (`F03` Bio3D length scaling disclosure & residualization; `F04` Arg `=NH`, His `n`, carboxylate `O` SMARTS omissions; `F05` missing paired cluster-block bootstrap & negative-ablation tagging), and **3 LOW** (`F06–F08`). |
| **Pass 2** | `forensic-code-log-auditor` (`b018c52b-42ca-4b1d-88b9-88d635e95c75`) | `BLOCK_RELEASE` | Certified `F01`, `F02`, `F03`, `F05`, `F06–F08`, and 100% Log-to-JSON parity **PASS**. Caught **1 residual MEDIUM** (`F04-R1`: unconstrained `OX2H` in `pat_acid_o` matched Ser/Thr/Tyr `-OH` oxygens) and **1 LOW wording note** (`F05-L1`). |
| **Pass 3** | `forensic-code-log-auditor` (`dffd4f51-5e80-42ca-87d1-66d80c62c1f4`) | **`PASS_CLEAN`** | Verified carboxylate-constrained SMARTS `[$([OX2H,OX1-][CX3]=[OX1]),$([OX1]=[CX3][OX2H,OX1-])]` across all 12 unit-tested counterexamples (`AR, AK, AH, AP, AN, AQ, AW, AS, AT, AY, AD, AE`), re-extracted `Bio3D_WW35` (`1306.8s`), broadened `conformal_undercoverage_note` (`F05-L1`), and certified **120/120 exact Log-to-JSON metric parity** (`Assertions=90`, `elapsed_sec=1008.4s`) with **0 HIGH / 0 MEDIUM** defects remaining. |

## Scientific Conclusion
Option B is certified as an **`exploratory_post_gateC_negative_ablation`**:
- Locked **`M9_MultiStation_GrandMultimodal`** remains the #1 full-dataset champion (`Test F1 = 0.6667`, `MCC = 0.4778`, `HNeg Spec = 61.1%`, `Test AUROC = 0.7601`), locked **`Station3_Consensus_L24_L32`** remains #1 for full-set `Test AUROC` (`0.7727`), and locked **`M10_Mechanistic_MultiStation_GrandStack`** remains #1 for selective Conformal Singleton prediction (`Singleton F1 = 0.8302`).
- Option B delivered two genuine mechanistic/subgroup insights: (1) **cross-architecture universality of the intermediate-layer peak law** across ESM-2 (`L28/33`), ProtT5-XL (`L12/24`), and ESM-C 600M (`L16/36`), and (2) modest gains on the hardest ultra-strict **`<40%` homology slice (`n = 79`, `30 pos`)**, where `B4_TriPLM_Orthogonal_Consensus` reached **`0.7286` AUROC** (`+0.0204` over `M9`'s `0.7082` and `+0.0300` over `M8`'s `0.6986`).
