# Hostile Fresh-Context Audit Ledger: Protocol 7.2 (`BrainShuttle-Gen`), 5-Tab Excel Workbook, Full 9-Chapter Guide `v2` & Additional Experiments (`P1–P7`)

**Target Directory:** `BrainShuttle_Research/11_Expanded_PureBBB_5to30_Protocol/`  
**Audit Date:** 2026-11-24  
**Auditor:** Fresh-Context `Hostile Protocol 7.2 and 9-Chapter Guide v2 Auditor` (`research` subagent `ff1758fb`)  
**Final Verdict:** **`VERDICT: PASS_CLEAN`** (**0 High, 0 Medium, 0 Low blocking defects**)

---

## Verified Audit Ledger (`G01–G11`)

| Gate | Audit Domain | Status | Verified Resolution & Evidence |
| :--- | :--- | :---: | :--- |
| **G01** | Cryptographic Locks & Isolation | **PASS** | `results/test_evaluation_results.json` SHA-256 = `0b738e7653a243448a33598eb203f4133c802606b57c6ebf83757d744b9c282e` (exact match). All 8/8 locks in `locked_M9_M10_baseline_manifest.json` pass; 0 project files modified outside Folder 11. |
| **G02** | Frozen Oracle Isolation & OOF Parity | **PASS** | Trained strictly on `Train_CV (n=557)` + purged `CycPeptMPDB/APD3` (`0` `Val_Cal`/`Test_Holdout` fitting); `C2a`, `C2b`, and blind `B1_ProtT5` match archived OOF to `max_abs_diff = 0.00e+00`; `C1b` verified `r = 0.978474`, `auc_diff = 0.00455`. |
| **G03** | Anti-Goodhart & Design-Time Novelty Isolation | **PASS** | `brainshuttle_gen_blind_prott5_oracle.joblib` never accessed during candidate generation; loaded strictly post-generation after freeing `ESM-2`. Design-time `NoveltyBarrier` uses strictly `train_cv.csv` ONLY. |
| **G04** | Exact `L30H4` Disulfide Attention Indexing | **PASS** | Indexes exact `out.attentions[30][0, 4, 1:1+L, 1:1+L]` (`block_0idx=30, head=4`); independent recomputation confirms Family B (`n=250`) mean `L30H4 = 3.8649×`. |
| **G05** | Independent Data, Novelty & Pairwise Diversity | **PASS** | `N = 1,250` unique canonical sequences (`5 × 250`), `0` initiator-M, `0` exact/retro/`5-mer` hits vs. `train_cv.csv`. Top-24 (`n=24`): `max_train_gid = 0.4615 < 0.50`, `max_test_gid = 0.4286 < 0.50`, `max_pairwise_gid = 0.3846 < 0.50` across all 276 pairs; `18/24` Blind `ProtT5 Prec90`, `23/24` Triple Consensus, `24/24` SPPS `CLEAN`. |
| **G06** | 3D Structure & PyMOL Script | **PASS** | `structures/BSG2_09_WCFRPSFRSCA_3d.pdb` (`16,797` B) parses to `WCFRPSFRSCA` with `CYS2 SG–CYS10 SG = 2.0552 Å` (`2.06 Å`); `visualize_BSG2_09_in_pymol.pml` verified valid. |
| **G07** | Protocol 7.2 Dossier Parity | **PASS** | `manuscripts/BrainShuttle_Gen_Protocol72_DeNovo_Design_and_WetLab_Shortlist_2026.md` & `.docx`: 3/3 image links resolve, 0 mismatches across all 24 rows & 5 arms, honest in-silico caveats verified. |
| **G08** | Full 9-Chapter Guide `v2` Parity | **PASS** | `manuscripts/BrainShuttle_Visual_Illustrated_Guide_to_ESM2_Biophysics_and_Synergy_Expanded_N744_2026_v2.md` & `.docx` (`22.6 MB`): 22/22 image links resolve; Pass-1 `MEDIUM` discrepancies (`Purity peak L3 |r| = 0.7686` and P5 depths `L1, L4, L6, L8, L12, L16, L20, L24, L28, L33`) fixed and Pass-2 verified in both `.md` and `.docx`. |
| **G09–G10** | Visual Figure Audit (4 New 300-DPI Plates) | **PASS** | All 4 new 300-DPI PNGs visually inspected via `read_file`: `#000000` pitch-black typography, 0 clipping/collisions, 100% JSON/CSV-to-chart parity. |
| **G11** | 5-Tab Color-Coded Excel & Additional Experiments (`P1–P7`) | **PASS** | `BrainShuttle_Gen_All1250_Peptides_Probabilities_and_Top24_Shortlist.xlsx` verified in both `manuscripts/` and `results/` (`max |diff| = 0.0` vs CSVs across all 1,250 rows & 5 tabs, `1,250/1,250` driver & explanation strings populated). `Causal_BrainShuttle_Additional_Experiments_Beyond_Circuit_Mapping_Expanded_N744_2026.md` & `.docx` verified with 0 table mismatches and accurate `P7` cross-scale summary bullet. |
