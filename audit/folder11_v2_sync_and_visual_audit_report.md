# Hostile Fresh-Context Audit Ledger: Folder 11 v2 Deliverables

**Target Directory:** `BrainShuttle_Research/11_Expanded_PureBBB_5to30_Protocol/`  
**Audit Date:** 2026-11-24  
**Auditor:** Fresh-Context `Hostile Folder 11 v2 Sync and Visual Auditor` (`research` subagent)  
**Pass-1 Verdict:** `DEFECTS_FOUND` (5 High, 1 Medium, 2 Low; 4 Pass)  
**Pass-2 Verdict:** **`PASS_CLEAN`** (**0 High, 0 Medium, 0 Low open defects**)

---

## Final Pass-2 Verified Ledger (`S01–S12`)

| Check ID | Scope | Pass-1 Finding | Pass-2 Resolution & Verification | Status |
| :--- | :--- | :--- | :--- | :---: |
| **S01** | Immutable Test JSON SHA-256 Lock | `0b738e7653a243448a33598eb203f4133c802606b57c6ebf83757d744b9c282e` verified | Re-confirmed exact SHA-256 match and zero non-lock modifications outside Folder 11 | **PASS** |
| **S02** | Persisted Stage C SAE Bundle | `checkpoints/stageC_sae/stageC_all33_sae_bundle.pt` (`1,385,351,850` B) present | Verified intact (`1.29 GiB / 1.39 GB / 1,321 MiB`) | **PASS** |
| **S03** | Directory Isolation & Asset Links | Zero external writes; 8/8 Visual Guide & 6/6 Manuscript v2 links resolve inside Folder 11 | Re-verified clean | **PASS** |
| **S04** | 11-Row Biophysical Tables & Table S2 | 100% parity across 11-row tables, both table PNGs, and all `33 × 6` Table S2 cells | Re-verified clean | **PASS** |
| **S05** | `M8/M9` F1-Mode Baseline Parity (`HIGH`) | Hardcoded `M9 F1-Mode (Legacy): 71.2% (37 TP, 15 FP)` on Fig 5A, prose & video Scene 4 | Replaced programmatically with exact `M8 F1-Mode (Gate C): 67.4% (31 TP, 15 FP)` and `M9 F1-Mode (Locked): 72.7% (32 TP, 12 FP)` across scripts, Fig 5A, Manuscript v2, and Video Scene 4 | **PASS** |
| **S06** | `C1b` Abstract Claims (`HIGH`) | Claimed all-time MCC high (`0.4542`) and beat control "across every metric" | Reconciled in Manuscript v2 Abstract: all-time highs strictly on calibrated Test F1 (`0.6847`) and `<40%` ID AUROC (`0.7381`); MCC ranked accurately behind `M9_ScaleConsistent` (`0.4778`) and `B1_ProtT5 F_0.5` (`0.4889`); nominal p-values & `neutral_acidic_pos_recall` disclosed | **PASS** |
| **S07** | Mandatory Conformal Under-Coverage Disclosure (`HIGH`) | Missing empirical `< 90.0%` coverage disclosure in all 3 manuscripts | Added programmatic Split-Conformal Coverage & Finite-Sample Distribution Shift Disclosure to all 3 manuscripts (`M8`, `M9`, `M10`, `C1b`, `M12c` exact JSON numbers) | **PASS** |
| **S08** | Cross-Architecture Peak Law Text vs. Fig 4A (`HIGH`) | Text/caption cited `ESM-2 L28` while Fig 4A plotted primary peak `ESM-2 L7 (21% depth, 0.812)` | Fully reconciled across Abstract, Fig 4 caption, and Fig 4A (`ESM-2 L7/33` primary OOF `0.8122` + secondary deep plateau `L24–L28`, `ProtT5-XL L12`, `ESM-C L16`) | **PASS** |
| **S09** | Fig 4A Visual Collision Audit (`HIGH`) | `ESM-2 L7`, `ESM-C L16`, and bottom-left legend overlapped curves | Visually verified clean via `read_file`: boxed callouts in open whitespace, legend clear below `y = 0.70`, `Final Layer Drop` clear below curve, `#000000` typography | **PASS** |
| **S10** | Table S1 Integer Precision Rounding (`MEDIUM`) | Banker's rounding on pre-rounded `0.8235` produced `82.3%` instead of `82.4%` for `14/17` | Computed directly from integer `100.0 * tp / (tp + fp)` -> verified `82.4% (14/3)` on both `B1_ProtT5 Prec85` and `C2b_SoftAPD3 Prec90` | **PASS** |
| **S11** | Checkpoint Size Unit Accuracy (`LOW`) | Reported `1.32 GB` instead of `1.29 GiB / 1.39 GB` | Computed programmatically from `stat().st_size`: `1.29 GiB (1.39 GB / 1321 MiB)` | **PASS** |
| **S12** | Minor Visual Polish (`LOW`) | `YlGnBu` `0.0` labeled `White`; missing `%` on Panel B means; overlapping `(0 FP, 100%)` markers | Updated to `Lightest Yellow = Exact 0.0`, appended `%` to percentage means (`4.82%`, `36.60%`), and framed `(0 FP, 100.0%)` with hollow purple diamond around red star | **PASS** |
