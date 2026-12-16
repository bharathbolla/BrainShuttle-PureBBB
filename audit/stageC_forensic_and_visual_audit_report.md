# Stage C (`P1–P7` All-33-Layer Mechanistic Suite) & `M8/M9` Architecture Hostile Forensic and Visual Audit Report

- **Code & Log Auditor (`forensic-code-log-auditor`):** `7a4b0fea-5ae8-462e-b190-adf7f51f9743` — **Pass 2 Verdict: `PASS_CLEAN` (`0 HIGH, 0 MEDIUM, 0 LOW`)**
- **Figure & Legend Scope Auditor (`figure-legend-scope-auditor`):** `0f8d8a8d-009c-474d-98ff-c4eec352ead2` — **Pass 2 Verdict: `PASS_CLEAN` (`VERDICT: FIGURES_CLEAN`, `0 HIGH, 0 MEDIUM, 0 LOW`)**

---

## 1. Verified Forensic Code & Log Invariants (`F01–F09`)

| ID | Audit Item | Status | Verification Summary |
| :--- | :--- | :---: | :--- |
| **F01** | Canonical Boman (2003) Free-Energy Solubility Scale | **PASS** | `Boman_Index` computed programmatically from canonical Boman (2003) free-energy scale (`r = -0.9165 < 0.96` vs. `Mean_Hydropathy`), peaking at `L29` (`C_exc = 0.5519`, `8/33` layers `> p95`, mean `RMG = +0.8494`). |
| **F02 / V01–V03** | `fig_stageC_all33_p1_to_p7_mechanistic_atlas.png` Typography & Symmetry | **PASS** | 3-line symmetric x-axis labels in Panel (f) (`8M: SAE L3 | Cys L3 vs Final L6`, `35M: SAE L4 | Cys L4 vs Final L12`, `150M: SAE L12 | Cys L12 vs Final L30`, `650M: SAE L28 | Cys L7 vs Final L33`), expanded Panel (a) y-axis headroom (`ylim = [-0.02, 1.12]`), pure `#000000` on `#ffffff` at `300 DPI`. |
| **F03 / V04** | `M9_MultiStation_GrandMultimodal` Split-Conformal Coverage & `fig_m8_m9_grand_multimodal_architecture.png` | **PASS** | `M9` computes its own exact finite-sample `Val_Cal` quantiles (`q_marginal = 0.707971, q_mondrian_0 = 0.59099, q_mondrian_1 = 0.846959`), achieving `93.08%` (`0.931`) Mondrian coverage on locked `Test_Holdout`. |
| **F04** | Module `P5` `<40%` Global Identity Slice (`n = 79`) Circuit Transfer | **PASS** | Records `test_hom_lt40_auroc`, `delta_p_test_hom_lt40`, and `circuit_gen_hom_lt40` across all 10 evaluated depths (`L1–L33`). |
| **F05** | Module `P3` Within-Class (`30 Pos / 30 Neg`) Stratified Paired Bootstrap | **PASS** | Uses exact 30/30 class-stratified paired bootstrap (`2,000` replicates) across all 8 depth regimes (`L6–L32`). |
| **F06–F09** | Directory Isolation (`Folders 01–10` Untouched), `test_evaluation_results.json` SHA-256 Lock & `89/89` Runtime Assertions | **PASS** | `0` files modified outside `11_Expanded_PureBBB_5to30_Protocol/`; `test_evaluation_results.json` SHA-256 `0b738e7653a243448a33598eb203f4133c802606b57c6ebf83757d744b9c282e` immutable; `89/89` runtime reset assertions verified. |
