# Precision-First / Low-False-Positive Optimization Forensic Audit Report

- **Scope:** `BrainShuttle_Research/11_Expanded_PureBBB_5to30_Protocol/` (100% isolated; 8/8 SHA-256 baseline locks intact)
- **Auditor:** Fresh-context `forensic-code-log-auditor` (`40784874-46f5-42c7-aa3a-fe194442b34d`)
- **Verdict:** **`PASS_WITH_CAVEATS`** (`0 HIGH`, `1 MEDIUM` counter hygiene note `F01`, `4 LOW` disclosure notes `F02–F05`; **0 data leakage**, **0 scale mismatch**, **100% Log-to-JSON parity across all 13 models**)

## Key Verified Checks
- **P01 (Zero Leakage):** All thresholds (`th_f05`, `th_p85`, `th_p90`), `M13` asymmetric 3×-FP / 4×-HardNeg LOFO weights, and `platt_m13` were fitted strictly on `Train_CV` (`n=557`); `q0_90` and `q0_95` conformal positive gates were fitted strictly on untouched `Val_Cal` (`n=57`, `n0=34` negatives). Zero `Test_Holdout` peeking.
- **P02 (Scale Consistency):** All 13 models verified strictly `f_val_cal(x) == f_test(x)`.
- **P03 (100% Log-to-JSON Parity):** Exact parity across all 13 models between `logs/stageB_precision_first_lowfp.log` and `results/stageB_precision_first_lowfp_results.json`.

## Transparent Caveats Disclosed (F01–F05)
1. **Runtime Assert Count (`F01`):** Script logged `Assertions=29` including 5 loop counters inside `M13`'s LOFO loop without an explicit `assert` statement; true executed `assert` statements = `25` (including all 8 pre-run and 8 post-run SHA-256 baseline locks, row-order parity, `<40%` ID counts, and 5 outer-fold cluster disjointness assertions).
2. **Conformal Order-Statistic Behavior (`F02`):** At `Val_Cal` `n0 = 34` negatives, `Conf95+` (`ceil(35 * 0.95) = 34`) equals the exact maximum negative score `max(s0_vc)` (`34/35 = 97.14%` nominal specificity; empirical `Test_Holdout` specificity `96.15%–98.72%` for 12/13 models), which makes single-model `C1b` sensitive to a single `Val_Cal` outlier (`TP=1, FP=1`). `Conf90+` uses conservative `method="higher"` (+1 rank, `33/35 = 94.3%` nominal).
3. **Statistical Significance & Multiplicity (`F03`):** Relative to `M9_ScaleConsistent` at `F_0.5_th`, only `B1_ProtT5_MultiStation` (`ΔF0.5 = +0.1762`, `p_cluster = 0.031`, 95% CI `[+0.020, +0.346]`) and `C2b_ESM2_SoftAPD3` (`ΔF0.5 = +0.1230`, `p_cluster = 0.041`, 95% CI `[+0.006, +0.229]`) reached nominal unadjusted `p < 0.05` (neither survives 12-model Bonferroni `0.0042`). `M13` achieved the highest multimodal stack Test AUROC (`0.7707`) and strong `Prec85` yield (`85.7%`, `18 TP / 3 FP`), while trailing `M9` at `F_0.5_th` (`78.6%` vs `85.7%`).
4. **C1b Fallback (`F05`):** `C1b` did not attain `>=85%` OOF precision at `>=15%` OOF recall, so its `Prec85`/`Prec90` thresholds fell back to `0.90`/`0.95` (`0` positive calls on test).
