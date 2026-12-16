# Hostile Forensic Code, Run-Log, and JSON Parity Audit Report: Stage A & Stage B (`11_Expanded_PureBBB_5to30_Protocol`)

- **Audit Subagent:** `forensic-code-log-auditor` (`0b568151-06c6-4f1c-b463-b5cfb2cccf2a`)
- **Overall Forensic Verdict:** `PASS_CLEAN` (**0 HIGH**, **0 MEDIUM**, **3 LOW** non-blocking observations)

---

## 1. Executive Summary of Verified Invariants & Counts

| Audit Gate / Component | Status | Exact Verified Count / Hash / Metric |
| :--- | :--- | :--- |
| **Directory Isolation (`01`–`10` untouched)** | **PASS** | **0** files written or modified outside `11_Expanded_PureBBB_5to30_Protocol/` |
| **Gate A Independent Pre-Flight Assertions** | **PASS** | **8 / 8** assertions passed (`111,569` exact cross-split pairs verified: $557\times 57 + 557\times 130 + 57\times 130 = 111,569$) |
| **Gate A Split & Quarantine SHA-256 Locks** | **PASS** | **14 / 14** SHA-256 locks recorded (`1` config + `4` split CSVs + `9` quarantine CSVs) |
| **Gate B Runtime Integrity Assertions** | **PASS** | **256 / 256** assertions passed (**0** failures): $5 \times 32 = 160$ (`M1–M6` inner-CV/scaler/reset/SAE guards) $+ 5 \times 3 \times 6 = 90$ (`M7` LoRA reset & backbone checks) $+ 5$ (LOFO stacker disjointness) $+ 1$ (calibrator vs conformal disjointness) |
| **Gate B Assertion 11 (`ESM-2` Float32 Parity & VRAM)** | **PASS** | `max_abs_diff = 2.3842e-06 < 1e-5`; Peak CUDA VRAM measured via `torch.cuda.max_memory_allocated()`: `3.0093 GB` (Part 1), `3.2680 GB` (Part 2); `environment_lock.txt` exported (`77` packages) |
| **Gate C Single-Shot Cryptographic Unlock** | **PASS** | **9 / 9** pre-unlock SHA-256 hashes verified (`1` split manifest + `4` split CSVs + `2` feature caches + `1` frozen preds NPZ + `1` Stage B dev JSON); **1** single-shot unlock entry in `test_unlock_audit.log` |
| **JSON-to-JSON & JSON-to-Figure Parity** | **PASS** | **100%** exact numeric parity across `stageB_train_cv_and_val_cal_results.json`, `test_evaluation_results.json`, `sciencedirect_vs_gateA_forensic_comparison.json`, and `fig_stageB_classification_spectrum.png` (`#000000` pitch-black typography, 300 DPI) |

---

## 2. Cryptographic SHA-256 Lock Chain Verification

1. `data_curation_config.json`: `11631ba1248bc8dc9f495d17eac728e6b19a609621f75e03d2906b2c0e13cd1b`
2. `split_lock_manifest.json`: `1d2f394eee445583b158b5c304131e87447e338d7c9a646df6dbf183e7cc7d5f`
3. `train_cv.csv` ($n=557$; $223$ Pos, $334$ Neg; $263$ clusters): `31a86870760bff3b67e41ff631b7138a81ed42fdfa4fec367f86007e68f1cbb5`
4. `val_cal.csv` ($n=57$; $23$ Pos, $34$ Neg; $47$ clusters): `7d5242eced7a36b5807a88b1d8ec3b01ef840de9708faf7b40b20feec4bb20ac`
5. `test_holdout.csv` ($n=130$; $52$ Pos, $78$ Neg; $97$ clusters): `c44c9a3d61671782d29b02f6bd94e33b31b4da127a59da4bcba70141a8d4bb34`
6. `test_crossdb.csv` ($n=0$): `4082a5380f773f5c208c7e6f6aa06c9144eceb5bbaa0513bc26959743a251432`
7. `stageB_features_all33.npz`: `be9ec46e80259d719d07ba2356521208b37e93477f026ed7478272c4e046a756`
8. `stageB_rdkit_2d_graphs.pt`: `4cda0381610248ad44d17e6ee6966e2d986329ec5795fe31358ef5eb8b65f1ff`
9. `stageB_frozen_deployment_preds.npz`: `84a182d15b833670c271ed736f8f8e34386e0b37fb1ce147f2956ad9ac5bd928`
10. `stageB_train_cv_and_val_cal_results.json`: `6c95acc72b649aceb7cb41c3793bfcca1c6100685185616f511999eab5e080c3`
11. `pre_unlock_manifest.json`: `3f9b5b2ddf5aac5d783b4841522330bb74b8debcd07171cc9a4cbd4e423ae000`
12. `test_evaluation_results.json`: `0b738e7653a243448a33598eb203f4133c802606b57c6ebf83757d744b9c282e`
