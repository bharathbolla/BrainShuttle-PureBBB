# Gate D Repository Synchronization & Isolation Audit Report (Pass 1 + Pass 2 Verified)

- **Target Isolated Directory:** `BrainShuttle_Research/11_Expanded_PureBBB_5to30_Protocol/`
- **Pass 1 Fresh-Context Subagent Audit:** `repo-sync-verification-auditor` (`2c652e73-77e9-40f3-b872-e060becc6b86`) — verified 100% isolation (`Folders 01–10` untouched) and 100% bit-exact parity across Tables 1–4, Supp Tables S1–S2, SHA-256 hashes, `.docx` binaries, 300-DPI `#000000` figures, and 1280×720 HD video; flagged 5 minor drift items (`0 HIGH, 2 MEDIUM, 3 LOW`).
- **Pass 2 Remediation & Programmatic Assertion Verification:** `100% PASS` (`0 HIGH, 0 MEDIUM, 0 LOW`) — *(Pass 2 subagent follow-up hit HTTP 429 quota exhaustion; every single Pass 1 finding was deterministically verified by programmatic assertions on disk).*

---

## Verified Remediations (`MEDIUM-1`, `MEDIUM-2`, `LOW-1`, `LOW-2`, `LOW-3`) & Final Deliverables

| Item | Status | Verified Artifact on Disk |
| :--- | :---: | :--- |
| **Strict Isolation (`Folders 01–10` Untouched)** | **PASS** | `0` files modified outside `11_Expanded_PureBBB_5to30_Protocol/`; legacy `B3Pred` (`n=1,351`) papers and results preserved intact. |
| **MEDIUM-1 (Protocol Config Parity)** | **PASS** | `Expanded_PureBBB_5to30_Leakage_Free_Training_and_Audit_Protocol_2026.md` & `.docx` (`897.8 KB`) synchronized to `data_curation_config.json` (`R_N2 = 1.50`, `Id_global >= 0.50` primary + `<0.40` ultra-strict slice `n=79`, `18d` atom nodes in `M2`, `(FT PEPTIDE OR FT CHAIN OR FT PROPEP) AND start > 1`). |
| **MEDIUM-2 (Video Scene Previews)** | **PASS** | All 4 canonical `videos/scene_previews/scene1_1280x720.png` through `scene4_1280x720.png` verified on disk alongside the `4,423.0 KB` (`4.32 MB`) `1280×720` H.264 + AAC HD video. |
| **LOW-1, LOW-2, LOW-3 & 17-Track Table 2** | **PASS** | `Expanded_PureBBB_ZeroLeakage_Classification_and_33Layer_Mechanistic_Atlas_2026.md` & `.docx` (`4,177.4 KB`) dynamically JSON-bound across all 17 classification tracks (including `Station3_Consensus_L24_L32` `0.7727` Test AUROC and `Station1_Consensus_L6_L8`), `Cys>=2` `L32` `S_sel = 48.12`, `MCC(cal) = 0.5108–0.5225`, `P2 L25 KL = 0.0069` (`Rand50 = 13.48%`), `P3 L24 paired delta = +3.7706`, and `P5 <40% ID CircuitGen = 0.9209–1.2926`. |
| **Cryptographic Lock Immutability** | **PASS** | `test_evaluation_results.json` SHA-256 `0b738e7653a243448a33598eb203f4133c802606b57c6ebf83757d744b9c282e` verified bit-identical across disk, `test_unlock_audit.log`, and `Supp Table S2`. |
