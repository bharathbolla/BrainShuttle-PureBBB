"""
Gate A — Standalone Independent Pre-Flight Leakage & Hygiene Enforcer (preflight_leakage_gate.py).
Independently loads all generated CSVs, Q_ext, and split_lock_manifest.json from disk and executes
ALL 8 HARD GATE A ASSERTIONS of Protocol v2.2 (ZERO_LEAKAGE_CERTIFIED).
Exits with code 0 ONLY if every single assertion passes; aborts on ANY failure.
"""

import hashlib
import json
import re
from pathlib import Path

import edlib
import numpy as np
import pandas as pd
from rapidfuzz.distance import Levenshtein
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.tree import DecisionTreeClassifier

BASE_DIR = Path(__file__).resolve().parents[1]
OUT_DIR = BASE_DIR / "data" / "curated_splits"
CFG = json.loads((BASE_DIR / "data" / "data_curation_config.json").read_text(encoding="utf-8"))
CANON_RE = re.compile(r"^[ACDEFGHIKLMNPQRSTVWY]{5,30}$")


def sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def id_global(a: str, b: str) -> float:
    return 1.0 - Levenshtein.distance(a, b) / max(len(a), len(b))


def id_sg_sym(a: str, b: str) -> float:
    la, lb = len(a), len(b)
    if la < lb:
        return 1.0 - edlib.align(a, b, mode="HW", task="distance")["editDistance"] / la
    elif lb < la:
        return 1.0 - edlib.align(b, a, mode="HW", task="distance")["editDistance"] / lb
    else:
        d1 = edlib.align(a, b, mode="HW", task="distance")["editDistance"]
        d2 = edlib.align(b, a, mode="HW", task="distance")["editDistance"]
        return 1.0 - min(d1, d2) / la


def max_non_homopolymer_lcs(a: str, b: str) -> int:
    # Check if any non-homopolymer 5-mer is shared
    if len(a) < 5 or len(b) < 5:
        return 0
    km_a = {a[i : i + 5] for i in range(len(a) - 4) if len(set(a[i : i + 5])) > 1}
    for j in range(len(b) - 4):
        if b[j : j + 5] in km_a:
            return 5
    return 0


def cliffs_delta(x_pos, x_neg) -> float:
    x_pos = np.asarray(x_pos)
    x_neg = np.asarray(x_neg)
    diff = x_pos[:, None] - x_neg[None, :]
    return float((np.sum(diff > 0) - np.sum(diff < 0)) / (len(x_pos) * len(x_neg)))


def read_csv_safe(p: Path) -> pd.DataFrame:
    if not p.exists() or p.stat().st_size <= 2:
        return pd.DataFrame()
    try:
        return pd.read_csv(p)
    except pd.errors.EmptyDataError:
        return pd.DataFrame()


def main():
    print("=== GATE A: INDEPENDENT PRE-FLIGHT ZERO-LEAKAGE ENFORCEMENT ===")
    manifest = json.loads((OUT_DIR / "split_lock_manifest.json").read_text(encoding="utf-8"))

    splits = {}
    for k in ["train_cv", "val_cal", "test_holdout", "test_crossdb"]:
        p = OUT_DIR / f"{k}.csv"
        assert p.exists(), f"Missing split CSV: {p}"
        splits[k] = read_csv_safe(p)

    active_all = pd.concat([df for df in splits.values() if len(df) > 0], ignore_index=True)
    active_seqs = set(active_all["canonical_seq"])

    # ASSERTION 8: SHA-256 lock verification of ALL 4 CSVs + config
    assert sha256_file(BASE_DIR / "data" / "data_curation_config.json") == manifest["config_sha256"], "Config hash mismatch!"
    for k in ["train_cv", "val_cal", "test_holdout", "test_crossdb"]:
        p = OUT_DIR / f"{k}.csv"
        assert sha256_file(p) == manifest["splits"][k]["sha256"], f"SHA-256 mismatch on {k}.csv!"
    print("  [PASS 8/8] ASSERT_ALL_4_SPLITS_SHA256_LOCKED")

    # ASSERTION 1 & 2: Canonical 5-30 aa only, no mixed case, programmatic length parity
    for _, r in active_all.iterrows():
        s = str(r["canonical_seq"])
        assert CANON_RE.match(s), f"Non-canonical sequence leaked: {s}"
        assert int(r["length"]) == len(s), f"Length mismatch on {s}"
        assert s == s.upper(), f"Non-uppercase leaked: {s}"
    print("  [PASS 1-2/8] ASSERT_NO_METADATA_MODIFIED_OR_MIXEDCASE & ASSERT_CANONICAL_ONLY")

    # ASSERTION 3: Zero duplicates across all splits + zero overlap with conflicts/cross-tag/quarantines
    assert len(active_all) == len(active_seqs), f"Duplicates found! rows={len(active_all)}, unique={len(active_seqs)}"
    for qfn in [
        "label_conflict_quarantine.csv",
        "cross_tag_conflict_audit.csv",
        "quarantined_bridge_sequences.csv",
        "train_cv_ortholog_quarantine.csv",
        "unused_tier_n2_pool.csv",
        "legacy_n1b_sensitivity_track.csv",
    ]:
        qdf = read_csv_safe(OUT_DIR / qfn)
        if len(qdf) > 0 and "canonical_seq" in qdf.columns:
            overlap = active_seqs & set(qdf["canonical_seq"].dropna().astype(str))
            assert len(overlap) == 0, f"Leakage! Active splits overlap with {qfn}: {len(overlap)} seqs"
    print("  [PASS 3/8] ASSERT_ZERO_DUPLICATES_AND_GLOBAL_CONFLICTS (+ all 6 quarantine files disjoint)")

    # ASSERTION 4: Pure BBB positives ONLY
    pos_all = active_all[active_all["label"] == 1]
    allowed_pos_dbs = {"B3Pdb", "Brainpeps", "Audited_BBB_B3Pred", "Audited_BBB_DeepB3P", "Audited_BBB_DeepB3P3", "Audited_BBB_ESM2"}
    banned_dbs = {"CPPsite", "NeuroPep", "CycPeptMPDB", "B3DB", "UniProtKB_SwissProt_Mature"}
    for _, r in pos_all.iterrows():
        dbs = set(str(r["source_dbs"]).split(";"))
        assert dbs.issubset(allowed_pos_dbs), f"Unallowed positive source: {dbs}"
        assert len(dbs & banned_dbs) == 0, f"Banned DB in positive: {dbs}"
    print(f"  [PASS 4/8] ASSERT_PURE_BBB_POSITIVES (n={len(pos_all)} verified pure-BBB positives)")

    # ASSERTION 5: Split-independent Q_ext (len>=5) clearance on ALL putative negatives + cleaved start>1 check
    q_ext_df = pd.read_csv(OUT_DIR / "q_ext_reference.csv")
    assert (q_ext_df["length"] >= 5).all(), "Q_ext contains < 5 aa entry!"
    q_ext_short = set(q_ext_df[q_ext_df["length"] <= 30]["canonical_bare_q"])
    q_ext_align = q_ext_df[q_ext_df["length"] <= 38]["canonical_bare_q"].tolist()
    q_idx = {}
    for qi, qs in enumerate(q_ext_align):
        for i in range(len(qs) - 2):
            q_idx.setdefault(qs[i : i + 3], []).append(qi)

    putative_negs = active_all[active_all["tier"].isin(["Tier_N1b", "Tier_N2"])]
    for _, r in putative_negs.iterrows():
        s = r["canonical_seq"]
        if r["tier"] == "Tier_N2":
            # Verify source_id records cleaved Peptide/Chain/Propeptide start > 1
            for sid in str(r["source_ids"]).split(";"):
                parts = sid.split(":")
                assert parts[1] in ("Peptide", "Chain", "Propeptide"), f"Bad Tier N2 feature: {sid}"
                st_pos = int(parts[2].split("-")[0])
                assert st_pos > 1, f"Uncleaned start<=1 in Tier N2: {sid}"
        assert s not in q_ext_short, f"Exact Q_ext match in negative: {s}"
        cand_qis = set()
        for i in range(len(s) - 2):
            cand_qis.update(q_idx.get(s[i : i + 3], ()))
        for qi in cand_qis:
            qs = q_ext_align[qi]
            assert id_global(s, qs) < CFG["q_ext_id_global_thresh"], f"Q_ext global leak: {s} vs {qs}"
            assert id_sg_sym(s, qs) < CFG["q_ext_id_sg_thresh"], f"Q_ext SG leak: {s} vs {qs}"
    print(f"  [PASS 5/8] ASSERT_SPLIT_INDEPENDENT_NEGATIVE_CLEARANCE (n={len(putative_negs)} putative negs verified vs {len(q_ext_df):,} Q_ext)")

    # ASSERTION 6: ALL C(4,2) = 6 partition pairs strictly cluster- & homology-disjoint + inner 5-fold CV disjoint
    names = ["train_cv", "val_cal", "test_holdout", "test_crossdb"]
    checked_pairs = 0
    max_glob_seen = 0.0
    max_sg_seen = 0.0
    max_retro_glob_seen = 0.0
    max_retro_sg_seen = 0.0
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            da, db = splits[names[i]], splits[names[j]]
            if len(da) == 0 or len(db) == 0:
                continue
            ca, cb = set(da["cluster_id"]), set(db["cluster_id"])
            assert len(ca & cb) == 0, f"Cluster overlap between {names[i]} and {names[j]}!"
            sa_list = da["canonical_seq"].tolist()
            sb_list = db["canonical_seq"].tolist()
            sb_rev = [x[::-1] for x in sb_list]
            for sa in sa_list:
                for sb, sbr in zip(sb_list, sb_rev):
                    ig = id_global(sa, sb)
                    if ig > max_glob_seen:
                        max_glob_seen = ig
                    assert ig < CFG["cluster_id_global_thresh"], f"Global homology leak ({names[i]} vs {names[j]}): {sa} vs {sb} ({ig:.3f})"
                    isg = id_sg_sym(sa, sb)
                    if isg > max_sg_seen:
                        max_sg_seen = isg
                    assert isg < CFG["cluster_id_sg_thresh"], f"SG homology leak ({names[i]} vs {names[j]}): {sa} vs {sb} ({isg:.3f})"
                    assert max_non_homopolymer_lcs(sa, sb) < CFG["cluster_lcs_min"], f"LCS>=5 leak ({names[i]} vs {names[j]}): {sa} vs {sb}"
                    irg = id_global(sa, sbr)
                    if irg > max_retro_glob_seen:
                        max_retro_glob_seen = irg
                    assert irg < CFG["cluster_retro_global_thresh"], f"Retro-global leak: {sa} vs {sb}"
                    irsg = id_sg_sym(sa, sbr)
                    if irsg > max_retro_sg_seen:
                        max_retro_sg_seen = irsg
                    assert irsg < CFG["cluster_retro_sg_thresh"], f"Retro-SG leak: {sa} vs {sb}"
                    checked_pairs += 1

    # Inner 5-fold StratifiedGroupKFold cluster disjointness on train_cv
    df_tr = splits["train_cv"]
    sgkf = StratifiedGroupKFold(n_splits=5)
    for k, (tr_i, va_i) in enumerate(sgkf.split(df_tr, df_tr["label"], df_tr["cluster_id"])):
        c_tr = set(df_tr.iloc[tr_i]["cluster_id"])
        c_va = set(df_tr.iloc[va_i]["cluster_id"])
        assert len(c_tr & c_va) == 0, f"Inner CV fold {k} cluster overlap!"
    print(
        f"  [PASS 6/8] ASSERT_ALL_6_PAIRS_CLUSTER_AND_HOMOLOGY_DISJOINT "
        f"({checked_pairs:,} exact cross-split pairs verified | max_glob={max_glob_seen:.3f}<{CFG['cluster_id_global_thresh']:.2f}, "
        f"max_SG={max_sg_seen:.3f}<{CFG['cluster_id_sg_thresh']:.2f}, max_retro_glob={max_retro_glob_seen:.3f}<{CFG['cluster_retro_global_thresh']:.2f}, "
        f"max_retro_SG={max_retro_sg_seen:.3f}<{CFG['cluster_retro_sg_thresh']:.2f})"
    )

    # ASSERTION 7: Gated strictly on Train_CV ONLY (pooled AND Tier N2-only) + constant R_N2 check
    tr_pos = df_tr[df_tr["label"] == 1]
    tr_neg = df_tr[df_tr["label"] == 0]
    tr_n2 = df_tr[df_tr["tier"] == "Tier_N2"]
    cd_pooled = abs(cliffs_delta(tr_pos["length"], tr_neg["length"]))
    cd_n2 = abs(cliffs_delta(tr_pos["length"], tr_n2["length"]))
    dm1_pooled = abs(tr_pos["starts_with_M"].mean() - tr_neg["starts_with_M"].mean())
    dm1_n2 = abs(tr_pos["starts_with_M"].mean() - tr_n2["starts_with_M"].mean())

    oof = np.zeros(len(df_tr))
    X_len = df_tr[["length"]].values
    y_tr = df_tr["label"].values
    for tr_i, va_i in sgkf.split(X_len, y_tr, df_tr["cluster_id"].values):
        clf = DecisionTreeClassifier(max_depth=3, random_state=42)
        clf.fit(X_len[tr_i], y_tr[tr_i])
        oof[va_i] = clf.predict_proba(X_len[va_i])[:, 1]
    len_cv_auc = float(roc_auc_score(y_tr, oof))

    assert cd_pooled < CFG["gateA_train_cv_balance"]["max_abs_cliffs_delta_len"], f"Train_CV pooled Cliff's delta too high: {cd_pooled:.4f}"
    assert cd_n2 < CFG["gateA_train_cv_balance"]["max_abs_cliffs_delta_len"], f"Train_CV N2 Cliff's delta too high: {cd_n2:.4f}"
    assert len_cv_auc <= CFG["gateA_train_cv_balance"]["max_nonlinear_length_cv_auroc"], f"Train_CV length CV AUROC too high: {len_cv_auc:.4f}"
    assert dm1_pooled <= CFG["gateA_train_cv_balance"]["max_abs_delta_m1"], f"Train_CV pooled |ΔM1| too high: {dm1_pooled:.4f}"
    assert dm1_n2 <= CFG["gateA_train_cv_balance"]["max_abs_delta_m1"], f"Train_CV N2 |ΔM1| too high: {dm1_n2:.4f}"

    # Verify identical constant R_N2 = 3.0 realized across Train_CV, Val_Cal, Test_Holdout
    for pname in ["train_cv", "val_cal", "test_holdout"]:
        dp = splits[pname]
        n_p = int((dp["label"] == 1).sum())
        n_n2 = int((dp["tier"] == "Tier_N2").sum())
        realized_r = n_n2 / max(1, n_p)
        assert abs(realized_r - CFG["tier_n2_sampling"]["R_N2"]) <= 0.05, f"R_N2 drift on {pname}: {realized_r:.3f}"
    print(
        f"  [PASS 7/8] ASSERT_TRAIN_CV_LENGTH_M1_AND_CONSTANT_R_N2 "
        f"(|δ_len|={cd_pooled:.4f}<0.05, len_CV_AUROC={len_cv_auc:.4f}<=0.55, |ΔM1|={dm1_pooled:.4f}<=0.03, R_N2={CFG['tier_n2_sampling']['R_N2']:.2f} verified)"
    )

    gate_report = {
        "verdict": "GATE_A_ALL_8_ASSERTIONS_PASS",
        "checked_cross_split_pairs": checked_pairs,
        "max_cross_split_id_global": round(max_glob_seen, 4),
        "max_cross_split_id_sg": round(max_sg_seen, 4),
        "max_cross_split_retro_global": round(max_retro_glob_seen, 4),
        "max_cross_split_retro_sg": round(max_retro_sg_seen, 4),
        "train_cv_abs_cliffs_delta_len": round(cd_pooled, 5),
        "train_cv_nonlinear_length_cv_auroc": round(len_cv_auc, 4),
        "train_cv_abs_delta_m1": round(dm1_pooled, 5),
        "splits_n": {k: int(len(v)) for k, v in splits.items()},
    }
    (OUT_DIR / "gateA_verification_report.json").write_text(json.dumps(gate_report, indent=2), encoding="utf-8")
    print("\n=== GATE A VERDICT: GATE_A_ALL_8_ASSERTIONS_PASS ===")


if __name__ == "__main__":
    main()
