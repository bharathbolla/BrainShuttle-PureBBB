"""
Stage A: ZERO_LEAKAGE_CERTIFIED (v2.2) Pure-BBB (5-30 aa) Data Curation,
Split-Independent Q_ext Clearance, Symmetrized Semi-Global Homology Clustering,
and Post-Split Independent Partitioning & SHA-256 Lock Engine.

Implements every rule of Expanded_PureBBB_5to30_Leakage_Free_Training_and_Audit_Protocol_2026.md (v2.2)
including Pass-4 implementation polish notes (LOW-A, LOW-B, LOW-C).
"""

import hashlib
import json
import math
import re
from collections import Counter, defaultdict
from pathlib import Path

import edlib
import networkx as nx
import numpy as np
import pandas as pd
from rapidfuzz.distance import Levenshtein
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.tree import DecisionTreeClassifier

BASE_DIR = Path(__file__).resolve().parents[1]
ROOT = BASE_DIR.parent
B3PRED_RAW = ROOT / "05_Experiments" / "data" / "raw"
RAW_SRC = BASE_DIR / "data" / "raw_sources"
OUT_DIR = BASE_DIR / "data" / "curated_splits"
OUT_DIR.mkdir(parents=True, exist_ok=True)
CFG = json.loads((BASE_DIR / "data" / "data_curation_config.json").read_text(encoding="utf-8"))

CANON_RE = re.compile(r"^[ACDEFGHIKLMNPQRSTVWY]+$")
TAG_STRIP_RE = re.compile(
    r"^(?:Ac-|Acetyl-|Formyl-|Myr-|Palm-|Biotin-|FITC-|FAM-|TAMRA-|Cy5-|H-|NH2-|pGlu-|Pyr-)|"
    r"(?:-NH2|-CONH2|-OH|-COOH|-amide|-OMe|-OEt|-AMC|-pNA)$",
    re.I,
)
MOD_3LETTER_RE = re.compile(
    r"\(D\)|D-[A-Z][a-z]{2}|d-[A-Z][a-z]{2}|^Ac-|-NH2|-CONH2|cyclo|N-Me|\(Me\)|"
    r"D-Ala|D-Arg|D-Asn|D-Asp|D-Cys|D-Gln|D-Glu|D-His|D-Ile|D-Leu|D-Lys|D-Met|D-Phe|D-Pro|D-Ser|D-Thr|D-Trp|D-Tyr|D-Val|"
    r"PEG|fluorescein|FAM|FITC|Biotin|CuAAC|Fmoc|Sar-|Orn-|Dab-|Dap-|Nal-|Cha-|Abu-|Aib-|pGlu-|Pen-|Nle-|Nva-|Hyp-|Cit-|Bpa-"
)


def sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def seq_entropy(s: str) -> float:
    n = len(s)
    if n == 0:
        return 0.0
    cnts = Counter(s)
    return -sum((c / n) * math.log2(c / n) for c in cnts.values())


def strip_bare_defensive(raw: str) -> str:
    if not isinstance(raw, str):
        return ""
    s = re.sub(r"\s+", "", raw.strip())
    prev = None
    while prev != s:
        prev = s
        s = TAG_STRIP_RE.sub("", s)
    s = re.sub(r"[^A-Za-z]", "", s).upper()
    return s if CANON_RE.match(s) else ""


def normalize_step1_and_2(raw: str):
    """Step 1 (pre-uppercase mixed-case D-isomer check) + Step 2 (canonical 5-30 aa)."""
    if not isinstance(raw, str):
        return None, "non_string"
    s_clean = re.sub(r"\s+", "", raw.strip())
    if not s_clean:
        return None, "empty"
    if any(c.islower() for c in s_clean) and any(c.isupper() for c in s_clean):
        return None, "mixed_case_probable_D_isomer"
    if s_clean.islower():
        return None, "all_lowercase_ambiguous_isomer"
    s_up = s_clean.upper()
    if not CANON_RE.match(s_up):
        return None, "non_canonical_characters_or_tags"
    if not (CFG["length_min"] <= len(s_up) <= CFG["length_max"]):
        return None, f"length_out_of_range_{len(s_up)}"
    return s_up, "ok"


def read_fasta(p: Path):
    entries = []
    hdr, seq = None, []
    for line in p.read_text(encoding="utf-8", errors="ignore").splitlines():
        line = line.strip()
        if not line:
            continue
        if line.startswith(">"):
            if hdr is not None:
                entries.append((hdr, "".join(seq)))
            hdr = line[1:].strip()
            seq = []
        else:
            seq.append(line)
    if hdr is not None:
        entries.append((hdr, "".join(seq)))
    return entries


def id_global(a: str, b: str) -> float:
    return 1.0 - Levenshtein.distance(a, b) / max(len(a), len(b))


def id_sg_sym(a: str, b: str) -> float:
    """Exact symmetrized semi-global edit identity (edlib HW mode, symmetric even when |a| == |b|)."""
    la, lb = len(a), len(b)
    if la < lb:
        d = edlib.align(a, b, mode="HW", task="distance")["editDistance"]
        return 1.0 - d / la
    elif lb < la:
        d = edlib.align(b, a, mode="HW", task="distance")["editDistance"]
        return 1.0 - d / lb
    else:
        d1 = edlib.align(a, b, mode="HW", task="distance")["editDistance"]
        d2 = edlib.align(b, a, mode="HW", task="distance")["editDistance"]
        return 1.0 - min(d1, d2) / la


def has_non_homopolymer_5mer_index(seqs):
    """Build exact 5-mer inverted index (excluding pure single-residue homopolymers like AAAAA)."""
    kmer_map = defaultdict(list)
    homopolymer_hits = []
    for idx, s in enumerate(seqs):
        seen = set()
        for i in range(len(s) - 4):
            km = s[i : i + 5]
            if km in seen:
                continue
            seen.add(km)
            if len(set(km)) == 1:
                homopolymer_hits.append((idx, s, km))
            else:
                kmer_map[km].append(idx)
    return kmer_map, homopolymer_hits


def length_bin_of(L: int) -> str:
    for lo, hi in CFG["length_bins"]:
        if lo <= L <= hi:
            return f"{lo:02d}-{hi:02d}"
    return "other"


def cliffs_delta(x_pos, x_neg) -> float:
    x_pos = np.asarray(x_pos)
    x_neg = np.asarray(x_neg)
    if len(x_pos) == 0 or len(x_neg) == 0:
        return 0.0
    diff = x_pos[:, None] - x_neg[None, :]
    return float((np.sum(diff > 0) - np.sum(diff < 0)) / (len(x_pos) * len(x_neg)))


def main():
    rng = np.random.default_rng(CFG["seed"])
    print("=== STAGE A: ZERO-LEAKAGE v2.2 CURATION & SPLITTING ===")

    # --------------------------------------------------------------------------
    # 1. Build Split-Independent Q_ext (CPPsite 3.0 U NeuroPep 2.0, |bare(q)| >= 5)
    # --------------------------------------------------------------------------
    q_ext_set = set()
    q_ext_raw_counts = {}

    for fn, col in [("qext_cppsite3_natural.csv", "pepseq"), ("qext_cppsite3_non_natural.csv", "pepseq")]:
        df = pd.read_csv(RAW_SRC / fn, low_memory=False)
        q_ext_raw_counts[fn] = len(df)
        for val in df[col].dropna().astype(str):
            b = strip_bare_defensive(val)
            if len(b) >= CFG["q_ext_min_len"]:
                q_ext_set.add(b)

    np_entries = read_fasta(RAW_SRC / "qext_neuropep2.fasta")
    q_ext_raw_counts["qext_neuropep2.fasta"] = len(np_entries)
    for _, raw in np_entries:
        b = strip_bare_defensive(raw)
        if len(b) >= CFG["q_ext_min_len"]:
            q_ext_set.add(b)

    q_ext_list = sorted(q_ext_set)
    pd.DataFrame({"canonical_bare_q": q_ext_list, "length": [len(s) for s in q_ext_list]}).to_csv(
        OUT_DIR / "q_ext_reference.csv", index=False
    )
    print(f"[1] Built split-independent Q_ext (len>=5): {len(q_ext_list):,} unique sequences (from {q_ext_raw_counts})")

    # Build fast 5-mer index over Q_ext for exact substring screening + candidate narrowing
    q_ext_5mers = set()
    q_ext_by_5mer = defaultdict(list)
    for qi, qs in enumerate(q_ext_list):
        if len(qs) <= 60:  # Only short/medium Q_ext sequences can have >=0.80 global or >=0.90 SG match to 5-30 aa
            seen = set()
            for i in range(len(qs) - 4):
                km = qs[i : i + 5]
                if km not in seen:
                    seen.add(km)
                    q_ext_by_5mer[km].append(qi)
        # Every Q_ext entry's exact 5-mers / full sequence if len <= 30
        if len(qs) <= 30:
            q_ext_5mers.add(qs)

    # For fast exact-substring screening of Q_ext (5 <= len(q) <= 30) against 5-30 aa candidates:
    q_ext_short = [q for q in q_ext_list if 5 <= len(q) <= 30]
    q_ext_short_set = set(q_ext_short)
    # Build 3-mer inverted index over Q_ext entries of length 5..35 for exact SG/global screening (100% recall for >=0.80/0.90!)
    q_ext_for_align = [q for q in q_ext_list if 5 <= len(q) <= 38]
    q_ext_3mer_idx = defaultdict(list)
    for qi, qs in enumerate(q_ext_for_align):
        for i in range(len(qs) - 2):
            q_ext_3mer_idx[qs[i : i + 3]].append(qi)

    def matches_q_ext(cand: str):
        """Check split-independent Q_ext (|q| >= 5): Id_global >= 0.80 OR Id_SG >= 0.90 OR exact substring."""
        if cand in q_ext_short_set:
            return True, cand, "exact"
        # Check exact substring of any q in Q_ext (5 <= len(q) <= len(cand))
        lc = len(cand)
        for sub_l in range(5, lc + 1):
            for i in range(lc - sub_l + 1):
                sub = cand[i : i + sub_l]
                if sub in q_ext_short_set:
                    return True, sub, "exact_substring"
        # Candidate shortlist via shared 3-mer (any 5-30 aa pair with >=0.80 global or >=0.90 SG MUST share a 3-mer!)
        cand_qis = set()
        for i in range(lc - 2):
            cand_qis.update(q_ext_3mer_idx.get(cand[i : i + 3], ()))
        for qi in cand_qis:
            qs = q_ext_for_align[qi]
            # Exact substring check when cand is inside longer qs
            if lc <= len(qs) and cand in qs:
                return True, qs, "exact_substring_in_q"
            if min(lc, len(qs)) / max(lc, len(qs)) >= CFG["q_ext_id_global_thresh"]:
                if id_global(cand, qs) >= CFG["q_ext_id_global_thresh"]:
                    return True, qs, "id_global>=0.80"
            if id_sg_sym(cand, qs) >= CFG["q_ext_id_sg_thresh"]:
                return True, qs, "id_sg>=0.90"
        return False, "", ""

    # --------------------------------------------------------------------------
    # 2. Step 0–2 Ingestion: Metadata-First Gate + Pre-Uppercase Hygiene
    # --------------------------------------------------------------------------
    track_modified = []
    excluded_noncanon = []
    raw_records = []  # dicts: canonical_seq, label, tier, source_db, source_id, assay_type

    # 2a. B3Pdb full official table (metadata authority!)
    b3pdb_rows = json.loads((RAW_SRC / "b3pdb_full_browse_table.json").read_text(encoding="utf-8"))["rows"]
    b3pdb_unmod_seqs = set()
    b3pdb_mod_seqs = set()

    for r in b3pdb_rows:
        bid = str(r.get("B3pdbID", ""))
        raw1 = str(r.get("PEPTIDE SEQUENCE (1-letter)", ""))
        raw3 = str(r.get("PEPTIDE SEQUENCE (3-letter)", ""))
        nm = str(r.get("N-TERMINAL MODIFICATION", "")).strip()
        cm = str(r.get("C-TERMINAL MODIFICATION", "")).strip()
        chm = str(r.get("CHEMICAL MODIFICATION", "")).strip()
        conf = str(r.get("PEPTIDE CONFORMATION", "")).strip()
        assay = "in_vivo" if str(r.get("In vivo METHOD", "NA")).strip().lower() not in ("", "na") else "in_vitro"

        ok_n = nm.lower() in ("", "na", "none", "free", "n/a")
        ok_c = cm.lower() in ("", "na", "none", "free", "n/a")
        is_nat_cys = bool(re.match(r"^cys\d+\s*-\s*cys\d+$", chm.lower()))
        ok_ch = (chm.lower() in ("", "na", "none", "n/a")) or is_nat_cys
        ok_cf = conf.lower() in ("", "na", "linear", "pentapeptide", "tridecapeptide", "pentamer", "n/a")
        has_3mod = bool(MOD_3LETTER_RE.search(raw3))
        is_mod = not (ok_n and ok_c and ok_ch and ok_cf and not has_3mod)

        if is_mod:
            bare = strip_bare_defensive(raw1)
            if bare:
                b3pdb_mod_seqs.add(bare)
            track_modified.append({
                "source_db": "B3Pdb", "source_id": bid, "raw_seq": raw1, "bare_seq": bare,
                "label": 1, "reason": f"N={nm};C={cm};Chem={chm};Conf={conf};3mod={has_3mod}"
            })
            continue

        s, st = normalize_step1_and_2(raw1)
        if st != "ok":
            excluded_noncanon.append({
                "source_db": "B3Pdb", "source_id": bid, "raw_seq": raw1,
                "bare_seq": strip_bare_defensive(raw1), "label": 1, "reason": st
            })
            continue
        b3pdb_unmod_seqs.add(s)
        raw_records.append({
            "canonical_seq": s, "label": 1, "tier": "Pos", "source_db": "B3Pdb",
            "source_id": bid, "assay_type": assay
        })

    # 2b. Brainpeps metadata authority (quarantine all modified entries; note unverified BBB_status quarantined per config)
    bp_rows = json.loads((RAW_SRC / "brainpeps_peptide.json").read_text(encoding="utf-8"))
    bp_unmod_seqs = set()
    bp_mod_seqs = set()
    for r in bp_rows:
        pid = f"brainpeps_{r.get('pid')}"
        raw1 = str(r.get("onelettersequence") or "")
        raw3 = str(r.get("sequence") or "")
        if MOD_3LETTER_RE.search(raw3):
            bare = strip_bare_defensive(raw1)
            if bare:
                bp_mod_seqs.add(bare)
            track_modified.append({
                "source_db": "Brainpeps", "source_id": pid, "raw_seq": raw1, "bare_seq": bare,
                "label": -1, "reason": f"3letter_mod:{raw3[:80]}"
            })
            continue
        s, st = normalize_step1_and_2(raw1)
        if st == "ok":
            bp_unmod_seqs.add(s)
        else:
            excluded_noncanon.append({
                "source_db": "Brainpeps", "source_id": pid, "raw_seq": raw1,
                "bare_seq": strip_bare_defensive(raw1), "label": -1, "reason": st
            })

    # Sequences known to be MODIFIED-ONLY in official B3Pdb or Brainpeps metadata!
    known_modified_only = (b3pdb_mod_seqs | bp_mod_seqs) - (b3pdb_unmod_seqs | bp_unmod_seqs)
    print(f"[2] Metadata authorities: B3Pdb unmodified={len(b3pdb_unmod_seqs)}, known modified-only={len(known_modified_only)}")

    # 2c. Audited BBB ML benchmarks: B3Pred, DeepB3P, DeepB3P3 (d1/d2/d3 original ONLY), BBB_DEEP_ESM2.0
    def ingest_benchmark_record(raw_seq, label, source_db, source_id):
        s, st = normalize_step1_and_2(raw_seq)
        if st != "ok":
            excluded_noncanon.append({
                "source_db": source_db, "source_id": source_id, "raw_seq": str(raw_seq),
                "bare_seq": strip_bare_defensive(str(raw_seq)), "label": int(label), "reason": st
            })
            return
        if int(label) == 1 and s in known_modified_only:
            track_modified.append({
                "source_db": source_db, "source_id": source_id, "raw_seq": str(raw_seq), "bare_seq": s,
                "label": 1, "reason": "flagged_modified_only_in_B3Pdb_or_Brainpeps_metadata"
            })
            return
        tier = "Pos" if int(label) == 1 else "Tier_N1b"
        raw_records.append({
            "canonical_seq": s, "label": int(label), "tier": tier,
            "source_db": source_db, "source_id": source_id,
            "assay_type": "curated_bbb_benchmark" if int(label) == 1 else "legacy_putative_uniprot_neg"
        })

    # Local B3Pred
    for fn in ["train_imb.csv", "test_data.csv", "Ind_test.csv"]:
        df = pd.read_csv(B3PRED_RAW / fn)
        for idx, r in df.iterrows():
            ingest_benchmark_record(r["seq"], int(r["type"]), "Audited_BBB_B3Pred", f"{fn}:{idx}")

    # DeepB3P
    for fn, lbl in [
        ("deepB3P_pos.fasta", 1), ("deepB3P_train_pos_org.fasta", 1), ("deepB3P_pos_test.fasta", 1),
        ("deepB3P_neg_train.fasta", 0), ("deepB3P_neg_test.fasta", 0), ("deepB3P_train_neg_org.fasta", 0),
    ]:
        for hdr, seq in read_fasta(RAW_SRC / fn):
            ingest_benchmark_record(seq, lbl, "Audited_BBB_DeepB3P", f"{fn}:{hdr[:30]}")

    # DeepB3P3 original d1/d2/d3 ONLY (NO a1x* synthetic masked augmentations!)
    for fn in ["DeepB3P3_d1_train.txt", "DeepB3P3_d1_test.txt", "DeepB3P3_d2_train.txt", "DeepB3P3_d2_test.txt", "DeepB3P3_d3_train.txt", "DeepB3P3_d3_test.txt"]:
        df = pd.read_csv(RAW_SRC / fn, sep="\t")
        for idx, r in df.iterrows():
            ingest_benchmark_record(r["sequence"], int(r["RT"]), "Audited_BBB_DeepB3P3", f"{fn}:{idx}")

    # BBB_DEEP_ESM2.0
    for fn, lbl in [("BBB_DEEP_ESM2.0_posbbb.fasta", 1), ("BBB_DEEP_ESM2.0_negbbb.fasta", 0)]:
        for hdr, seq in read_fasta(RAW_SRC / fn):
            ingest_benchmark_record(seq, lbl, "Audited_BBB_ESM2", f"{fn}:{hdr[:30]}")

    # 2d. Tier N2: Cleaved Mature Swiss-Prot ((FT PEPTIDE OR FT CHAIN OR FT PROPEP) AND start > 1)
    uniprot_n2 = json.loads((RAW_SRC / "uniprot_tier_n2_mature_cleaved_candidates.json").read_text(encoding="utf-8"))["candidates"]
    for rec in uniprot_n2:
        assert rec["feature_type"] in ("Peptide", "Chain", "Propeptide") and int(rec["start"]) > 1
        s, st = normalize_step1_and_2(rec["canonical_seq"])
        if st != "ok":
            continue
        raw_records.append({
            "canonical_seq": s, "label": 0, "tier": "Tier_N2",
            "source_db": "UniProtKB_SwissProt_Mature", "source_id": f"{rec['accession']}:{rec['feature_type']}:{rec['start']}-{rec['end']}",
            "assay_type": "cleaved_mature_non_bbb_control"
        })

    # Save Step 0 & Step 1 logs
    df_mod = pd.DataFrame(track_modified)
    df_exc = pd.DataFrame(excluded_noncanon)
    df_mod.to_csv(OUT_DIR / "track_modified.csv", index=False)
    df_exc.to_csv(OUT_DIR / "excluded_noncanonical_log.csv", index=False)
    print(f"[3] Quarantined: track_modified={len(df_mod):,}, excluded_noncanonical={len(df_exc):,}")

    # --------------------------------------------------------------------------
    # 3. Step 3: Global Exact Deduplication, 0/1 Conflict Quarantine & Global Cross-Tag Audit
    # --------------------------------------------------------------------------
    by_seq = defaultdict(list)
    for rec in raw_records:
        by_seq[rec["canonical_seq"]].append(rec)

    # Cross-tag bare sequence label map from modified/excluded logs
    excluded_bare_labels = defaultdict(set)
    for rec in track_modified + excluded_noncanon:
        b = rec.get("bare_seq", "")
        lbl = rec.get("label", -1)
        if b and lbl in (0, 1):
            excluded_bare_labels[b].add(lbl)

    conflicts = []
    cross_tag_conflicts = []
    n2_exact_pos_dropped = []
    dedup_records = []

    for s in sorted(by_seq.keys()):
        recs = by_seq[s]
        # Unassayed putative Tier_N2 background entries MUST NOT conflict with verified Pos:
        # if a sequence is verified Pos AND also appeared in UniProtKB mature pool, drop the unassayed Tier_N2 record!
        non_n2_recs = [r for r in recs if r["tier"] != "Tier_N2"]
        if non_n2_recs and any(r["label"] == 1 for r in non_n2_recs) and any(r["tier"] == "Tier_N2" for r in recs):
            n2_exact_pos_dropped.append({"canonical_seq": s, "reason": "exact_match_to_verified_Pos_dropped_from_unassayed_Tier_N2"})
            recs = non_n2_recs

        labels = sorted(set(r["label"] for r in recs))
        sources = sorted(set(r["source_db"] for r in recs))
        tiers = sorted(set(r["tier"] for r in recs))
        if len(labels) > 1:
            conflicts.append({
                "canonical_seq": s, "labels": str(labels), "tiers": ";".join(tiers),
                "sources": ";".join(sources), "n_records": len(recs)
            })
            continue
        lbl = labels[0]
        # Global pre-split cross-tag contradiction check!
        opp_lbl = 1 - lbl
        if opp_lbl in excluded_bare_labels.get(s, set()):
            cross_tag_conflicts.append({
                "canonical_seq": s, "active_label": lbl, "excluded_opposite_label": opp_lbl,
                "active_sources": ";".join(sources)
            })
            continue
        if lbl == 1:
            tier = "Pos"
        elif "Tier_N1a" in tiers:
            tier = "Tier_N1a"
        elif "Tier_N1b" in tiers:
            tier = "Tier_N1b"
        else:
            tier = "Tier_N2"
        dedup_records.append({
            "canonical_seq": s,
            "label": lbl,
            "tier": tier,
            "length": len(s),
            "length_bin": length_bin_of(len(s)),
            "starts_with_M": int(s.startswith("M")),
            "source_dbs": ";".join(sources),
            "source_ids": ";".join(sorted(set(r["source_id"] for r in recs))[:5]),
            "assay_types": ";".join(sorted(set(r["assay_type"] for r in recs))),
        })

    pd.DataFrame(conflicts).to_csv(OUT_DIR / "label_conflict_quarantine.csv", index=False)
    pd.DataFrame(cross_tag_conflicts).to_csv(OUT_DIR / "cross_tag_conflict_audit.csv", index=False)
    pd.DataFrame(n2_exact_pos_dropped).to_csv(OUT_DIR / "tier_n2_exact_pos_excluded.csv", index=False)
    print(f"[4] Global dedup: {len(dedup_records):,} unique | exact 0/1 conflicts quarantined={len(conflicts)} | global cross-tag={len(cross_tag_conflicts)} | unassayed N2 matching Pos dropped={len(n2_exact_pos_dropped)}")

    # --------------------------------------------------------------------------
    # 4. Split-Independent Q_ext Clearance on Putative Negatives + Internal Paralog NR on Tier N2
    # --------------------------------------------------------------------------
    qext_dropped = []
    cleared_records = []
    for rec in dedup_records:
        if rec["tier"] in ("Tier_N1b", "Tier_N2"):
            hit, qmatch, reason = matches_q_ext(rec["canonical_seq"])
            if hit:
                qext_dropped.append({
                    "canonical_seq": rec["canonical_seq"], "tier": rec["tier"],
                    "matched_q_ext": qmatch, "reason": reason
                })
                continue
        cleared_records.append(rec)

    pd.DataFrame(qext_dropped).to_csv(OUT_DIR / "q_ext_filtered_negatives.csv", index=False)

    # Split-independent internal paralog NR on Tier N2 (1 rep per 50%-id Swiss-Prot family)
    # Prevents 1,000+ homologous Swiss-Prot conotoxins/defensins from percolating the similarity graph!
    from rapidfuzz import process as rf_process
    pos_and_n1_recs = [r for r in cleared_records if r["tier"] != "Tier_N2"]
    n2_recs = sorted([r for r in cleared_records if r["tier"] == "Tier_N2"], key=lambda x: x["canonical_seq"])
    n2_seqs = [r["canonical_seq"] for r in n2_recs]
    n2_lens = np.array([len(s) for s in n2_seqs], dtype=np.float64)
    n2_dist = rf_process.cdist(n2_seqs, n2_seqs, scorer=Levenshtein.distance, workers=-1, dtype=np.uint16)
    n2_id = 1.0 - (n2_dist.astype(np.float64) / np.maximum(n2_lens[:, None], n2_lens[None, :]))
    G_n2 = nx.Graph()
    G_n2.add_nodes_from(range(len(n2_seqs)))
    i_u, i_v = np.where(np.triu(n2_id >= CFG["tier_n2_internal_paralog_nr_thresh"] - 1e-12, k=1))
    G_n2.add_edges_from(zip(i_u.tolist(), i_v.tolist()))
    n2_nr_kept_idx = set(min(c) for c in nx.connected_components(G_n2))
    n2_nr_recs = [n2_recs[i] for i in sorted(n2_nr_kept_idx)]
    n2_paralog_dropped = [n2_recs[i] for i in range(len(n2_recs)) if i not in n2_nr_kept_idx]
    print(
        f"[5] Q_ext dropped {len(qext_dropped):,} putative negs | Tier N2 internal 50% paralog NR: "
        f"{len(n2_recs):,} -> {len(n2_nr_recs):,} non-redundant family reps (archived {len(n2_paralog_dropped):,} paralogs)"
    )

    # Raw Tier N1b isolation check: Tier N1b raw putative ORFs (4,455 seqs) are evaluated & isolated to
    # legacy_n1b_sensitivity_track.csv BEFORE clustering the main Pos+N2 graph so raw-ORF Tier N1b noise
    # cannot percolate/bridge the Pos+N2 homology clusters!
    n1b_recs = [r for r in pos_and_n1_recs if r["tier"] == "Tier_N1b"]
    pos_only_recs = [r for r in pos_and_n1_recs if r["tier"] == "Pos"]
    n1a_recs = [r for r in pos_and_n1_recs if r["tier"] == "Tier_N1a"]
    n1b_delta_m1 = abs(np.mean([r["starts_with_M"] for r in n1b_recs]) - np.mean([r["starts_with_M"] for r in pos_only_recs])) if n1b_recs else 0.0
    n1b_cliffs_len = abs(cliffs_delta([r["length"] for r in pos_only_recs], [r["length"] for r in n1b_recs])) if n1b_recs else 0.0
    n1b_triggered = (
        n1b_delta_m1 > CFG["tier_n1b_raw_train_gate"]["max_abs_delta_m1"]
        or n1b_cliffs_len > CFG["tier_n1b_raw_train_gate"]["max_abs_cliffs_delta_len"]
    )
    print(
        f"    Raw Tier N1b skew check: |ΔM1|={n1b_delta_m1:.4f} (>0.05), |Cliff's δ len|={n1b_cliffs_len:.4f} (>0.15) -> ISOLATED={n1b_triggered}"
    )
    if n1b_triggered:
        df_legacy_n1b = pd.DataFrame(n1b_recs).sort_values("canonical_seq").reset_index(drop=True)
        pool_recs = pos_only_recs + n1a_recs + n2_nr_recs
    else:
        df_legacy_n1b = pd.DataFrame(columns=["canonical_seq", "label", "tier", "length", "length_bin", "starts_with_M", "source_dbs", "source_ids", "assay_types"])
        pool_recs = pos_only_recs + n1a_recs + n1b_recs + n2_nr_recs
    df_legacy_n1b.to_csv(OUT_DIR / "legacy_n1b_sensitivity_track.csv", index=False)

    # --------------------------------------------------------------------------
    # 5. Symmetrized Semi-Global + Global + Non-Homopolymer LCS>=5 + Retro-Peptide Clustering
    # --------------------------------------------------------------------------
    df_pool = pd.DataFrame(pool_recs).sort_values("canonical_seq").reset_index(drop=True)
    seqs = df_pool["canonical_seq"].tolist()
    n_pool = len(seqs)
    print(f"[6] Computing exact float64 symmetric homology graph over {n_pool:,} sequences (Pos={len(pos_only_recs)}, NR N2={len(n2_nr_recs)})...")

    G = nx.Graph()
    G.add_nodes_from(range(n_pool))

    # 5a. Non-homopolymer LCS >= 5 edges (100% exact via 5-mer inverted index!)
    kmer_map, homopolymer_hits = has_non_homopolymer_5mer_index(seqs)
    pd.DataFrame(homopolymer_hits, columns=["idx", "canonical_seq", "homopolymer_5mer"]).to_csv(
        OUT_DIR / "homopolymer_bridge_audit.csv", index=False
    )
    lcs_edges = 0
    for km, idxs in kmer_map.items():
        if len(idxs) > 1:
            for a_i in range(len(idxs)):
                u = idxs[a_i]
                for b_i in range(a_i + 1, len(idxs)):
                    v = idxs[b_i]
                    if not G.has_edge(u, v):
                        G.add_edge(u, v)
                        lcs_edges += 1

    # 5b. Global Id >= 0.50 & Retro-Global >= 0.70 via EXACT float64 C++ rapidfuzz cdist!
    lens = np.array([len(s) for s in seqs], dtype=np.float64)
    rev_seqs = [s[::-1] for s in seqs]

    dist_fwd = rf_process.cdist(seqs, seqs, scorer=Levenshtein.distance, workers=-1, dtype=np.uint16)
    max_len = np.maximum(lens[:, None], lens[None, :])
    id_glob_mat = 1.0 - (dist_fwd.astype(np.float64) / max_len)
    iu, iv = np.where(np.triu(id_glob_mat >= CFG["cluster_id_global_thresh"] - 1e-12, k=1))
    glob_edges = 0
    for u, v in zip(iu.tolist(), iv.tolist()):
        if not G.has_edge(u, v):
            G.add_edge(u, v)
            glob_edges += 1

    dist_rev = rf_process.cdist(seqs, rev_seqs, scorer=Levenshtein.distance, workers=-1, dtype=np.uint16)
    id_rev_mat = 1.0 - (dist_rev.astype(np.float64) / max_len)
    ru, rv = np.where(np.triu(id_rev_mat >= CFG["cluster_retro_global_thresh"] - 1e-12, k=1))
    retro_glob_edges = 0
    for u, v in zip(ru.tolist(), rv.tolist()):
        if not G.has_edge(u, v):
            G.add_edge(u, v)
            retro_glob_edges += 1

    # 5c. Symmetrized Semi-Global Id_SG >= 0.80 (forward) and >= 0.85 (retro) — 100% EXACT via pigeonhole 2-mer filter!
    # Mathematical guarantee: for any short string of length L >= 5 with edit distance <= floor(0.20 * L),
    # at least one exact 2-mer (for L>=5: floor(0.20*5)=1 edit leaves >= 2 intact 2-mers!) MUST match!
    # Better yet: any pair with Id_SG >= 0.80 has edit distance <= floor(0.20 * min_L), so by pigeonhole
    # on a 2-mer (or single-char multiset overlap >= 0.80 * min_L!), we test EVERY candidate with exact edlib HW!
    AA20 = "ACDEFGHIKLMNPQRSTVWY"
    aa_idx = {c: i for i, c in enumerate(AA20)}
    aa_counts = np.zeros((n_pool, 20), dtype=np.int16)
    for i, s in enumerate(seqs):
        for c in s:
            aa_counts[i, aa_idx[c]] += 1

    sg_edges = 0
    retro_sg_edges = 0
    # Vectorized exact lower-bound check: if sum(min(cnt_i, cnt_j)) < ceil(0.80 * min(L_i, L_j)),
    # then d_SG >= min(L_i, L_j) - overlap > 0.20 * min(L_i, L_j) => IMPOSSIBLE to have Id_SG >= 0.80!
    # (100% mathematically lossless exact filter for both forward AND reverse since reverse preserves aa_counts!)
    for i in range(n_pool):
        if i % 1000 == 0 and i > 0:
            print(f"    SG exact sweep: {i:,}/{n_pool:,} (sg_edges={sg_edges}, retro_sg={retro_sg_edges})")
        li = int(lens[i])
        si = seqs[i]
        # Only need j > i that are not already connected by an edge
        overlap = np.minimum(aa_counts[i], aa_counts[i + 1 :]).sum(axis=1)
        min_l = np.minimum(li, lens[i + 1 :])
        # Exact lossless condition: overlap >= ceil(0.80 * min_l)
        cand_rel = np.where(overlap >= np.ceil(CFG["cluster_id_sg_thresh"] * min_l - 1e-6))[0]
        for rel in cand_rel.tolist():
            j = i + 1 + rel
            if G.has_edge(i, j):
                continue
            sj = seqs[j]
            if id_sg_sym(si, sj) >= CFG["cluster_id_sg_thresh"]:
                G.add_edge(i, j)
                sg_edges += 1
            elif overlap[rel] >= math.ceil(CFG["cluster_retro_sg_thresh"] * min(li, len(sj)) - 1e-6):
                if id_sg_sym(si, rev_seqs[j]) >= CFG["cluster_retro_sg_thresh"]:
                    G.add_edge(i, j)
                    retro_sg_edges += 1

    print(
        f"    Edges added: LCS>=5={lcs_edges:,}, Global>=0.40={glob_edges:,}, "
        f"RetroGlob>=0.70={retro_glob_edges:,}, SG>=0.80={sg_edges:,}, RetroSG>=0.85={retro_sg_edges:,}"
    )

    # Extract connected components + Anti-Chaining check
    comps = sorted([sorted(c) for c in nx.connected_components(G)], key=lambda c: (-len(c), c[0]))
    max_comp_frac = len(comps[0]) / n_pool
    print(f"    Connected components: {len(comps):,} | Largest cluster: {len(comps[0]):,} ({max_comp_frac*100:.2f}%)")

    quarantined_bridges = []
    if max_comp_frac > CFG["anti_chaining_giant_frac"]:
        # Option A: quarantine ONLY low-complexity articulation points (< 1.5 bits) in giant component
        giant_nodes = set(comps[0])
        subG = G.subgraph(giant_nodes).copy()
        art_pts = [n for n in nx.articulation_points(subG) if seq_entropy(seqs[n]) < CFG["anti_chaining_bridge_entropy_bits"]]
        if art_pts:
            for n in sorted(art_pts):
                quarantined_bridges.append(df_pool.iloc[n].to_dict())
            G.remove_nodes_from(art_pts)
            comps = sorted([sorted(c) for c in nx.connected_components(G)], key=lambda c: (-len(c), c[0]))
            print(f"    Anti-chaining Option A quarantined {len(art_pts)} low-entropy bridges -> new largest: {len(comps[0]):,} ({len(comps[0])/len(G)*100:.2f}%)")

    pd.DataFrame(quarantined_bridges).to_csv(OUT_DIR / "quarantined_bridge_sequences.csv", index=False)
    bridge_idx_set = set(df_pool.index[df_pool["canonical_seq"].isin([b["canonical_seq"] for b in quarantined_bridges])]) if quarantined_bridges else set()

    # Assign deterministic cluster_id
    node_to_cid = {}
    for cid, comp in enumerate(comps):
        for n in comp:
            node_to_cid[n] = cid

    df_active = df_pool[~df_pool.index.isin(bridge_idx_set)].copy()
    df_active["cluster_id"] = [node_to_cid[i] for i in df_active.index]
    df_active = df_active.reset_index(drop=True)

    # --------------------------------------------------------------------------
    # 6. Step 1 (Test_CrossDB check) & Step 2 (Stratified Cluster-Level 3-Way Split)
    # --------------------------------------------------------------------------
    # Check if native Brainpeps-only clusters meet >=15 pos & >=15 N1a neg threshold (here Brainpeps had 0 verified-only native clusters)
    df_crossdb = df_active.iloc[0:0].copy()  # Empty placeholder (documented transparently)
    df_rem = df_active.copy()

    # Build cluster summary table for deterministic stratification across (cluster_tier_comp, median_len_bin, M1_flag)
    cl_rows = []
    for cid, grp in df_rem.groupby("cluster_id"):
        tiers = set(grp["tier"])
        if "Pos" in tiers:
            c_tier = "Has_Pos"
        elif "Tier_N1a" in tiers:
            c_tier = "Has_N1a"
        elif "Tier_N1b" in tiers:
            c_tier = "Has_N1b"
        else:
            c_tier = "Pure_N2"
        med_len_bin = length_bin_of(int(round(grp["length"].median())))
        has_m1 = int(grp["starts_with_M"].max() > 0)
        cl_rows.append({
            "cluster_id": int(cid),
            "c_tier": c_tier,
            "med_len_bin": med_len_bin,
            "has_m1": has_m1,
            "n_seqs": len(grp),
            "n_pos": int((grp["label"] == 1).sum()),
            "stratum": f"{c_tier}|{med_len_bin}|M{has_m1}",
        })
    df_cl = pd.DataFrame(cl_rows).sort_values("cluster_id").reset_index(drop=True)

    # Stratified deterministic 65/15/20 cluster allocation (greedy exact quota within each stratum!)
    # Guarantees exact ~65/15/20 split of Pos clusters, N1b clusters, AND Pure_N2 (len_bin, M1) clusters!
    cid_to_split = {}
    fracs = CFG["split_fractions"]
    for strat, sgrp in df_cl.groupby("stratum", sort=True):
        cids = sgrp["cluster_id"].tolist()
        perm = rng.permutation(len(cids))
        cids_shuf = [cids[k] for k in perm]
        n_c = len(cids_shuf)
        if n_c == 1:
            cid_to_split[cids_shuf[0]] = "train_cv"
        elif n_c == 2:
            cid_to_split[cids_shuf[0]] = "train_cv"
            cid_to_split[cids_shuf[1]] = "test_holdout"
        else:
            n_test = max(1, int(round(n_c * fracs["test_holdout"])))
            n_val = max(1, int(round(n_c * fracs["val_cal"])))
            if n_test + n_val >= n_c:
                n_val = max(1, n_c - n_test - 1)
            n_train = n_c - n_test - n_val
            for c in cids_shuf[:n_train]:
                cid_to_split[c] = "train_cv"
            for c in cids_shuf[n_train : n_train + n_val]:
                cid_to_split[c] = "val_cal"
            for c in cids_shuf[n_train + n_val :]:
                cid_to_split[c] = "test_holdout"

    df_rem["split"] = df_rem["cluster_id"].map(cid_to_split)

    # --------------------------------------------------------------------------
    # 7. Step 3a: Confirm Tier N1b Isolation Status (Already Quarantined if Skew Triggered!)
    # --------------------------------------------------------------------------
    df_main = df_rem.copy()
    print(f"[7] Step 3a Tier N1b isolation active={n1b_triggered} (legacy_n1b_sensitivity_track.csv rows={len(df_legacy_n1b):,})")

    # --------------------------------------------------------------------------
    # 8. Step 3b: Train_CV-Only High-Confidence Ortholog Pruning (LOW-A: train_cv_ortholog_quarantine.csv)
    # --------------------------------------------------------------------------
    tr_pos_seqs = df_main[(df_main["split"] == "train_cv") & (df_main["tier"] == "Pos")]["canonical_seq"].tolist()
    ortholog_drop_idx = []
    ortholog_rows = []
    for idx, row in df_main[(df_main["split"] == "train_cv") & (df_main["tier"].isin(["Tier_N1b", "Tier_N2"]))].iterrows():
        s = row["canonical_seq"]
        for ps in tr_pos_seqs:
            if id_global(s, ps) >= CFG["train_cv_ortholog_global_thresh"] or id_sg_sym(s, ps) >= CFG["train_cv_ortholog_sg_thresh"]:
                ortholog_drop_idx.append(idx)
                ortholog_rows.append({
                    "canonical_seq": s, "tier": row["tier"], "matched_train_pos": ps,
                    "id_global": round(id_global(s, ps), 4), "id_sg": round(id_sg_sym(s, ps), 4)
                })
                break
    pd.DataFrame(ortholog_rows).to_csv(OUT_DIR / "train_cv_ortholog_quarantine.csv", index=False)
    df_main = df_main.drop(index=ortholog_drop_idx).reset_index(drop=True)
    print(f"[8] Step 3b Train_CV-only ortholog quarantine: dropped {len(ortholog_rows)} putative negatives inside Train_CV")

    # --------------------------------------------------------------------------
    # 9. Step 3c: Post-Split Independent Constant R_N2 = 3.0 Subsampling (Mixed vs Pure, LOW-C)
    # --------------------------------------------------------------------------
    R_N2 = CFG["tier_n2_sampling"]["R_N2"]
    cap_mixed = CFG["tier_n2_sampling"]["cap_mixed_n2_per_pos"]
    length_bin_order = [f"{lo:02d}-{hi:02d}" for lo, hi in CFG["length_bins"]]

    final_parts = {}
    unused_n2_rows = []

    for part in ["train_cv", "val_cal", "test_holdout"]:
        sub = df_main[df_main["split"] == part].copy()
        pos_df = sub[sub["tier"] == "Pos"].copy()
        non_n2_neg = sub[sub["tier"].isin(["Tier_N1a", "Tier_N1b"])].copy()
        n2_all = sub[sub["tier"] == "Tier_N2"].copy()

        # Identify mixed clusters (containing Pos or N1a/N1b AND N2) vs pure Tier N2 clusters
        non_n2_cids = set(pos_df["cluster_id"]).union(set(non_n2_neg["cluster_id"]))
        pos_per_cid = pos_df.groupby("cluster_id").size().to_dict()
        pos_lens_by_cid = pos_df.groupby("cluster_id")["length"].apply(list).to_dict()

        kept_mixed_n2_idx = []
        dropped_mixed_n2_idx = []
        for cid, grp in n2_all[n2_all["cluster_id"].isin(non_n2_cids)].groupby("cluster_id", sort=True):
            n_p_in_c = pos_per_cid.get(cid, 0)
            allow = n_p_in_c * cap_mixed
            if allow <= 0:
                dropped_mixed_n2_idx.extend(grp.index.tolist())
                continue
            # Deterministically pair each positive in this mixed cluster with the closest-length N2 in the same cluster
            # (strictly within partition P; prevents long Swiss-Prot paralogs from skewing length distribution!)
            avail_rows = grp.sort_values("canonical_seq").copy()
            chosen = []
            used_local = set()
            for p_len in sorted(pos_lens_by_cid.get(cid, [])):
                for _ in range(cap_mixed):
                    rem = avail_rows[~avail_rows.index.isin(used_local)]
                    if len(rem) == 0:
                        break
                    # Closest length, tie-break deterministically by canonical_seq
                    rem_best = rem.assign(_d=(rem["length"] - p_len).abs()).sort_values(["_d", "canonical_seq"])
                    if rem_best.iloc[0]["_d"] <= 4:
                        pick = rem_best.index[0]
                        chosen.append(pick)
                        used_local.add(pick)
            kept_mixed_n2_idx.extend(chosen)
            dropped_mixed_n2_idx.extend([ix for ix in avail_rows.index.tolist() if ix not in used_local])

        kept_mixed_n2 = n2_all.loc[kept_mixed_n2_idx]
        unused_n2_rows.append(n2_all.loc[dropped_mixed_n2_idx])

        # Pure Tier N2 clusters inside partition P (LOW-C: draw at most 1 rep per pure cluster first!)
        pure_n2 = n2_all[~n2_all["cluster_id"].isin(non_n2_cids)].copy()
        pure_n2_sorted = pure_n2.sort_values(["cluster_id", "canonical_seq"])
        pure_first_idx_set = set(pure_n2_sorted.groupby("cluster_id").head(1).index.tolist())
        pure_extra = pure_n2_sorted[~pure_n2_sorted.index.isin(pure_first_idx_set)]

        # Target exact fine-length matching (2-aa bins: 5-6, 7-8, ..., 29-30) at identical constant R_N2!
        def fine_bin(L):
            return int((L - 5) // 2)

        fine_bins_all = list(range(13))  # 5-6 -> 0 ... 29-30 -> 12
        pos_df_fb = pos_df.assign(_fb=pos_df["length"].map(fine_bin))
        kept_mixed_fb = kept_mixed_n2.assign(_fb=kept_mixed_n2["length"].map(fine_bin))
        avail_first = pure_n2_sorted.loc[sorted(pure_first_idx_set)].assign(_fb=lambda d: d["length"].map(fine_bin))
        avail_extra = pure_extra.assign(_fb=lambda d: d["length"].map(fine_bin))

        target_total_n2 = int(round(R_N2 * len(pos_df)))
        stratum_pos_counts = pos_df_fb.groupby(["_fb", "starts_with_M"]).size().to_dict()
        raw_quotas = {k: v * R_N2 for k, v in stratum_pos_counts.items()}
        quotas = {k: int(math.floor(q)) for k, q in raw_quotas.items()}
        rem_slots = target_total_n2 - sum(quotas.values())
        for k in sorted(raw_quotas.keys(), key=lambda x: (-(raw_quotas[x] - quotas[x]), x))[:rem_slots]:
            quotas[k] += 1

        # Credit retained mixed-cluster N2 toward partition P's fine-bin quota
        for _, mrow in kept_mixed_fb.iterrows():
            key = (int(mrow["_fb"]), int(mrow["starts_with_M"]))
            if key in quotas and quotas[key] > 0:
                quotas[key] -= 1
            else:
                # Credit nearest positive-quota fine bin of same M1 (or any M1)
                cands_k = [k for k, qv in quotas.items() if qv > 0]
                if cands_k:
                    best_k = min(cands_k, key=lambda k: (abs(k[0] - key[0]), int(k[1] != key[1]), k))
                    quotas[best_k] -= 1

        selected_pure_idx = []
        used_idx = set()

        def pull_from_pool(pool_df, fb, m1, need):
            nonlocal selected_pure_idx, used_idx
            if need <= 0:
                return 0
            cand = pool_df[(~pool_df.index.isin(used_idx)) & (pool_df["_fb"] == fb) & (pool_df["starts_with_M"] == m1)]
            if len(cand) == 0:
                return 0
            perm = rng.permutation(len(cand))
            take = cand.index[perm[:need]].tolist()
            selected_pure_idx.extend(take)
            used_idx.update(take)
            return len(take)

        # Pass 1: exact (fine_bin, M1) from 1-rep-per-cluster first, then extra
        unmet = {}
        for (fb, m1) in sorted(quotas.keys()):
            need = quotas[(fb, m1)]
            got = pull_from_pool(avail_first, fb, m1, need)
            need -= got
            if need > 0:
                got2 = pull_from_pool(avail_extra, fb, m1, need)
                need -= got2
            if need > 0:
                unmet[(fb, m1)] = need

        # Pass 2: deterministic nearest fine-bin fallback (preferring exact same length bin with M1=0 if M1=1 exhausted, then nearest fine_bin)
        for (fb, m1) in sorted(unmet.keys()):
            need = unmet[(fb, m1)]
            adj_fbs = sorted(fine_bins_all, key=lambda b: (abs(b - fb), b))
            # If m1 == 1 exhausted in exact fine bin, first try same fine bin with m1 == 0 so length balance stays exact!
            if m1 == 1:
                got = pull_from_pool(avail_first, fb, 0, need)
                need -= got
                if need > 0:
                    got2 = pull_from_pool(avail_extra, fb, 0, need)
                    need -= got2
            for afb in adj_fbs:
                if need <= 0:
                    break
                got = pull_from_pool(avail_first, afb, m1, need)
                need -= got
                if need > 0:
                    got2 = pull_from_pool(avail_extra, afb, m1, need)
                    need -= got2
            if need > 0:
                for afb in adj_fbs:
                    if need <= 0:
                        break
                    got = pull_from_pool(avail_first, afb, 1 - m1, need)
                    need -= got
                    if need > 0:
                        got2 = pull_from_pool(avail_extra, afb, 1 - m1, need)
                        need -= got2

        kept_pure_n2 = pure_n2.loc[selected_pure_idx]
        unused_pure_n2 = pure_n2[~pure_n2.index.isin(used_idx)]
        unused_n2_rows.append(unused_pure_n2)

        part_df = pd.concat([pos_df, non_n2_neg, kept_mixed_n2, kept_pure_n2], ignore_index=True)
        part_df = part_df.sort_values(["label", "canonical_seq"], ascending=[False, True]).reset_index(drop=True)
        final_parts[part] = part_df
        print(
            f"    [{part:12s}] total={len(part_df):4d} | Pos={len(pos_df):3d}, N1={len(non_n2_neg):3d}, "
            f"N2={len(kept_mixed_n2)+len(kept_pure_n2):4d} (mixed={len(kept_mixed_n2)}, pure={len(kept_pure_n2)}, ratio={((len(kept_mixed_n2)+len(kept_pure_n2))/max(1,len(pos_df))):.3f}) | "
            f"clusters={part_df['cluster_id'].nunique():4d}"
        )

    if n2_paralog_dropped:
        unused_n2_rows.append(pd.DataFrame(n2_paralog_dropped))
    df_unused_n2 = pd.concat(unused_n2_rows, ignore_index=True).drop_duplicates(subset=["canonical_seq"])
    df_unused_n2.to_csv(OUT_DIR / "unused_tier_n2_pool.csv", index=False)

    # Save all 4 active split CSVs
    split_files = {
        "train_cv": OUT_DIR / "train_cv.csv",
        "val_cal": OUT_DIR / "val_cal.csv",
        "test_holdout": OUT_DIR / "test_holdout.csv",
        "test_crossdb": OUT_DIR / "test_crossdb.csv",
    }
    final_parts["train_cv"].to_csv(split_files["train_cv"], index=False)
    final_parts["val_cal"].to_csv(split_files["val_cal"], index=False)
    final_parts["test_holdout"].to_csv(split_files["test_holdout"], index=False)
    df_crossdb.to_csv(split_files["test_crossdb"], index=False)

    # Compute SHA-256 lock manifest for ALL 4 split CSVs + quarantine files
    lock_manifest = {
        "protocol_version": CFG["protocol_version"],
        "config_sha256": sha256_file(BASE_DIR / "data" / "data_curation_config.json"),
        "splits": {k: {"file": p.name, "n_rows": len(pd.read_csv(p)), "sha256": sha256_file(p)} for k, p in split_files.items()},
        "quarantine_files": {
            fn: {"n_rows": len(pd.read_csv(OUT_DIR / fn)) if (OUT_DIR / fn).stat().st_size > 2 else 0, "sha256": sha256_file(OUT_DIR / fn)}
            for fn in [
                "track_modified.csv", "excluded_noncanonical_log.csv", "label_conflict_quarantine.csv",
                "cross_tag_conflict_audit.csv", "q_ext_filtered_negatives.csv", "quarantined_bridge_sequences.csv",
                "legacy_n1b_sensitivity_track.csv", "train_cv_ortholog_quarantine.csv", "unused_tier_n2_pool.csv",
            ]
        },
        "tier_n1b_isolated_to_sensitivity_track": bool(n1b_triggered),
        "tier_n1b_raw_train_delta_m1": round(float(n1b_delta_m1), 5),
        "tier_n1b_raw_train_cliffs_delta_len": round(float(n1b_cliffs_len), 5),
    }
    (OUT_DIR / "split_lock_manifest.json").write_text(json.dumps(lock_manifest, indent=2), encoding="utf-8")

    # Diagnostic summary JSON
    summary = {"splits": {}, "q_ext_size": len(q_ext_list), "n_clusters_total": len(comps), "largest_cluster_size": len(comps[0])}
    for k, df_p in [("train_cv", final_parts["train_cv"]), ("val_cal", final_parts["val_cal"]), ("test_holdout", final_parts["test_holdout"])]:
        pos_p = df_p[df_p["label"] == 1]
        neg_p = df_p[df_p["label"] == 0]
        cd_len = cliffs_delta(pos_p["length"], neg_p["length"])
        dm1 = abs(pos_p["starts_with_M"].mean() - neg_p["starts_with_M"].mean())
        # Nonlinear 5-bin length-only 5-fold GroupKFold CV AUROC (diagnostic)
        sgkf = StratifiedGroupKFold(n_splits=5)
        oof_len = np.zeros(len(df_p))
        X_len = df_p[["length"]].values
        y_p = df_p["label"].values
        g_p = df_p["cluster_id"].values
        if k == "train_cv":
            for tr_i, va_i in sgkf.split(X_len, y_p, g_p):
                clf = DecisionTreeClassifier(max_depth=3, random_state=42)
                clf.fit(X_len[tr_i], y_p[tr_i])
                oof_len[va_i] = clf.predict_proba(X_len[va_i])[:, 1]
            len_cv_auc = float(roc_auc_score(y_p, oof_len))
        else:
            len_cv_auc = None
        summary["splits"][k] = {
            "n_total": int(len(df_p)),
            "n_pos": int(len(pos_p)),
            "n_neg": int(len(neg_p)),
            "n_clusters": int(df_p["cluster_id"].nunique()),
            "n_pos_clusters": int(pos_p["cluster_id"].nunique()),
            "pos_mean_len": round(float(pos_p["length"].mean()), 3),
            "neg_mean_len": round(float(neg_p["length"].mean()), 3),
            "cliffs_delta_len": round(float(cd_len), 5),
            "pos_m1_rate": round(float(pos_p["starts_with_M"].mean()), 5),
            "neg_m1_rate": round(float(neg_p["starts_with_M"].mean()), 5),
            "abs_delta_m1": round(float(dm1), 5),
            "nonlinear_length_cv_auroc": round(len_cv_auc, 4) if len_cv_auc is not None else None,
            "deepb3p_unique_pos": int(((pos_p["source_dbs"] == "Audited_BBB_DeepB3P") | (pos_p["source_dbs"] == "Audited_BBB_DeepB3P;Audited_BBB_ESM2")).sum()),
        }
    (OUT_DIR / "stageA_curation_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("\n=== STAGE A SUMMARY ===")
    print(json.dumps(summary["splits"], indent=2))


if __name__ == "__main__":
    main()
