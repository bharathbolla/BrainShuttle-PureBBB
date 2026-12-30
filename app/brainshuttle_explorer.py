#!/usr/bin/env python3
"""
BrainShuttle-Explorer v2 (7-Tab Interactive Scientific Workspace):
Modeled after ChameleonCyc-Explorer v3 with Okabe-Ito colorblind-safe publication
typography, B.S.-level educational tooltips, live BBB peptide triage & mutation lab,
33-layer causal circuit console, Leave-Database-Out & Distance-Weighted Conformal
diagnostics, Live De Novo Masked Peptide Synthesis + Interactive 3D Viewer (ESMFold
/ 3Dmol.js PyMOL-style), Top-24 Wet-Lab Atlas, and 35-Track Benchmark Explorer.
"""

from __future__ import annotations

import html
import math
import subprocess
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.io as pio
import streamlit as st
import streamlit.components.v1 as components

from build_brainshuttle_bundle import (
    AA_LIST,
    BIOCHEM_FEATURE_NAMES,
    clean_sequence,
    featurize_peptide_biochem62,
)

APP_DIR = Path(__file__).resolve().parent
BUNDLE_PATH = APP_DIR / "brainshuttle_explorer_bundle.joblib"

st.set_page_config(
    page_title="BrainShuttle-Explorer | BBB Triage, Conformal AI, 33-Layer Circuits & De Novo 3D Design",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="auto",
)

# =============================================================================
# 1. OKABE-ITO COLORBLIND-SAFE PALETTE + PLOTLY PUBLICATION TEMPLATE
# =============================================================================
PALETTE = {
    "teal": "#009E73",     # BBB+ favorable / causal lift / high precision
    "blue": "#0072B2",     # Biophysical + RDKit descriptors / Tri-PLM
    "amber": "#E69F00",    # 2-Cys disulfide loop / caution / borderline
    "crimson": "#C00000",  # Acidic D/E brake / lytic risk / reject
    "purple": "#7C3AED",   # Sparse SAE switches / ESM-C
    "navy": "#0F172A",
    "slate": "#475569",
}

pio.templates["brainshuttle_pub"] = go.layout.Template(
    layout=go.Layout(
        paper_bgcolor="#FFFFFF",
        plot_bgcolor="#FFFFFF",
        colorway=[PALETTE["blue"], PALETTE["teal"], PALETTE["amber"], PALETTE["crimson"], PALETTE["purple"]],
        font=dict(family="Inter, -apple-system, BlinkMacSystemFont, Segoe UI, sans-serif", size=12, color="#000000"),
        title=dict(font=dict(size=15, color="#000000"), x=0.01, xanchor="left"),
        legend=dict(bgcolor="rgba(255,255,255,0.95)", bordercolor="#CBD5E1", borderwidth=1, font=dict(size=11, color="#000000")),
        xaxis=dict(
            color="#000000", title_font=dict(size=12, color="#000000"), tickfont=dict(size=11, color="#000000"),
            linecolor="#000000", linewidth=1.2, gridcolor="#E2E8F0", zeroline=True, zerolinecolor="#000000",
        ),
        yaxis=dict(
            color="#000000", title_font=dict(size=12, color="#000000"), tickfont=dict(size=11, color="#000000"),
            linecolor="#000000", linewidth=1.2, gridcolor="#E2E8F0",
        ),
        hovermode="closest",
        hoverlabel=dict(bgcolor="#FFFFFF", bordercolor="#0F172A", font=dict(size=12, color="#000000"), namelength=-1),
    )
)
pio.templates.default = "brainshuttle_pub"

# =============================================================================
# 2. EDUCATIONAL HOVER TOOLTIPS
# =============================================================================
TOOLTIPS = {
    "BBB Probability": (
        "Calibrated probability that a 5-30 AA linear peptide crosses the blood-brain barrier, "
        "computed from our frozen 62-descriptor Bio44 + RDKit Chem18 baseline trained strictly on Train_CV (n=557)."
    ),
    "Wet-Lab Triage": (
        "Precision-first synthesis gate calibrated on held-out Val_Cal (n=57): "
        "PASS (Prec90 >= 0.78, high-precision SPPS priority), BORDERLINE (Prec85 >= 0.68), or REJECT (< 0.68)."
    ),
    "90% Conformal Set": (
        "Finite-sample Mondrian (class-conditional) conformal prediction set calibrated on Val_Cal (n=57). "
        "Restores 90.8% empirical coverage (89.9% on <40% low-homology OOD peptides) by emitting {Uncertain} when unsure."
    ),
    "Nearest Train Identity": (
        "Exact maximum gapped Levenshtein sequence identity against all 557 training peptides. "
        "Below 40% indicates true out-of-distribution (low-homology) sequence territory."
    ),
    "Acidic Brake (L28 #3152)": (
        "Dominant negative causal circuit discovered in ESM-2 Layer 28 (Switch #3152). "
        "Detects negatively charged Asp/Glu (D/E) residues that electrostatically repel the anionic BBB glycocalyx."
    ),
    "2-Cys Loop (L27 #588 / L30H4)": (
        "Positive causal disulfide-loop circuit in ESM-2 Layer 27 (#588) paired with Attention Head L30H4 "
        "(3.71x Cys-to-Cys focus), which stabilizes protease-resistant cyclic turns across the barrier."
    ),
    "Arg/Trp Anchor (L29 #3346)": (
        "Positive causal membrane-partitioning switch in ESM-2 Layer 29 (#3346) tracking bidentate Arginine "
        "guanidinium H-bonding paired with interfacial Tryptophan indole anchoring."
    ),
    "SPPS Status": (
        "Solid-Phase Peptide Synthesis (SPPS) developability screen checking for Methionine oxidation, "
        "Asp-Gly/Asp-Pro aspartimide formation, N-terminal Gln/Asn cyclization, unpaired Cys thiols, and poly-hydrophobic runs."
    ),
}

PRESET_PEPTIDES = {
    "BSGP-09 (BrainShuttle-Gen 3D Lead, 2-Cys Loop)": "WLPCRRTRRTRCA",
    "Angiopep-2 (Clinical LRP1 Shuttle)": "TFFYGGSRGKRNNFKTEEY",
    "TAT(47-57) (Classic Cationic Shuttle)": "YGRKKRRQRRR",
    "CREKA (Short Homing Pentapeptide)": "CREKA",
    "Acidic Control (Endothelial-Repelled D/E Rich)": "ADEEGDDEEDKLE",
}

AA1_TO_AA3 = {
    "A": "ALA", "C": "CYS", "D": "ASP", "E": "GLU", "F": "PHE", "G": "GLY", "H": "HIS",
    "I": "ILE", "K": "LYS", "L": "LEU", "M": "MET", "N": "ASN", "P": "PRO", "Q": "GLN",
    "R": "ARG", "S": "SER", "T": "THR", "V": "VAL", "W": "TRP", "Y": "TYR",
}


def inject_css():
    st.markdown(
        """
        <style>
        .stApp, .stApp p, .stApp span, .stApp label, .stApp div, .stMarkdown, .stCaption,
        [data-testid="stCaptionContainer"], [data-testid="stCaptionContainer"] *,
        [data-testid="stWidgetLabel"], [data-testid="stWidgetLabel"] *,
        [data-testid="stCheckbox"] label, [data-testid="stCheckbox"] label *,
        [data-testid="stSidebar"] *, [data-testid="stSidebar"] label,
        .stTabs [data-baseweb="tab"], .stTabs [data-baseweb="tab"] *,
        h1, h2, h3, h4, h5, h6 {
            color: #000000 !important;
            opacity: 1 !important;
        }
        .stApp { background-color: #FFFFFF; }
        .bs-hero {
            background: linear-gradient(135deg, #0F172A 0%, #1E3A5F 100%);
            color: #FFFFFF !important; padding: 20px 26px; border-radius: 12px;
            margin-bottom: 18px; border-left: 6px solid #009E73;
        }
        .stApp .bs-hero, .stApp .bs-hero h1, .stApp .bs-hero h1 *, .stApp .bs-hero p, .stApp .bs-hero * {
            color: #FFFFFF !important;
            opacity: 1 !important;
        }
        .bs-hero h1 { font-size: 1.75rem; margin: 0 0 6px 0; }
        .bs-hero p { font-size: 0.95rem; margin: 0; }
        .kpi-card {
            background: #F8FAFC; border: 1px solid #000000; border-radius: 10px;
            padding: 14px 16px; border-top: 4px solid #0072B2; height: 100%;
        }
        .kpi-label { font-size: 0.78rem; font-weight: 600; color: #000000 !important; text-transform: uppercase; letter-spacing: 0.04em; }
        .kpi-value { font-size: 1.55rem; font-weight: 600; color: #000000 !important; margin: 4px 0; }
        .kpi-sub { font-size: 0.80rem; font-weight: 400; color: #000000 !important; }
        .tip-icon {
            display: inline-block; width: 15px; height: 15px; line-height: 15px;
            text-align: center; border-radius: 50%; background: #E2E8F0; color: #000000 !important;
            border: 1px solid #000000; font-size: 0.68rem; font-weight: 800; cursor: help; margin-left: 4px;
        }
        /* Discreet Bottom-Left Sidebar Authors (matching ChameleonCyc-Explorer) */
        .bs-sidebar-authors {
            margin-top: 10px; padding-top: 10px; border-top: 1px solid #CBD5E1;
            font-size: 0.80rem; line-height: 1.45; color: #000000 !important;
        }
        .bs-sidebar-authors strong {
            color: #000000 !important; font-weight: 700; display: block; margin-bottom: 2px;
        }
        /* Mobile & Tablet Responsive Layout (<= 768px) */
        @media (max-width: 768px) {
            .block-container {
                padding-top: 1rem !important;
                padding-left: 0.65rem !important;
                padding-right: 0.65rem !important;
                max-width: 100% !important;
            }
            .bs-hero { padding: 14px 16px; border-radius: 8px; margin-bottom: 12px; }
            .bs-hero h1 { font-size: 1.25rem !important; }
            .bs-hero p { font-size: 0.82rem !important; line-height: 1.35; }
            .kpi-card { padding: 10px 12px; margin-bottom: 8px; }
            .kpi-value { font-size: 1.25rem !important; }
            .kpi-label { font-size: 0.72rem !important; }
            .kpi-sub { font-size: 0.75rem !important; }
            .stTabs [data-baseweb="tab-list"] {
                overflow-x: auto !important;
                flex-wrap: nowrap !important;
                -webkit-overflow-scrolling: touch;
                gap: 4px;
                padding-bottom: 4px;
            }
            .stTabs [data-baseweb="tab"] {
                white-space: nowrap !important;
                font-size: 0.82rem !important;
                padding: 6px 10px !important;
            }
            .stButton > button {
                min-height: 44px !important;
                font-size: 0.90rem !important;
            }
            [data-testid="stCheckbox"] label {
                padding: 4px 0 !important;
            }
            table { font-size: 11px !important; }
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_pub_table(df: pd.DataFrame):
    """Render a crisp ACS/Nature-style HTML table with 100% pitch-black (#000000) text on high-contrast light headers."""
    th_cells = "".join(
        f'<th style="background:#E2E8F0;color:#000000 !important;font-weight:600;font-size:12px;'
        f'padding:8px 10px;text-align:left;border:1px solid #000000;border-bottom:2px solid #000000;">{html.escape(str(c))}</th>'
        for c in df.columns
    )
    rows_html = []
    for idx, row in df.iterrows():
        bg = "#FFFFFF" if idx % 2 == 0 else "#F1F5F9"
        tds = "".join(
            f'<td style="background:{bg};color:#000000 !important;font-weight:400;font-size:12px;'
            f'padding:7px 10px;border:1px solid #CBD5E1;">{html.escape(str(val))}</td>'
            for val in row.values
        )
        rows_html.append(f"<tr>{tds}</tr>")
    st.markdown(
        f'<div style="overflow-x:auto;margin:6px 0 12px 0;">'
        f'<table style="width:100%;border-collapse:collapse;border:1.5px solid #000000;">'
        f'<thead><tr>{th_cells}</tr></thead>'
        f'<tbody>{"".join(rows_html)}</tbody></table></div>',
        unsafe_allow_html=True,
    )


def style_pub_plotly(fig: go.Figure) -> go.Figure:
    """Enforce 100% pitch-black (#000000) typography on every Plotly title, axis, tick, legend, and annotation."""
    fig.update_layout(
        template="brainshuttle_pub",
        paper_bgcolor="#FFFFFF",
        plot_bgcolor="#FFFFFF",
        font=dict(color="#000000", size=12),
        title_font=dict(color="#000000", size=15),
        legend=dict(font=dict(color="#000000", size=11), bgcolor="#FFFFFF", bordercolor="#000000", borderwidth=1),
    )
    fig.update_xaxes(
        color="#000000",
        title_font=dict(color="#000000", size=12),
        tickfont=dict(color="#000000", size=11),
        linecolor="#000000",
        linewidth=1.5,
        gridcolor="#E2E8F0",
        zerolinecolor="#000000",
    )
    fig.update_yaxes(
        color="#000000",
        title_font=dict(color="#000000", size=12),
        tickfont=dict(color="#000000", size=11),
        linecolor="#000000",
        linewidth=1.5,
        gridcolor="#E2E8F0",
    )
    fig.update_annotations(font=dict(color="#000000", size=11))
    return fig


def render_kpi(label: str, value: str, sub: str = "", accent: str = "blue", tip_key: str = ""):
    color = PALETTE.get(accent, PALETTE["blue"])
    tip_html = ""
    if tip_key and tip_key in TOOLTIPS:
        esc = html.escape(TOOLTIPS[tip_key], quote=True)
        tip_html = f'<span class="tip-icon" title="{esc}">?</span>'
    st.markdown(
        f"""
        <div class="kpi-card" style="border-top-color:{color};">
            <div class="kpi-label">{html.escape(label)}{tip_html}</div>
            <div class="kpi-value">{html.escape(value)}</div>
            <div class="kpi-sub">{html.escape(sub)}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


@st.cache_resource
def load_bundle():
    if not BUNDLE_PATH.exists():
        st.error(f"Bundle missing at {BUNDLE_PATH}. Run build_brainshuttle_bundle.py first.")
        st.stop()
    return joblib.load(BUNDLE_PATH)


def levenshtein_identity(s1: str, s2: str) -> float:
    m, n = len(s1), len(s2)
    if m == 0 and n == 0:
        return 1.0
    prev = list(range(n + 1))
    for i in range(1, m + 1):
        curr = [i] + [0] * n
        c1 = s1[i - 1]
        for j in range(1, n + 1):
            cost = 0 if c1 == s2[j - 1] else 1
            curr[j] = min(prev[j] + 1, curr[j - 1] + 1, prev[j - 1] + cost)
        prev = curr
    return 1.0 - (prev[n] / max(m, n))


@st.cache_data(show_spinner=False)
def nearest_train_match(seq: str, train_seqs: tuple[str, ...], train_labels: tuple[int, ...]) -> tuple[float, str, int]:
    best_id, best_seq, best_lbl = 0.0, "", 0
    for r, lbl in zip(train_seqs, train_labels):
        ub = min(len(seq), len(r)) / max(len(seq), len(r), 1)
        if ub <= best_id:
            continue
        ident = levenshtein_identity(seq, r)
        if ident > best_id:
            best_id, best_seq, best_lbl = ident, r, lbl
    return best_id, best_seq, best_lbl


def apply_peptide_edits(
    seq: str,
    strip_de: bool,
    add_cys_loop: bool,
    boost_rw: bool,
    cap_lytic: bool = False,
    spps_clean: bool = False,
) -> tuple[str, list[dict], list[dict]]:
    """
    Apply deterministic white-box circuit counterfactuals cumulatively, returning:
      - final edited sequence
      - per-mutation log (for attribution table)
      - cumulative step_history (one row per active circuit for stacked horizontal alignment)
    """
    orig = list(clean_sequence(seq))
    if not orig:
        return "WLPCRRTRRTRCA", [], []
    s = list(orig)
    mut_log: list[dict] = []
    step_history: list[dict] = []

    if strip_de:
        new_pos = []
        for i, ch in enumerate(s):
            if ch in ("D", "E"):
                s[i] = "R"
                new_pos.append(i + 1)
                mut_log.append({
                    "pos": i + 1, "from": ch, "to": "R",
                    "circuit": "Acidic Brake OFF (L28 #3152)",
                    "reason": "Eliminates endothelial-repelling anionic D/E residue",
                })
        step_history.append({
            "row_label": "+ Acidic Brake OFF",
            "circuit_desc": "Clamp Acidic Brake OFF (L28 #3152)",
            "seq": "".join(s[:30]),
            "new_pos": set(new_pos),
            "bg": "#FEE2E2", "fg": "#991B1B", "tag": "DE",
        })

    if add_cys_loop:
        new_pos = []
        if s.count("C") < 2 and len(s) >= 5:
            target_pair = (0, len(s) - 1) if len(s) == 5 else (1, len(s) - 2)
            # If 1 Cys already exists, keep it and place the 2nd Cys at the opposite end
            existing_c = [i for i, ch in enumerate(s) if ch == "C"]
            if len(existing_c) == 1:
                c0 = existing_c[0]
                c1 = (len(s) - 1) if c0 < len(s) // 2 else 0
                targets = [c1]
            else:
                targets = list(target_pair)
            for idx in targets:
                if s[idx] != "C":
                    prev = s[idx]
                    s[idx] = "C"
                    new_pos.append(idx + 1)
                    mut_log.append({
                        "pos": idx + 1, "from": prev, "to": "C",
                        "circuit": "2-Cys Disulfide Loop ON (L27 #588 / L30H4)",
                        "reason": "Installs paired Cysteine for covalent S-S mini-loop",
                    })
        step_history.append({
            "row_label": "+ 2-Cys Disulfide Loop",
            "circuit_desc": "Install 2-Cys Disulfide Loop (L27 #588 / L30H4)",
            "seq": "".join(s[:30]),
            "new_pos": set(new_pos),
            "bg": "#D1FAE5", "fg": "#065F46", "tag": "C2",
        })

    if boost_rw:
        new_pos = []
        if len(s) >= 5:
            if "W" not in s:
                prev = s[0]
                s[0] = "W"
                new_pos.append(1)
                mut_log.append({
                    "pos": 1, "from": prev, "to": "W",
                    "circuit": "Arg/Trp Anchor ON (L29 #3346)",
                    "reason": "Adds interfacial Tryptophan indole membrane anchor",
                })
            if s.count("R") < 3:
                mid = len(s) // 2
                if s[mid] != "R":
                    prev = s[mid]
                    s[mid] = "R"
                    new_pos.append(mid + 1)
                    mut_log.append({
                        "pos": mid + 1, "from": prev, "to": "R",
                        "circuit": "Arg/Trp Anchor ON (L29 #3346)",
                        "reason": "Adds bidentate Arginine guanidinium H-bond donor",
                    })
        step_history.append({
            "row_label": "+ Arg/Trp Anchor",
            "circuit_desc": "Boost Arg/Trp Anchor (L29 #3346)",
            "seq": "".join(s[:30]),
            "new_pos": set(new_pos),
            "bg": "#FEF3C7", "fg": "#92400E", "tag": "RW",
        })

    if cap_lytic:
        new_pos = []
        max_pos = max(1, int(math.floor(len(s) * 0.42)))
        cat_indices = [i for i, ch in enumerate(s) if ch in ("R", "K")]
        while len(cat_indices) > max_pos:
            idx = cat_indices.pop()
            prev = s[idx]
            s[idx] = "T"
            new_pos.append(idx + 1)
            mut_log.append({
                "pos": idx + 1, "from": prev, "to": "T",
                "circuit": "Soft-APD3 Non-Lytic Charge Cap",
                "reason": "Curbs cationic charge density <= 0.42 to reduce membrane lysis / hemolysis",
            })
        step_history.append({
            "row_label": "+ Non-Lytic Charge Cap",
            "circuit_desc": "Soft-APD3 Non-Lytic Charge Cap (Q/L <= 0.42)",
            "seq": "".join(s[:30]),
            "new_pos": set(new_pos),
            "bg": "#DBEAFE", "fg": "#1E3A8A", "tag": "NL",
        })

    if spps_clean:
        new_pos = []
        for i, ch in enumerate(s):
            if ch == "M":
                s[i] = "L"
                new_pos.append(i + 1)
                mut_log.append({
                    "pos": i + 1, "from": "M", "to": "L",
                    "circuit": "SPPS Developability Polish",
                    "reason": "Replaces oxidizable Methionine with isosteric Leucine",
                })
        if s and s[0] in ("Q", "N"):
            prev = s[0]
            s[0] = "G"
            new_pos.append(1)
            mut_log.append({
                "pos": 1, "from": prev, "to": "G",
                "circuit": "SPPS Developability Polish",
                "reason": "Eliminates N-terminal pyroglutamate / deamidation risk",
            })
        step_history.append({
            "row_label": "+ SPPS Clean Polish",
            "circuit_desc": "SPPS Developability Polish (Remove M / N-term Q,N)",
            "seq": "".join(s[:30]),
            "new_pos": set(new_pos),
            "bg": "#EDE9FE", "fg": "#5B21B6", "tag": "SP",
        })

    return "".join(s[:30]), mut_log, step_history


def score_peptide(bundle: dict, seq: str):
    vec, summ = featurize_peptide_biochem62(seq)
    x_s = bundle["scaler"].transform(vec.reshape(1, -1))[0]
    clf = bundle["clf"]
    prob = float(clf.predict_proba(x_s.reshape(1, -1))[0, 1])
    contribs = clf.coef_[0] * x_s
    inc_0 = prob <= bundle["q90_m0"]
    inc_1 = (1.0 - prob) <= bundle["q90_m1"]
    if inc_1 and not inc_0:
        cset, cset_accent = "{BBB+}", "teal"
    elif inc_0 and not inc_1:
        cset, cset_accent = "{BBB-}", "crimson"
    elif inc_0 and inc_1:
        cset, cset_accent = "{Uncertain: 0,1}", "amber"
    else:
        cset, cset_accent = "{Empty}", "amber"

    if prob >= bundle["prec90_thresh"]:
        gate, gate_accent = "PASS (Prec90)", "teal"
    elif prob >= bundle["prec85_thresh"]:
        gate, gate_accent = "BORDERLINE (Prec85)", "amber"
    else:
        gate, gate_accent = "REJECT (<Prec85)", "crimson"

    return prob, contribs, summ, cset, cset_accent, gate, gate_accent


# =============================================================================
# 3. LIVE DE NOVO MASKED PEPTIDE SYNTHESIS + 3D PDB GENERATOR (ESMFold + Fallback)
# =============================================================================
def synthesize_de_novo_masked(
    bundle: dict,
    masked_template: str,
    n_rounds: int = 8,
    clamp_de_off: bool = True,
    dial_cys_loop: bool = True,
    dial_arg_trp: bool = True,
    spps_clean: bool = True,
    seed: int = 42,
) -> tuple[str, list[dict]]:
    """
    Iterative masked circuit-steered evolution on CPU:
    - Keeps unmasked residues fixed; iteratively unmasks/mutates '*' positions
      (or 1-2 positions per round if no '*' masks are provided) under active
      white-box circuit constraints (L28 #3152 OFF, L27 #588 2-Cys, L29 #3346 Arg/Trp).
    """
    rng = np.random.default_rng(seed)
    raw = "".join(ch for ch in masked_template.upper().strip() if ch in AA_LIST or ch == "*")
    if len(raw) < 5:
        raw = "WL*C**TR*TRCA"
    raw = raw[:30]

    allowed = list(AA_LIST)
    if clamp_de_off:
        allowed = [a for a in allowed if a not in ("D", "E")]
    if spps_clean:
        allowed = [a for a in allowed if a != "M"]

    # Weighted proposal pool biased toward positive circuit motifs when dialed ON
    weights = np.ones(len(allowed), dtype=np.float64)
    for idx, aa in enumerate(allowed):
        if dial_arg_trp and aa in ("R", "W"):
            weights[idx] = 3.8 if aa == "R" else 2.6
        elif dial_arg_trp and aa in ("K", "Y", "F", "P", "L", "T"):
            weights[idx] = 1.4
        elif aa == "C":
            weights[idx] = 0.25  # controlled explicitly by 2-Cys loop circuit
    weights /= weights.sum()

    mask_positions = [i for i, ch in enumerate(raw) if ch == "*"]
    curr = list(raw)
    # Initial fill of masked positions
    for i in mask_positions:
        curr[i] = str(rng.choice(allowed, p=weights))

    # Enforce 2-Cys loop if requested and <2 Cys present
    if dial_cys_loop and curr.count("C") < 2 and len(curr) >= 7:
        cand_pos = mask_positions if len(mask_positions) >= 2 else list(range(1, len(curr) - 1))
        if len(cand_pos) >= 2:
            p1, p2 = cand_pos[0], cand_pos[-1]
            if abs(p2 - p1) < 4 and len(curr) >= 8:
                p1, p2 = 2, min(len(curr) - 2, 10)
            curr[p1] = "C"
            curr[p2] = "C"

    if clamp_de_off:
        for i in range(len(curr)):
            if curr[i] in ("D", "E"):
                curr[i] = "R" if dial_arg_trp else "A"

    best_seq = "".join(curr)
    best_p, _, best_summ, _, _, _, _ = score_peptide(bundle, best_seq)
    trajectory = [{"round": 0, "seq": best_seq, "prob": best_p, "spps": best_summ["spps_status"], "cys": best_summ["cys_count"], "de": best_summ["acidic_count"]}]

    mutable_pool = mask_positions if mask_positions else list(range(len(curr)))
    for r in range(1, n_rounds + 1):
        # Propose 18 candidate masked 1-to-2 residue rewrites per round, keep best circuit-compliant
        round_best_seq, round_best_score, round_best_p = best_seq, -1e9, best_p
        for _ in range(18):
            cand = list(best_seq)
            k_mut = min(len(mutable_pool), int(rng.choice([1, 2])))
            sites = rng.choice(mutable_pool, size=k_mut, replace=False)
            for pos in sites:
                # Preserve paired Cys if 2-Cys loop is dialed ON
                if dial_cys_loop and cand[pos] == "C" and cand.count("C") == 2:
                    continue
                cand[pos] = str(rng.choice(allowed, p=weights))
            if spps_clean and cand[0] in ("Q", "N"):
                cand[0] = "W" if dial_arg_trp else "G"
            cseq = "".join(cand)
            cp, _, csumm, _, _, _, _ = score_peptide(bundle, cseq)
            # Composite circuit-steered score (BBB prob + non-lytic charge ceiling + SPPS clean bonus)
            bonus = 0.0
            if dial_cys_loop and csumm["cys_count"] == 2:
                bonus += 0.06
            if spps_clean and csumm["spps_status"] == "CLEAN":
                bonus += 0.05
            if csumm["charge_density"] > 0.45:
                bonus -= 0.15  # Soft-APD3 anti-lytic charge density cap
            if cp + bonus > round_best_score:
                round_best_score = cp + bonus
                round_best_seq = cseq
                round_best_p = cp
        best_seq = round_best_seq
        best_p = round_best_p
        _, _, bsumm, _, _, _, _ = score_peptide(bundle, best_seq)
        trajectory.append({"round": r, "seq": best_seq, "prob": best_p, "spps": bsumm["spps_status"], "cys": bsumm["cys_count"], "de": bsumm["acidic_count"]})

    return best_seq, trajectory


def build_local_3d_pdb(seq: str) -> str:
    """
    Generate a clean physics-inspired 3D backbone + CB/SG PDB structure for any
    5-30 AA peptide (cyclized loop geometry when 2 Cys are present, alpha-helical
    amphipathic geometry otherwise) so 3Dmol.js always renders cleanly offline.
    """
    s = clean_sequence(seq)
    n = len(s)
    cys_idx = [i for i, a in enumerate(s) if a == "C"]
    has_loop = len(cys_idx) >= 2

    lines = [f"HEADER    DE NOVO BRAINSHUTTLE PEPTIDE ({s})"]
    atom_id = 1
    sg_atoms = []

    for i, aa in enumerate(s):
        res3 = AA1_TO_AA3.get(aa, "ALA")
        if has_loop:
            # Smooth cyclic/beta-hairpin arch bringing Cys pair within ~2.1 A S-S distance
            theta = (i / max(n - 1, 1)) * 1.85 * math.pi
            radius = max(3.6, n * 0.42)
            ca_x = radius * math.cos(theta)
            ca_y = radius * math.sin(theta)
            ca_z = 1.6 * math.sin(theta * 2.0)
        else:
            # Ideal alpha-helix (100 deg/res, 1.5 A rise/res, 2.3 A radius)
            theta = math.radians(i * 100.0)
            ca_x = 2.3 * math.cos(theta)
            ca_y = 2.3 * math.sin(theta)
            ca_z = i * 1.5

        # Backbone N, CA, C, O
        nx, ny, nz = ca_x - 0.9 * math.sin(theta), ca_y + 0.9 * math.cos(theta), ca_z - 0.5
        cx, cy, cz = ca_x + 0.9 * math.sin(theta), ca_y - 0.9 * math.cos(theta), ca_z + 0.5
        ox, oy, oz = cx + 0.7 * math.cos(theta), cy + 0.7 * math.sin(theta), cz + 0.8

        for aname, (x, y, z), elem in [
            ("N", (nx, ny, nz), "N"),
            ("CA", (ca_x, ca_y, ca_z), "C"),
            ("C", (cx, cy, cz), "C"),
            ("O", (ox, oy, oz), "O"),
        ]:
            lines.append(f"ATOM  {atom_id:5d}  {aname:<3s} {res3} A{i+1:4d}    {x:8.3f}{y:8.3f}{z:8.3f}  1.00 85.00           {elem}")
            atom_id += 1

        if aa != "G":
            cb_x = ca_x + 1.5 * math.cos(theta)
            cb_y = ca_y + 1.5 * math.sin(theta)
            cb_z = ca_z + 0.2
            lines.append(f"ATOM  {atom_id:5d}  CB  {res3} A{i+1:4d}    {cb_x:8.3f}{cb_y:8.3f}{cb_z:8.3f}  1.00 85.00           C")
            atom_id += 1
            if aa == "C":
                sg_x = ca_x + 0.4 * math.cos(theta)
                sg_y = ca_y + 0.4 * math.sin(theta)
                sg_z = ca_z
                lines.append(f"ATOM  {atom_id:5d}  SG  CYS A{i+1:4d}    {sg_x:8.3f}{sg_y:8.3f}{sg_z:8.3f}  1.00 90.00           S")
                sg_atoms.append(atom_id)
                atom_id += 1

    if len(sg_atoms) >= 2:
        lines.append(f"CONECT{sg_atoms[0]:5d}{sg_atoms[1]:5d}")
    lines.append("END")
    return "\n".join(lines)


def _fold_rdkit_inprocess(seq: str, close_disulfide: bool = True) -> str:
    """Real all-atom 3D conformer folding via RDKit ETKDGv3 + MMFF94 force field."""
    from rdkit import Chem
    from rdkit.Chem import AllChem

    mol = Chem.MolFromSequence(seq)
    if mol is None:
        raise ValueError(f"RDKit could not parse sequence: {seq}")
    if close_disulfide:
        sg_idxs = [
            a.GetIdx()
            for a in mol.GetAtoms()
            if a.GetSymbol() == "S"
            and a.GetPDBResidueInfo() is not None
            and a.GetPDBResidueInfo().GetResidueName().strip() == "CYS"
        ]
        if len(sg_idxs) >= 2:
            rw = Chem.RWMol(mol)
            rw.AddBond(sg_idxs[0], sg_idxs[1], Chem.BondType.SINGLE)
            mol = rw.GetMol()
            Chem.SanitizeMol(mol)
    mol = Chem.AddHs(mol)
    params = AllChem.ETKDGv3()
    params.randomSeed = 42
    params.useRandomCoords = True
    status = AllChem.EmbedMolecule(mol, params)
    if status != 0:
        AllChem.EmbedMolecule(mol, useRandomCoords=True, randomSeed=42)
    try:
        AllChem.MMFFOptimizeMolecule(mol, maxIters=60)
    except Exception:
        AllChem.UFFOptimizeMolecule(mol, maxIters=60)
    return Chem.MolToPDBBlock(Chem.RemoveHs(mol))


@st.cache_data(show_spinner="Folding real all-atom 3D structure (RDKit ETKDGv3 + MMFF94)...")
def fetch_3d_pdb(seq: str, close_disulfide: bool = True) -> tuple[str, str]:
    """
    Generate a real all-atom 3D peptide structure via RDKit ETKDGv3 + MMFF94
    (closing covalent S-S disulfide bonds when 2+ Cys are present).
    Tries in-process RDKit first (Cloud Run / venv), then local brainshuttle_cuda venv.
    """
    s = clean_sequence(seq)
    # 1. Try in-process RDKit
    try:
        pdb_txt = _fold_rdkit_inprocess(s, close_disulfide=close_disulfide)
        if "ATOM" in pdb_txt:
            ss_note = " with covalent S-S disulfide bridge" if (close_disulfide and s.count("C") >= 2) else ""
            return pdb_txt, f"Real All-Atom 3D Conformer (RDKit ETKDGv3 + MMFF94{ss_note})"
    except Exception:
        pass

    # 2. Try local brainshuttle_cuda Python venv (has RDKit on Windows host)
    cuda_py = Path(r"C:\Users\Bharat\.venvs\brainshuttle_cuda\Scripts\python.exe")
    if cuda_py.exists():
        helper = (
            "import sys; from rdkit import Chem; from rdkit.Chem import AllChem; "
            "s = sys.argv[1]; close_ss = sys.argv[2] == '1'; "
            "m = Chem.MolFromSequence(s); "
            "sg = [a.GetIdx() for a in m.GetAtoms() if a.GetSymbol()=='S' and a.GetPDBResidueInfo() and a.GetPDBResidueInfo().GetResidueName().strip()=='CYS']; "
            "rw = Chem.RWMol(m); "
            "(_ := (rw.AddBond(sg[0], sg[1], Chem.BondType.SINGLE), Chem.SanitizeMol(rw)) if (close_ss and len(sg)>=2) else None); "
            "m = Chem.AddHs(rw.GetMol()); "
            "p = AllChem.ETKDGv3(); p.randomSeed = 42; p.useRandomCoords = True; "
            "AllChem.EmbedMolecule(m, p); AllChem.MMFFOptimizeMolecule(m, maxIters=60); "
            "print(Chem.MolToPDBBlock(Chem.RemoveHs(m)))"
        )
        try:
            res = subprocess.run(
                [str(cuda_py), "-c", helper, s, "1" if close_disulfide else "0"],
                capture_output=True, text=True, timeout=25, check=True,
            )
            if "ATOM" in res.stdout:
                ss_note = " with covalent S-S disulfide bridge" if (close_disulfide and s.count("C") >= 2) else ""
                return res.stdout, f"Real All-Atom 3D Conformer (RDKit ETKDGv3 + MMFF94{ss_note})"
        except Exception:
            pass

    return build_local_3d_pdb(s), "Approximate Local Backbone Trace (RDKit unavailable in this environment)"


def render_3dmol_viewer(
    pdb_text: str,
    seq: str = "",
    height: int = 460,
    masked_indices: list[int] | None = None,
    overlays: dict | None = None,
    viewer_id: str = "bs3d_main",
):
    """
    Render an interactive PyMOL-style WebGL 3D structure viewer via 3Dmol.js
    with toggleable BBB biophysical feature overlays, 3D residue labels,
    ResizeObserver support for Streamlit tabs, and a dynamic in-canvas legend.
    """
    if overlays is None:
        overlays = {
            "cys": True, "cationic": True, "aromatic": True,
            "acidic": True, "hydrophobic": False, "labels": True, "surface": True,
        }
    s = clean_sequence(seq)
    pdb_js = pdb_text.replace("\\", "\\\\").replace("`", "\\`").replace("$", "\\$")

    style_cmds = [
        'viewer.setStyle({}, {cartoon: {color: "#94A3B8", thickness: 0.42}, stick: {radius: 0.16, colorscheme: "Jmol"}});'
    ]
    legend_items = []

    cys_pos = [f"{a}{i+1}" for i, a in enumerate(s) if a == "C"]
    cat_pos = [f"{a}{i+1}" for i, a in enumerate(s) if a in ("R", "K")]
    aro_pos = [f"{a}{i+1}" for i, a in enumerate(s) if a in ("W", "F", "Y")]
    acd_pos = [f"{a}{i+1}" for i, a in enumerate(s) if a in ("D", "E")]
    hyd_pos = [f"{a}{i+1}" for i, a in enumerate(s) if a in ("L", "I", "V", "A", "P")]

    if overlays.get("hydrophobic", False) and hyd_pos:
        style_cmds.append(
            'viewer.addStyle({resn: ["LEU","ILE","VAL","ALA","PRO"]}, '
            '{cartoon: {color: "#0F766E"}, stick: {color: "#0F766E", radius: 0.22}});'
        )
        legend_items.append(("#0F766E", f"Hydrophobic Core ({len(hyd_pos)}): {', '.join(hyd_pos[:6])}{'...' if len(hyd_pos)>6 else ''}"))

    if overlays.get("cationic", True) and cat_pos:
        style_cmds.append(
            'viewer.addStyle({resn: ["ARG","LYS"]}, '
            '{cartoon: {color: "#0072B2"}, stick: {color: "#0072B2", radius: 0.26}});'
        )
        if overlays.get("surface", True):
            style_cmds.append(
                'try { viewer.addSurface($3Dmol.SurfaceType.VDW, {opacity: 0.24, color: "#0072B2"}, {resn: ["ARG","LYS"]}); } catch(e) {}'
            )
        legend_items.append(("#0072B2", f"Cationic Arg/Lys ({len(cat_pos)}): {', '.join(cat_pos[:6])}{'...' if len(cat_pos)>6 else ''}"))

    if overlays.get("aromatic", True) and aro_pos:
        style_cmds.append(
            'viewer.addStyle({resn: ["TRP","PHE","TYR"]}, '
            '{cartoon: {color: "#E69F00"}, stick: {color: "#E69F00", radius: 0.26}});'
        )
        if overlays.get("surface", True):
            style_cmds.append(
                'try { viewer.addSurface($3Dmol.SurfaceType.VDW, {opacity: 0.26, color: "#E69F00"}, {resn: ["TRP","PHE","TYR"]}); } catch(e) {}'
            )
        legend_items.append(("#E69F00", f"Arg/Trp Aromatic Anchor L29 #3346 ({len(aro_pos)}): {', '.join(aro_pos[:6])}"))

    if overlays.get("cys", True) and cys_pos:
        style_cmds.append(
            'viewer.addStyle({resn: ["CYS"]}, '
            '{cartoon: {color: "#009E73"}, stick: {color: "#009E73", radius: 0.30}, '
            'sphere: {atom: "SG", radius: 0.65, color: "#009E73"}});'
        )
        if overlays.get("surface", True):
            style_cmds.append(
                'try { viewer.addSurface($3Dmol.SurfaceType.VDW, {opacity: 0.28, color: "#009E73"}, {resn: ["CYS"]}); } catch(e) {}'
            )
        # Parse exact SG sulfur coordinates from PDB and draw explicit green S-S bridge cylinder + distance label
        sg_coords = []
        for line in pdb_text.splitlines():
            if line.startswith(("ATOM", "HETATM")) and line[12:16].strip() == "SG":
                try:
                    x, y, z = float(line[30:38]), float(line[38:46]), float(line[46:54])
                    sg_coords.append((x, y, z))
                except ValueError:
                    pass
        ss_dist_txt = ""
        if len(sg_coords) >= 2:
            (x1, y1, z1), (x2, y2, z2) = sg_coords[0], sg_coords[1]
            ss_dist = math.sqrt((x2 - x1) ** 2 + (y2 - y1) ** 2 + (z2 - z1) ** 2)
            mx, my, mz = (x1 + x2) / 2.0, (y1 + y2) / 2.0, (z1 + z2) / 2.0
            style_cmds.append(
                f'viewer.addCylinder({{start: {{x:{x1:.3f}, y:{y1:.3f}, z:{z1:.3f}}}, '
                f'end: {{x:{x2:.3f}, y:{y2:.3f}, z:{z2:.3f}}}, '
                'radius: 0.28, color: "#009E73", fromCap: 1, toCap: 1});'
            )
            style_cmds.append(
                f'viewer.addLabel("S-S: {ss_dist:.2f} A", {{position: {{x:{mx:.3f}, y:{my:.3f}, z:{mz:.3f}}}, '
                'fontSize: 11, fontColor: "#000000", backgroundColor: "#D1FAE5", '
                'borderColor: "#009E73", borderThickness: 1.5, inFront: true});'
            )
            ss_dist_txt = f" (S-S = {ss_dist:.2f} A)"
        loop_tag = "2-Cys Disulfide Loop (L27 #588 / L30H4)" if len(cys_pos) >= 2 else "Unpaired Cys Thiol"
        legend_items.append(("#009E73", f"{loop_tag}: {', '.join(cys_pos)}{ss_dist_txt}"))

    if overlays.get("acidic", True) and acd_pos:
        style_cmds.append(
            'viewer.addStyle({resn: ["ASP","GLU"]}, '
            '{cartoon: {color: "#C00000"}, stick: {color: "#C00000", radius: 0.26}});'
        )
        if overlays.get("surface", True):
            style_cmds.append(
                'try { viewer.addSurface($3Dmol.SurfaceType.VDW, {opacity: 0.28, color: "#C00000"}, {resn: ["ASP","GLU"]}); } catch(e) {}'
            )
        legend_items.append(("#C00000", f"Acidic D/E Brake L28 #3152 ({len(acd_pos)}): {', '.join(acd_pos[:6])}"))
    elif overlays.get("acidic", True) and not acd_pos and s:
        legend_items.append(("OFF_RED", "Acidic D/E Brake L28 #3152: 0 residues (OFF - Clean!)"))

    if masked_indices:
        resi_list = ",".join(str(i + 1) for i in masked_indices)
        style_cmds.append(
            f'viewer.addStyle({{resi: [{resi_list}]}}, '
            '{cartoon: {color: "#A855F7", opacity: 0.50}, '
            'stick: {color: "#A855F7", radius: 0.24, opacity: 0.60}, '
            'sphere: {atom: "CA", radius: 0.72, color: "#A855F7", opacity: 0.55}});'
        )
        legend_items.append(("#A855F7", f"Masked [MASK] Sites ({len(masked_indices)}): {', '.join(str(i+1) for i in masked_indices)}"))

    if overlays.get("labels", True) and s:
        label_targets = []
        for i, a in enumerate(s):
            if (a == "C" and overlays.get("cys", True)) or \
               (a in ("R", "K") and overlays.get("cationic", True)) or \
               (a in ("W", "F", "Y") and overlays.get("aromatic", True)) or \
               (a in ("D", "E") and overlays.get("acidic", True)):
                label_targets.append((i + 1, f"{a}{i+1}"))
        for resi, lbl in label_targets:
            style_cmds.append(
                f'viewer.addLabel("{lbl}", {{fontSize: 11, fontColor: "#000000", '
                'backgroundColor: "rgba(255,255,255,0.88)", borderColor: "#0F172A", borderThickness: 1, '
                f'inFront: true}}, {{resi: {resi}, atom: "CA"}});'
            )

    def _swatch(col: str) -> str:
        if col == "OFF_RED":
            return (
                '<span style="display:inline-block;width:11px;height:11px;border-radius:3px;'
                'background:#FFFFFF;border:2px solid #C00000;box-sizing:border-box;"></span>'
            )
        return (
            f'<span style="display:inline-block;width:11px;height:11px;border-radius:3px;'
            f'background:{col};border:1px solid #000000;box-sizing:border-box;"></span>'
        )

    legend_html_rows = "".join(
        f'<div style="display:flex;align-items:center;gap:6px;margin:2px 0;">'
        f'{_swatch(col)}'
        f'<span style="font-size:11px;color:#000000;font-weight:700;">{html.escape(txt)}</span></div>'
        for col, txt in legend_items
    )
    legend_box = (
        f'<div style="position:absolute;top:10px;left:10px;z-index:10;background:rgba(255,255,255,0.95);'
        f'border:1.5px solid #000000;border-radius:8px;padding:8px 10px;max-width:330px;box-shadow:0 2px 6px rgba(0,0,0,0.12);">'
        f'<div style="font-size:11.5px;font-weight:900;color:#000000;margin-bottom:4px;border-bottom:1.5px solid #000000;padding-bottom:2px;">'
        f'Active BBB Structural Features</div>{legend_html_rows}</div>'
        if legend_items else ""
    )

    js_block = "\n          ".join(style_cmds)
    viewer_html = f"""
    <div style="position:relative; width:100%; height:{height}px; border:1px solid #CBD5E1; border-radius:10px; overflow:hidden; background:#FFFFFF;">
      {legend_box}
      <div id="{viewer_id}" style="width:100%; height:{height}px; position:relative;"></div>
    </div>
    <script src="https://cdnjs.cloudflare.com/ajax/libs/3Dmol/2.1.0/3Dmol-min.js"></script>
    <script>
      function initBS3D() {{
        let el = document.getElementById("{viewer_id}");
        if (!el || typeof $3Dmol === "undefined") {{
          setTimeout(initBS3D, 150);
          return;
        }}
        let viewer = $3Dmol.createViewer(el, {{backgroundColor: "white"}});
        viewer.addModel(`{pdb_js}`, "pdb");
        {js_block}
        viewer.zoomTo();
        viewer.render();
        if (typeof ResizeObserver !== "undefined") {{
          new ResizeObserver(function() {{
            if (el.clientWidth > 0 && el.clientHeight > 0) {{
              viewer.resize();
              viewer.zoomTo();
              viewer.render();
            }}
          }}).observe(el);
        }}
      }}
      if (document.readyState === "complete") {{ initBS3D(); }}
      else {{ window.addEventListener("load", initBS3D); }}
    </script>
    """
    components.html(viewer_html, height=height + 14)


def main():
    inject_css()
    bundle = load_bundle()

    st.markdown(
        """
        <div class="bs-hero">
            <div style="color:#FFFFFF !important;font-size:1.75rem;font-weight:700;margin:0 0 6px 0;line-height:1.25;">🧠 BrainShuttle-Explorer</div>
            <div style="color:#FFFFFF !important;font-size:0.95rem;font-weight:400;margin:0;line-height:1.4;">Zero-Leakage Blood-Brain Barrier Peptide Triage, Distance-Weighted Conformal Calibration, 33-Layer Causal Circuits &amp; Live De Novo Masked 3D Peptide Synthesis</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    corpus_df = bundle.get("corpus_df", pd.DataFrame())
    selected_corpus_row = None

    with st.sidebar:
        st.header("Peptide Input & Live Edits")
        input_mode = st.radio(
            "Selection Mode",
            ["Browse All 744 Dataset Peptides", "Curated Presets", "Custom Sequence"],
            index=0,
        )
        if input_mode == "Browse All 744 Dataset Peptides" and not corpus_df.empty:
            sp_filter = st.selectbox("Filter by Split", ["All (744)", "test_holdout (130)", "val_cal (57)", "train_cv (557)"], index=1)
            lbl_filter = st.selectbox("Filter by Ground-Truth Label", ["All Labels", "BBB+ Only (Crosses)", "BBB- Only (Non-Crosser)"], index=0)
            sub_df = corpus_df.copy()
            if sp_filter != "All (744)":
                sp_key = sp_filter.split(" ")[0]
                sub_df = sub_df[sub_df["split"] == sp_key]
            if lbl_filter.startswith("BBB+"):
                sub_df = sub_df[sub_df["label"] == 1]
            elif lbl_filter.startswith("BBB-"):
                sub_df = sub_df[sub_df["label"] == 0]
            sub_df = sub_df.reset_index(drop=True)
            options = [
                f"{r['canonical_seq']} | {'BBB+' if r['label']==1 else 'BBB-'} | {r['split']} | M11={r['m11_prob']:.2f}"
                for _, r in sub_df.iterrows()
            ]
            chosen_idx = st.selectbox(f"Search / Pick Peptide ({len(options)} shown)", range(len(options)), format_func=lambda i: options[i])
            selected_corpus_row = sub_df.iloc[chosen_idx]
            raw_seq = str(selected_corpus_row["canonical_seq"])
        elif input_mode == "Curated Presets":
            preset = st.selectbox("Curated Reference Presets", list(PRESET_PEPTIDES.keys()), index=0)
            raw_seq = st.text_input("Sequence (5-30 Canonical AAs)", value=PRESET_PEPTIDES[preset]).upper().strip()
        else:
            raw_seq = st.text_input("Custom Sequence (5-30 Canonical AAs)", value="WLPCRRTRRTRCA").upper().strip()

        st.markdown("---")
        st.subheader("White-Box Circuit Counterfactuals")
        strip_de = st.checkbox("1. Clamp Acidic Brake OFF (L28 #3152: D/E -> R)", value=False, help=TOOLTIPS["Acidic Brake (L28 #3152)"])
        add_cys = st.checkbox("2. Install 2-Cys Disulfide Loop (L27 #588 / L30H4)", value=False, help=TOOLTIPS["2-Cys Loop (L27 #588 / L30H4)"])
        boost_rw = st.checkbox("3. Boost Arg/Trp Anchor (L29 #3346)", value=False, help=TOOLTIPS["Arg/Trp Anchor (L29 #3346)"])
        cap_lytic = st.checkbox("4. Soft-APD3 Non-Lytic Charge Cap (Q/L <= 0.42)", value=False, help="Curbs excess cationic charge density to prevent hemolytic/lytic membrane disruption.")
        spps_polish = st.checkbox("5. SPPS Developability Polish (Remove M / N-term Q,N)", value=False, help=TOOLTIPS["SPPS Status"])
        st.markdown("---")
        st.caption("Frozen Train_CV: n=557 | Val_Cal: n=57 | Locked Test: n=130 (<50% global ID, 0 shared 5-mers)")
        st.markdown(
            """
            <div class="bs-sidebar-authors">
              <strong>Authors</strong>
              Bharath Kumar Bolla<br/>
              Raghavender Surya Upadhyayula<br/>
              Pratiti Bhadra (Corresponding)
              <div style="margin-top:10px;padding:8px 10px;border:1.5px solid #0F2B5B;border-radius:8px;background:#F4F8FD;">
                <strong style="color:#0F2B5B;">GPU Compute Credits</strong><br/>
                Generously supported by <a href="https://jarvislabs.ai/products/vm" target="_blank" style="color:#0F2B5B;font-weight:700;text-decoration:underline;">Jarvis Labs AI</a>
              </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    seq_clean = clean_sequence(raw_seq)
    if len(seq_clean) < 5 or len(seq_clean) > 30:
        st.warning("Please enter between 5 and 30 canonical amino acids (ACDEFGHIKLMNPQRSTVWY).")
        st.stop()

    edited_seq, mut_log, step_history = apply_peptide_edits(seq_clean, strip_de, add_cys, boost_rw, cap_lytic=cap_lytic, spps_clean=spps_polish)
    prob, contribs, summ, cset, cset_accent, gate, gate_accent = score_peptide(bundle, edited_seq)
    max_id, nn_seq, nn_lbl = nearest_train_match(edited_seq, tuple(bundle["train_seqs"]), tuple(bundle["train_labels"]))

    tab1, tab2, tab3, tab4, tab5, tab6, tab7, tab8 = st.tabs([
        "1. Live Triage",
        "2. 33-Layer Circuits",
        "3. LDO & Conformal",
        "4. De Novo & 3D",
        "5. Top-24 Atlas",
        "6. Benchmarks",
        "7. Model Card",
        "8. Acknowledgments",
    ])

    # =========================================================================
    # TAB 1: LIVE TRIAGE & MUTATION LAB
    # =========================================================================
    with tab1:
        if selected_corpus_row is not None:
            gt_txt = "EXPERIMENTAL BBB+ (CROSSES BBB)" if int(selected_corpus_row["label"]) == 1 else "CLEAVED SWISS-PROT BBB- (NON-CROSSER)"
            banner_fn = st.success if int(selected_corpus_row["label"]) == 1 else st.error
            banner_fn(
                f"**Dataset Ground Truth ({selected_corpus_row['split']}):** `{seq_clean}` — **{gt_txt}** | "
                f"Frozen **Grand Multimodal Stack (`M11`) = {selected_corpus_row['m11_prob']:.3f}** | "
                f"Frozen **Tri-PLM Consensus (`B4`) = {selected_corpus_row['b4_prob']:.3f}** | "
                f"Source: `{selected_corpus_row['source_dbs']}`"
            )

        c1, c2, c3, c4, c5 = st.columns(5)
        with c1:
            render_kpi("BBB Probability", f"{prob:.3f}", f"Length: {summ['length']} AA | Net Q: {summ['net_charge']:+.1f}", "teal" if prob >= 0.68 else "crimson", "BBB Probability")
        with c2:
            render_kpi("Wet-Lab Triage", gate, "Precision-first SPPS synthesis gate", gate_accent, "Wet-Lab Triage")
        with c3:
            render_kpi("90% Conformal Set", cset, "Mondrian calibrated (Val_Cal n=57)", cset_accent, "90% Conformal Set")
        with c4:
            ood_lbl = "Low-Homology OOD" if max_id < 0.40 else "In-Family (<50%)"
            render_kpi("Nearest Train ID", f"{max_id*100:.1f}%", f"{ood_lbl} | NN: {nn_seq[:12]} ({'BBB+' if nn_lbl else 'BBB-'})", "amber" if max_id < 0.40 else "blue", "Nearest Train Identity")
        with c5:
            render_kpi("SPPS Status", summ["spps_status"], f"MW {summ['mw']:.0f} Da | TPSA {summ['tpsa']:.0f} A^2", "teal" if summ["spps_status"] == "CLEAN" else "amber", "SPPS Status")

        st.markdown("### Exact 62-Descriptor Log-Odds Attribution (Bio44 + RDKit Chem18)")
        col_l, col_r = st.columns([1.45, 1.0])
        with col_l:
            idx_top = np.argsort(np.abs(contribs))[::-1][:14][::-1]
            names_top = [BIOCHEM_FEATURE_NAMES[i] for i in idx_top]
            vals_top = [float(contribs[i]) for i in idx_top]
            colors_top = [PALETTE["teal"] if v >= 0 else PALETTE["crimson"] for v in vals_top]
            fig = go.Figure(
                go.Bar(
                    x=vals_top, y=names_top, orientation="h",
                    marker=dict(color=colors_top, line=dict(color="#000000", width=1.0)),
                    text=[f"{v:+.3f}" for v in vals_top],
                    textposition="outside",
                    textfont=dict(color="#000000", size=11),
                    cliponaxis=False,
                )
            )
            max_abs = max(max(abs(v) for v in vals_top), 0.1) * 1.28
            fig.update_layout(
                title=f"Top 14 Biophysical & RDKit Drivers for {edited_seq}",
                xaxis_title="Standardized Log-Odds Contribution (+ favors BBB+, - favors BBB-)",
                xaxis=dict(range=[-max_abs, max_abs]),
                height=460, margin=dict(l=185, r=60, t=50, b=55),
            )
            st.plotly_chart(style_pub_plotly(fig), use_container_width=True, theme=None)

        with col_r:
            st.markdown("#### Biophysical & Circuit Readiness Profile")
            prof_df = pd.DataFrame([
                ("Acidic D/E Residues (L28 #3152)", f"{summ['acidic_count']} ({summ['acidic_frac']*100:.1f}%)", "PASS (Brake OFF)" if summ["acidic_count"] == 0 else "PENALTY (Brake ON)"),
                ("Cysteine Count (L27 #588 / L30H4)", f"{summ['cys_count']}", "2-Cys Loop Ready" if summ["cys_count"] >= 2 and summ["cys_count"] % 2 == 0 else ("Unpaired Cys" if summ["cys_count"] % 2 == 1 else "Linear")),
                ("Arg / Trp Anchors (L29 #3346)", f"R={summ['arg_count']}, W={summ['trp_count']}", "Strong Anchor" if (summ["arg_count"] >= 2 and summ["trp_count"] >= 1) else "Moderate/Low"),
                ("Charge Density (Q / L)", f"{summ['charge_density']:+.3f}", "Balanced" if 0.10 <= summ["charge_density"] <= 0.45 else "Check Lytic/Repulsion"),
                ("Kyte-Doolittle GRAVY", f"{summ['gravy']:+.3f}", "Amphipathic" if -1.5 <= summ["gravy"] <= 0.8 else "Extreme"),
                ("Boman Protein-Binding Index", f"{summ['boman']:+.3f}", "Active" if summ["boman"] >= 1.0 else "Neutral"),
                ("Alpha Hydrophobic Moment", f"{summ['mu_alpha']:.3f}", "Helical Amphipathicity"),
            ], columns=["Property / Circuit", "Value", "Interpretation"])
            render_pub_table(prof_df)

            if summ["spps_flags"]:
                st.warning("SPPS Developability Flags:\n- " + "\n- ".join(summ["spps_flags"]))
            else:
                st.success("SPPS Developability: CLEAN (0 synthetic liability flags).")

        st.markdown("---")
        st.markdown("### Live Interactive 3D Conformer Viewer")
        st.caption("3D Visual Highlight Filters (Display Only — enabled exclusively for motifs physically present in the active peptide):")
        has_cys = edited_seq.count("C") >= 1
        has_cat = any(a in edited_seq for a in ("R", "K"))
        has_aro = any(a in edited_seq for a in ("W", "F", "Y"))
        has_acd = any(a in edited_seq for a in ("D", "E"))

        t1_ov1, t1_ov2, t1_ov3, t1_ov4, t1_ov5 = st.columns(5)
        with t1_ov1:
            t1_cys = st.checkbox("Highlight 2-Cys S-S Loop", value=has_cys, disabled=not has_cys, key=f"t1_cys_{has_cys}", help="Display-only highlight: shows Cys residues & green S-S bridge when present.")
        with t1_ov2:
            t1_cat = st.checkbox("Highlight Cationic Arg/Lys", value=has_cat, disabled=not has_cat, key=f"t1_cat_{has_cat}", help="Display-only highlight: shows blue Arg/Lys side chains when present.")
        with t1_ov3:
            t1_aro = st.checkbox("Highlight Trp/Aromatic", value=has_aro, disabled=not has_aro, key=f"t1_aro_{has_aro}", help="Display-only highlight: shows amber Trp/Phe/Tyr anchors when present.")
        with t1_ov4:
            t1_acd = st.checkbox("Highlight Acidic D/E", value=has_acd, disabled=not has_acd, key=f"t1_acd_{has_acd}", help="Display-only highlight: shows crimson Asp/Glu residues when present.")
        with t1_ov5:
            t1_lbl = st.checkbox("Show 3D Residue Labels", value=True, key="t1_lbl", help="Display-only toggle: shows residue position tags on highlighted motifs.")

        t1_overlays = {
            "cys": t1_cys and has_cys, "cationic": t1_cat and has_cat, "aromatic": t1_aro and has_aro,
            "acidic": t1_acd and has_acd, "hydrophobic": False, "labels": t1_lbl, "surface": True,
        }
        t1_pdb, t1_src = fetch_3d_pdb(edited_seq, close_disulfide=True)
        if edited_seq != seq_clean:
            p_orig_3d = score_peptide(bundle, seq_clean)[0]
            st.markdown(
                f"**Original Sequence:** `{seq_clean}` (P = {p_orig_3d:.3f}) &rarr; "
                f"**Currently Viewing Mutated Sequence:** `{edited_seq}` (P = {prob:.3f}, &Delta;P = {prob - p_orig_3d:+.3f}) | "
                f"**Engine:** {t1_src}"
            )
        else:
            st.markdown(f"**Currently Viewing Original Sequence:** `{seq_clean}` (P = {prob:.3f}) | **Engine:** {t1_src}")
        render_3dmol_viewer(t1_pdb, seq=edited_seq, height=430, overlays=t1_overlays, viewer_id="bs3d_tab1")
        st.download_button(
            f"Download {edited_seq}.pdb (Open in PyMOL)",
            data=t1_pdb.encode("utf-8"),
            file_name=f"BrainShuttle_Triage_{edited_seq}.pdb",
            mime="chemical/x-pdb",
        )

        if step_history:
            p_orig = score_peptide(bundle, seq_clean)[0]
            mut_positions_all = {m["pos"] for m in mut_log}
            n_muts = len(mut_positions_all)
            pct_mut = (n_muts / max(len(seq_clean), 1)) * 100.0

            pos_cells = "".join(
                f'<td style="text-align:center;font-size:10px;color:#000000;padding:2px 6px;">{i+1}</td>'
                for i in range(len(seq_clean))
            )
            orig_cells = "".join(
                f'<td style="text-align:center;font-family:monospace;font-size:14px;font-weight:600;color:#000000;padding:3px 6px;">{ch}</td>'
                for ch in seq_clean
            )

            table_rows = [
                f'<tr><td style="font-size:11px;font-weight:600;color:#000000;padding-right:10px;white-space:nowrap;">Pos</td>{pos_cells}<td style="font-size:11px;font-weight:600;color:#000000;padding-left:14px;">Circuit Stage &amp; BBB Probability</td></tr>',
                f'<tr><td style="font-size:12px;font-weight:600;color:#000000;padding-right:10px;white-space:nowrap;">Original</td>{orig_cells}<td style="font-size:12px;color:#000000;padding-left:14px;white-space:nowrap;">P = {p_orig:.3f} &nbsp;|&nbsp; Original Input Sequence</td></tr>',
            ]

            prev_p = p_orig
            cum_pos_style: dict[int, tuple[str, str]] = {}
            for s_idx, step in enumerate(step_history):
                step_seq = step["seq"]
                step_p = score_peptide(bundle, step_seq)[0]
                is_final = (s_idx == len(step_history) - 1)
                for p1 in step["new_pos"]:
                    cum_pos_style[p1] = (step["bg"], step["fg"])
                cells = []
                for i, ch in enumerate(step_seq):
                    p1 = i + 1
                    if p1 in cum_pos_style and ch != seq_clean[i]:
                        c_bg, c_fg = cum_pos_style[p1]
                        border_w = "2px" if p1 in step["new_pos"] else "1.5px"
                        cells.append(
                            f'<td style="text-align:center;font-family:monospace;font-size:14px;font-weight:700;'
                            f'background:{c_bg};color:{c_fg};border:{border_w} solid #000000;border-radius:4px;padding:3px 6px;">{ch}</td>'
                        )
                    else:
                        cells.append(
                            f'<td style="text-align:center;font-family:monospace;font-size:14px;font-weight:400;color:#000000;padding:3px 6px;">{ch}</td>'
                        )
                final_tag = " &nbsp;[Final Mutated]" if (is_final and len(step_history) > 1) else (" &nbsp;[Mutated]" if is_final else "")
                n_new = len(step["new_pos"])
                right_info = (
                    f'<td style="font-size:12px;color:#000000;padding-left:14px;white-space:nowrap;">'
                    f'P = {step_p:.3f} (&Delta;step {step_p - prev_p:+.3f}) &nbsp;|&nbsp; '
                    f'<b>{html.escape(step["circuit_desc"])}</b> ({n_new} edit{"s" if n_new != 1 else ""}){final_tag}</td>'
                )
                row_lbl = step["row_label"] + (" (Final)" if is_final and len(step_history) > 1 else "")
                table_rows.append(
                    f'<tr><td style="font-size:12px;font-weight:600;color:#000000;padding-right:10px;white-space:nowrap;">{html.escape(row_lbl)}</td>{"".join(cells)}{right_info}</tr>'
                )
                prev_p = step_p

            align_html = f"""
            <div style="background:#FFFFFF;border:1.5px solid #000000;border-left:6px solid #0072B2;border-radius:8px;padding:12px 16px;margin:12px 0;overflow-x:auto;">
              <div style="font-size:13px;font-weight:600;color:#000000;margin-bottom:8px;">
                Counterfactual Alignment &nbsp;|&nbsp;
                Original P = {p_orig:.3f} &rarr; Final P = {prob:.3f} (Total &Delta;P = {prob - p_orig:+.3f}) &nbsp;|&nbsp;
                {n_muts}/{len(seq_clean)} residues mutated ({pct_mut:.1f}%)
              </div>
              <table style="border-collapse:separate;border-spacing:2px 4px;">
                {''.join(table_rows)}
              </table>
            </div>
            """
            st.markdown(align_html, unsafe_allow_html=True)
            if mut_log:
                mut_rows = []
                for m in mut_log:
                    tmp = list(seq_clean)
                    if m["pos"] - 1 < len(tmp):
                        tmp[m["pos"] - 1] = m["to"]
                    p_single = score_peptide(bundle, "".join(tmp))[0]
                    mut_rows.append({
                        "Mutation": f"{m['from']}{m['pos']} -> {m['to']}{m['pos']}",
                        "Circuit Cause": m["circuit"],
                        "Solo ΔP(BBB+)": f"{p_single - p_orig:+.3f}",
                        "Mechanistic Effect": m["reason"],
                    })
                with st.expander(f"Inspect {len(mut_rows)} Point Mutation(s) & Circuit Attribution ({pct_mut:.1f}% sequence edited)", expanded=True):
                    render_pub_table(pd.DataFrame(mut_rows))

    # =========================================================================
    # TAB 2: 33-LAYER CAUSAL CIRCUIT & SAE CONSOLE
    # =========================================================================
    with tab2:
        st.subheader("White-Box 33-Layer ESM-2 Probing & Causal Switch Console")
        probing_df = bundle.get("probing_df", pd.DataFrame())
        if not probing_df.empty:
            num_cols = [c for c in probing_df.columns if c.lower() not in ("layer", "layer_idx", "depth")]
            layer_col = [c for c in probing_df.columns if "layer" in c.lower()][0]
            default_cols = [c for c in num_cols if any(k in c.lower() for k in ["acid", "cys", "arg", "charge", "gravy", "tpsa"])][:5]
            if not default_cols:
                default_cols = num_cols[:5]
            sel_props = st.multiselect("Select Biophysical / RDKit Properties to Trace Across All 33 Layers", num_cols, default=default_cols)
            if sel_props:
                fig_p = go.Figure()
                for prop in sel_props:
                    fig_p.add_trace(go.Scatter(x=probing_df[layer_col], y=probing_df[prop], mode="lines+markers", name=prop, line=dict(width=2.5)))
                fig_p.update_layout(
                    title="All-33-Layer ESM-2 650M Linear Probing R^2 Trajectory",
                    xaxis_title="ESM-2 Layer Depth (1 to 33)", yaxis_title="Out-of-Fold Probing R^2", height=420,
                )
                st.plotly_chart(style_pub_plotly(fig_p), use_container_width=True, theme=None)

        st.markdown("#### Discovered Causal Circuits & 47.2x Gram-Schmidt Orthogonalized Steering Knobs")
        c_df = pd.DataFrame([
            ("Acidic D/E Brake", "ESM-2 L28 #3152", "Negative (Repels anionic BBB glycocalyx)", "Clamp OFF (= 0.00)", "100% D/E elimination in steered designs"),
            ("2-Cys Disulfide Loop", "ESM-2 L27 #588 + Head L30H4", "Positive (3.71x Cys-to-Cys attention focus)", "Dial ON (+1.0)", "8/8 Family B oxidized S-S bridges (2.06 A)"),
            ("Arg/Trp Anchor Switch", "ESM-2 L29 #3346", "Positive (Bidentate guanidinium + indole)", "Dial ON (+1.0)", "44.4% blind ProtT5-XL Prec90 (vs 0.0% unsteered)"),
            ("Inert Length Thermometer", "ESM-2 L28 #696", "Negative Control (Purely passive readout)", "Steered Control", "0.0% blind ProtT5-XL Prec90 (proves non-causality)"),
        ], columns=["Causal Circuit", "Exact Location", "Biophysical Mechanism", "Steering Mode", "Verified Outcome"])
        render_pub_table(c_df)

    # =========================================================================
    # TAB 3: LEAVE-DATABASE-OUT OOD & DISTANCE-WEIGHTED CONFORMAL
    # =========================================================================
    with tab3:
        st.subheader("Cross-Source Leave-Database-Out (LDO) OOD & Distance-Weighted Conformal Calibration")
        ldo = bundle.get("ldo_results", {})
        conf = bundle.get("conformal_results", {})

        col_a, col_b = st.columns(2)
        with col_a:
            if ldo and "regimes" in ldo:
                regs = list(ldo["regimes"].keys())
                m_keys = ["Bio44_Chem18", "ESM2_MultiStation", "ProtT5_MultiStation", "ESMC_MultiStation", "TriPLM_Consensus", "Grand_Multimodal_Stack"]
                fig_ldo = go.Figure()
                for mk in m_keys:
                    vals = [ldo["regimes"][r]["models"][mk]["auroc"] for r in regs]
                    fig_ldo.add_trace(go.Bar(name=mk.replace("_", " "), x=[r.replace("_", " ") for r in regs], y=vals))
                fig_ldo.update_layout(
                    barmode="group", title="Zero-Cluster-Leakage Leave-Database-Out OOD AUROC",
                    yaxis=dict(range=[0.40, 0.88], title="Cross-Source OOD AUROC"), height=420,
                )
                st.plotly_chart(style_pub_plotly(fig_ldo), use_container_width=True, theme=None)
            else:
                st.info("Run scripts/run_leave_source_out_ood.py and rebuild bundle to populate LDO OOD charts.")

        with col_b:
            if conf and "alphas" in conf:
                t90 = conf["alphas"]["target_90"]
                meths = ["Standard_Split", "Mondrian_ClassCond", "DistanceWeighted_Shift", "Mondrian_DistanceWeighted"]
                fig_c = go.Figure()
                for mk in meths:
                    cov = t90["B4_TriPLM_Consensus"][mk]["low_homology_lt40"]["coverage"]
                    sing = t90["B4_TriPLM_Consensus"][mk]["low_homology_lt40"]["singleton_rate"]
                    fig_c.add_trace(go.Scatter(
                        x=[sing], y=[cov], mode="markers+text", name=mk.replace("_", " "),
                        text=[f"{mk.replace('_', ' ')} ({cov:.2f})"], textposition="top center",
                        marker=dict(size=16, line=dict(color="#000000", width=1.5)),
                    ))
                fig_c.add_hline(y=0.90, line_dash="dash", line_color="#000000", annotation_text="90% Target")
                fig_c.update_layout(
                    title="B4 Tri-PLM Low-Homology (<40% ID, n=89) Coverage vs. Singleton Pareto",
                    xaxis_title="Actionable Singleton Rate", yaxis_title="Empirical Coverage",
                    yaxis=dict(range=[0.78, 0.96]), height=420,
                )
                st.plotly_chart(style_pub_plotly(fig_c), use_container_width=True, theme=None)

    # =========================================================================
    # TAB 4: LIVE DE NOVO MASKED SYNTHESIS & INTERACTIVE 3D VIEWER
    # =========================================================================
    with tab4:
        st.subheader("Live De Novo Masked BBB Peptide Synthesis & Interactive 3D Viewer")
        st.markdown(
            "Enter a **seed or masked peptide sequence** (use `*` for masked positions to redesign, e.g. `WL*C**TR*TRCA`), "
            "configure the white-box causal circuit knobs, and synthesize a novel BBB shuttle peptide with live **ESMFold / 3Dmol.js PyMOL-style 3D rendering**."
        )

        # Compute live 3-step permeability progression KPIs right at the top of Tab 4
        if "denovo_template" not in st.session_state:
            st.session_state["denovo_template"] = "ADEEGDDEEDKLE"
        if "denovo_seed_orig" not in st.session_state:
            st.session_state["denovo_seed_orig"] = "ADEEGDDEEDKLE"

        col_ctrl, col_3d = st.columns([1.05, 1.25])
        with col_ctrl:
            st.markdown("#### Step 1 & Step 2: Prepare Seed & Mask Positions (`*`)")
            b_rand, b_mask = st.columns(2)
            with b_rand:
                if st.button("Step 1: Generate Random Seed (13 AA)", use_container_width=True):
                    rng_s = np.random.default_rng()
                    rseq = "".join(rng_s.choice(AA_LIST, size=13))
                    st.session_state["denovo_seed_orig"] = rseq
                    st.session_state["denovo_template"] = rseq
                    st.session_state.pop("denovo_result", None)
            with b_mask:
                if st.button("Step 2: Auto-Mask 45% Positions (*)", use_container_width=True):
                    cur = list(st.session_state["denovo_template"])
                    if "*" not in cur:
                        st.session_state["denovo_seed_orig"] = "".join(cur)
                    else:
                        cur = list(st.session_state.get("denovo_seed_orig", "ADEEGDDEEDKLE"))
                    rng_m = np.random.default_rng()
                    n_m = max(2, int(round(len(cur) * 0.45)))
                    for idx in rng_m.choice(len(cur), size=min(n_m, len(cur)), replace=False):
                        cur[idx] = "*"
                    st.session_state["denovo_template"] = "".join(cur)
                    st.session_state.pop("denovo_result", None)

            template_in = st.text_input(
                "Current Seed / Masked Template (edit directly or use * for [MASK] sites, 5-30 AA)",
                key="denovo_template",
            )
            k_rounds = st.slider("Iterative Masking & Circuit-Steering Rounds", min_value=3, max_value=12, value=8)
            c_de = st.checkbox("Clamp Acidic Brake OFF (L28 #3152 = 0)", value=True, key="dn_de")
            c_cys = st.checkbox("Dial ON 2-Cys Disulfide Loop (L27 #588 + L30H4)", value=True, key="dn_cys")
            c_rw = st.checkbox("Dial ON Arg/Trp Anchor (L29 #3346 + Soft-APD3 Cap)", value=True, key="dn_rw")
            c_spps = st.checkbox("Enforce SPPS Clean Developability", value=True, key="dn_spps")
            close_ss = st.checkbox("Oxidize 2-Cys Disulfide Bond (Covalent S-S Bridge in 3D)", value=True, key="dn_ss")
            run_seed = st.number_input("Random Seed", min_value=1, max_value=9999, value=42, step=1)

            st.markdown("#### Step 3: Synthesize & Fold 3D BBB Shuttle")
            if st.button("Step 3: Generate BBB Peptide & 3D Structure", type="primary", use_container_width=True):
                gen_seq, traj = synthesize_de_novo_masked(
                    bundle, template_in, n_rounds=k_rounds,
                    clamp_de_off=c_de, dial_cys_loop=c_cys, dial_arg_trp=c_rw,
                    spps_clean=c_spps, seed=int(run_seed),
                )
                st.session_state["denovo_result"] = {
                    "seed_orig": st.session_state.get("denovo_seed_orig", template_in),
                    "masked": template_in,
                    "gen_seq": gen_seq,
                    "traj": traj,
                    "close_ss": close_ss,
                }

            # Live 3-step permeability tracker (always visible from Step 1 onward!)
            seed_seq_clean = clean_sequence(st.session_state.get("denovo_seed_orig", template_in))
            if len(seed_seq_clean) < 5:
                seed_seq_clean = clean_sequence(template_in.replace("*", "A")) or "ADEEGDDEEDKLE"
            p_step1, _, s1_summ, s1_cset, _, s1_gate, _ = score_peptide(bundle, seed_seq_clean)

            mask_pos = [i for i, ch in enumerate(template_in.strip().upper()) if ch == "*"]
            unmasked_only = clean_sequence(template_in)
            p_step2 = score_peptide(bundle, unmasked_only)[0] if len(unmasked_only) >= 5 else p_step1

            dn_res = st.session_state.get("denovo_result")
            st.markdown("#### Live 3-Step BBB Permeability Progression")
            st1, st2, st3 = st.columns(3)
            with st1:
                render_kpi("Step 1: Seed", f"P = {p_step1:.3f}", f"{s1_gate} | {seed_seq_clean[:13]}", "teal" if p_step1 >= 0.68 else "crimson")
            with st2:
                if mask_pos:
                    render_kpi("Step 2: Masked", f"{len(mask_pos)}/{len(template_in)} masked", f"Unmasked core P = {p_step2:.3f}", "purple")
                else:
                    render_kpi("Step 2: Masked", "0 masked", "Click Step 2 or add *", "amber")
            with st3:
                if dn_res is not None:
                    gen_seq = dn_res["gen_seq"]
                    gp, _, gsumm, gcset, gc_acc, ggate, gg_acc = score_peptide(bundle, gen_seq)
                    render_kpi("Step 3: Synthesized", f"P = {gp:.3f} ({gp - p_step1:+.2f})", f"{ggate} | {gcset}", gg_acc)
                else:
                    render_kpi("Step 3: Synthesized", "Pending", "Click Step 3 to generate", "blue")

            if dn_res is not None:
                gen_seq = dn_res["gen_seq"]
                traj = dn_res["traj"]
                gp, _, gsumm, gcset, _, _, _ = score_peptide(bundle, gen_seq)
                g_id, _, _ = nearest_train_match(gen_seq, tuple(bundle["train_seqs"]), tuple(bundle["train_labels"]))
                st.success(
                    f"**Seed:** `{dn_res['seed_orig']}` (P={p_step1:.3f})  ->  **Masked:** `{dn_res['masked']}`  ->  "
                    f"**Synthesized:** `{gen_seq}` (P={gp:.3f}, delta={gp - p_step1:+.3f}, Train ID={g_id*100:.1f}%, SPPS={gsumm['spps_status']})"
                )
                tdf = pd.DataFrame(traj)
                fig_t = go.Figure(go.Scatter(x=tdf["round"], y=tdf["prob"], mode="lines+markers", line=dict(color=PALETTE["teal"], width=3), marker=dict(size=8)))
                fig_t.add_hline(y=p_step1, line_dash="dot", line_color=PALETTE["crimson"], annotation_text=f"Step 1 Seed ({p_step1:.2f})")
                fig_t.add_hline(y=bundle["prec90_thresh"], line_dash="dash", line_color="#000000", annotation_text="Prec90 Gate (0.78)")
                fig_t.update_layout(title="Iterative Circuit-Steered Evolution Trajectory", xaxis_title="Evolution Round", yaxis_title="BBB Probability", yaxis=dict(range=[0.0, 1.05]), height=260, margin=dict(t=40, b=35))
                st.plotly_chart(style_pub_plotly(fig_t), use_container_width=True, theme=None)

        with col_3d:
            st.markdown("#### Live Interactive 3D Structure Viewer & BBB Feature Overlays")
            dn_res = st.session_state.get("denovo_result")
            if dn_res is not None:
                active_seq = dn_res["gen_seq"]
                active_stage = f"Step 3 Synthesized De Novo BBB Peptide: {active_seq}"
                active_masks = None
                active_ss = dn_res["close_ss"]
            elif mask_pos:
                active_seq = seed_seq_clean
                active_stage = f"Step 2 Masked Seed ({len(mask_pos)} purple [MASK] sites highlighted): {template_in}"
                active_masks = mask_pos
                active_ss = close_ss
            else:
                active_seq = seed_seq_clean
                active_stage = f"Step 1 Initial Seed Peptide: {active_seq}"
                active_masks = None
                active_ss = close_ss

            # Toggleable BBB Feature Overlay Checkboxes (updates 3D colors, surfaces, labels & floating legend live!)
            ov1, ov2, ov3, ov4 = st.columns(4)
            with ov1:
                ov_cys = st.checkbox("2-Cys S-S Loop", value=True, key="ov_cys")
                ov_lbl = st.checkbox("3D Residue Labels", value=True, key="ov_lbl")
            with ov2:
                ov_cat = st.checkbox("Cationic Arg/Lys", value=True, key="ov_cat")
                ov_surf = st.checkbox("Translucent Halo", value=True, key="ov_surf")
            with ov3:
                ov_aro = st.checkbox("Trp/Aromatic Anchor", value=True, key="ov_aro")
                ov_hyd = st.checkbox("Hydrophobic Core", value=False, key="ov_hyd")
            with ov4:
                ov_acd = st.checkbox("Acidic D/E Brake", value=True, key="ov_acd")

            overlays_cfg = {
                "cys": ov_cys, "cationic": ov_cat, "aromatic": ov_aro,
                "acidic": ov_acd, "hydrophobic": ov_hyd, "labels": ov_lbl, "surface": ov_surf,
            }

            pdb_txt, pdb_src = fetch_3d_pdb(active_seq, close_disulfide=active_ss)
            st.info(f"**Currently Viewing:** `{active_stage}`")
            st.caption(f"Structure Engine: **{pdb_src}**")
            render_3dmol_viewer(pdb_txt, seq=active_seq, height=470, masked_indices=active_masks, overlays=overlays_cfg, viewer_id="bs3d_tab4")
            st.download_button(
                f"Download {active_seq}.pdb (Open in PyMOL)",
                data=pdb_txt.encode("utf-8"),
                file_name=f"BrainShuttle_{active_seq}.pdb",
                mime="chemical/x-pdb",
                use_container_width=True,
            )

    # =========================================================================
    # TAB 5: TOP-24 WET-LAB ATLAS
    # =========================================================================
    with tab5:
        st.subheader("BrainShuttle-Gen Top-24 Wet-Lab Shortlist Atlas")
        top24 = bundle.get("top24_df", pd.DataFrame())
        if not top24.empty:
            st.dataframe(top24, use_container_width=True, hide_index=True)
            st.download_button(
                "Download Top-24 Wet-Lab Shortlist (CSV)",
                data=top24.to_csv(index=False).encode("utf-8"),
                file_name="BrainShuttle_Gen_Top24_WetLab_Shortlist.csv",
                mime="text/csv",
            )
        else:
            st.info("Top-24 CSV not bundled.")

    # =========================================================================
    # TAB 6: LOCKED HOLDOUT & PRECISION-FIRST BENCHMARK
    # =========================================================================
    with tab6:
        st.subheader("Locked Holdout Test (n = 130, <50% Global Identity) Benchmark Comparison")
        bench_df = pd.DataFrame([
            ("Tri-PLM Orthogonal Multimodal (M11)", 0.76, 0.73, 0.73, 0.48, "16 TP / 3 FP (84.2% PPV at F0.5)"),
            ("Tri-PLM Orthogonal Consensus (B4)", 0.76, 0.73, 0.72, 0.45, "3 TP / 0 FP (100.0% PPV at Prec90)"),
            ("ProtT5-XL Multi-Station (B1)", 0.76, 0.71, 0.71, 0.44, "9 TP / 0 FP (100.0% PPV at Prec90)"),
            ("ESM-2 Multi-Station + Soft-APD3 (C2b)", 0.76, 0.72, 0.72, 0.46, "20 TP / 3 FP (87.0% PPV at Prec85)"),
            ("Zero-pLM BioChem-62 Ensemble", 0.75, 0.70, 0.66, 0.39, "Fast CPU baseline (collapses to 0.48 on LDO4)"),
            ("Multi-Station ESM-2 Multimodal", 0.75, 0.71, 0.70, 0.43, "12 TP / 2 FP (85.7% PPV at F0.5)"),
            ("ESM-C 600M Multi-Station (B2)", 0.74, 0.69, 0.69, 0.40, "Strongest solo pLM on B3Pdb LDO (0.76)"),
            ("ESM-2 650M Terminal Layer L33 Only", 0.74, 0.68, 0.67, 0.37, "Degrades vs intermediate peak layers"),
            ("Static 3D ETKDGv3 Conformers Only", 0.66, 0.60, 0.56, 0.24, "Negative control (static 3D vacuum proxy)"),
            ("Length-Only Nonlinear Control", 0.41, 0.40, 0.38, 0.00, "Negative control (shortcut eliminated)"),
        ], columns=["Model Architecture", "Full Holdout AUROC (n=130)", "<40% ID AUROC (n=79)", "Holdout AUPRC", "Holdout MCC", "Precision-First / Key Finding"])

        fig_b = go.Figure()
        fig_b.add_trace(go.Bar(
            y=bench_df["Model Architecture"][::-1], x=bench_df["Full Holdout AUROC (n=130)"][::-1],
            name="Full Holdout (<50% ID, n=130)", orientation="h",
            marker=dict(color=PALETTE["blue"], line=dict(color="#000000", width=0.8)),
        ))
        fig_b.add_trace(go.Bar(
            y=bench_df["Model Architecture"][::-1], x=bench_df["<40% ID AUROC (n=79)"][::-1],
            name="Ultra-Strict Low Homology (<40% ID, n=79)", orientation="h",
            marker=dict(color=PALETTE["teal"], line=dict(color="#000000", width=0.8)),
        ))
        fig_b.add_vline(x=0.50, line_dash="dot", line_color="#000000", annotation_text="Chance (0.50)")
        fig_b.update_layout(
            barmode="group", title="Core Pure-BBB Architectures: Full Holdout vs. Ultra-Strict <40% Identity AUROC",
            xaxis=dict(range=[0.35, 0.85], title="Locked Holdout AUROC"), height=460, margin=dict(l=260, r=30, t=50, b=45),
        )
        st.plotly_chart(style_pub_plotly(fig_b), use_container_width=True, theme=None)
        render_pub_table(bench_df)

    # =========================================================================
    # TAB 7: MODEL CARD & USER GUIDE
    # =========================================================================
    with tab7:
        st.subheader("BrainShuttle-Explorer — Model Card, Scope & Citation")
        st.markdown(
            """
            **Intended Use:** Rapid, leak-free in silico triage, conformal uncertainty quantification, 33-layer circuit inspection, and de novo masked BBB shuttle synthesis for 5-30 AA canonical linear peptides.

            **Training & Calibration Corpus (100% Pure-BBB):**
            - `Train_CV`: `n = 557` (223 BBB+, 334 cleaved Swiss-Prot mature peptide negatives)
            - `Val_Cal`: `n = 57` (held-out calibration partition for `Prec85`/`Prec90` thresholds and Mondrian/Distance-Weighted conformal sets)
            - `Test_Holdout`: `n = 130` (strictly isolated at `<50%` global identity, `<80%` semi-global identity, and `0` shared 5-mers)

            **Key Limitations:**
            - Live Tab 1 and Tab 4 scoring uses the lightweight CPU `PureBBB_BioChem62` model (`Bio44 + RDKit Chem18`) for instant Cloud Run responsiveness; full GPU Tri-PLM (`ESM-2 650M + ProtT5-XL + ESM-C 600M`) scoring and ESM-2 MLM masked generation are provided in the companion GitHub release.
            - Predictions apply to unmodified canonical 5-30 AA L-peptides; cyclic, stapled, or D-amino-acid analogues fall outside the calibrated applicability domain.

            **Acknowledgments & GPU Compute Support:**
            - See **Tab 8 (Acknowledgments)** for full GPU compute infrastructure credits to **[Jarvis Labs AI](https://jarvislabs.ai/products/vm)**.
            """
        )

    # =========================================================================
    # TAB 8: ACKNOWLEDGMENTS
    # =========================================================================
    with tab8:
        st.subheader("Acknowledgments & Compute Infrastructure")
        st.markdown(
            """
            <div style="padding:16px 20px;border:1.5px solid #0F2B5B;border-radius:10px;background:#F4F8FD;margin-bottom:16px;">
              <h4 style="margin:0 0 8px 0;color:#0F2B5B;">GPU Compute Infrastructure — Jarvis Labs AI</h4>
              <p style="margin:0;color:#111827;font-size:15px;line-height:1.6;">
                We gratefully acknowledge <a href="https://jarvislabs.ai/products/vm" target="_blank" style="color:#0F2B5B;font-weight:700;text-decoration:underline;"><strong>Jarvis Labs AI</strong></a>
                for their generous GPU compute support and high-memory cloud virtual machine infrastructure
                (<code>https://jarvislabs.ai/products/vm</code>). Their cloud GPU resources powered our
                multi-PLM representation extraction (<strong>ESM-2 650M</strong>, <strong>ProtT5-XL</strong>,
                and <strong>ESM-C 600M</strong>), all-33-layer Top-K sparse autoencoder (SAE) training,
                live activation-steering causal sweeps, and blind cross-architecture verification of our
                de novo BBB shuttle candidates.
              </p>
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.markdown(
            """
            **Research Team:**
            - **Bharath Kumar Bolla**
            - **Raghavender Surya Upadhyayula**
            - **Pratiti Bhadra** (Corresponding Author — `b_pratiti@cb.amrita.edu`)

            **Open-Source & Curated Resources:**
            - Experimental BBB peptide curation from **B3Pdb** and cleaved mature negative peptides from **UniProt/Swiss-Prot**.
            - Open-weight protein language models from Meta AI (**ESM-2 650M**), Rostlab (**ProtT5-XL**), and EvolutionaryScale (**ESM-C 600M**), alongside **RDKit**, **Streamlit**, and **Plotly**.
            """
        )


if __name__ == "__main__":
    main()
