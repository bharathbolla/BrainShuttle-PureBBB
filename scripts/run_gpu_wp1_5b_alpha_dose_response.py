#!/usr/bin/env python3
"""
WP1.5b (Follow-up to Q14 / WP1.5):
Higher-alpha Dose-Response Steering Sweep (alpha = 0, 6, 15, 30, 50)
on frozen ESM-2 650M (fp16, residue-masked CLS/EOS/PAD-safe hooks).

Addresses the gentle-perturbation finding in WP1.5 (where alpha = 6.0 yielded
modest shifts peaking at L32: mean delta Orth-Rand = +0.027). Measures:
  1. Live residual-stream L2 norm ||h_l||_2 at each injection layer (L4, L16, L28, L32)
     to report exact relative perturbation ratio alpha / ||h_l||_2 (off-manifold check).
  2. BOTH total P(BBB+) >= 0.50 rate (n = 120) AND true flip rate restricted to
     initially negative peptides (base P(BBB+) < 0.50, ~96 peptides).
  3. 3-trial matched-norm random baselines, raw CAA, and orthogonalized circuit vectors,
     with exact non-zero (k+1)/(B+1) paired bootstrap p-values.
  4. Individual dose-response curves (alpha = 0, 6, 15, 30, 50) at L28 and L32 for the
     exact same 6 contrasting test_holdout peptides (P1-P6) from WP1.5.

Renders two 300-DPI figures in figures/gpu_wave1/ and saves JSON + CSV in results/.
"""
import json
import math
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from transformers import AutoModelForMaskedLM, AutoTokenizer

ROOT = Path(__file__).resolve().parent.parent
RES_DIR = ROOT / "results"
FIG_DIR = ROOT / "figures" / "gpu_wave1"
FIG_DIR.mkdir(parents=True, exist_ok=True)


def unit(v):
    v = np.asarray(v, dtype=np.float32)
    return v / (np.linalg.norm(v) + 1e-12)


def gram_schmidt_orth(target, off_targets):
    v = target.astype(np.float64).copy()
    for o in off_targets:
        ou = o.astype(np.float64)
        n = np.linalg.norm(ou)
        if n > 1e-12:
            ou = ou / n
            v = v - np.dot(v, ou) * ou
    return unit(v)


def exact_paired_boot_p(deltas, rng, B=2000):
    bs_means = rng.choice(deltas, size=(B, len(deltas)), replace=True).mean(axis=1)
    k_ext = int(min((bs_means <= 0).sum(), (bs_means >= 0).sum()))
    return float(min(1.0, 2.0 * (k_ext + 1) / (B + 1)))


def main():
    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[WP1.5b] Starting alpha dose-response sweep (0, 6, 15, 30, 50) on {device}...", flush=True)
    if device.type == "cuda":
        free_b, total_b = torch.cuda.mem_get_info()
        print(f"  VRAM before load: {free_b/1e9:.2f} GB free / {total_b/1e9:.2f} GB total", flush=True)

    npz = np.load(ROOT / "data" / "feature_cache" / "stageB_features_all33.npz", allow_pickle=True)
    seqs = np.array([str(s) for s in npz["canonical_seq"]])
    parts = np.array([str(p) for p in npz["partition"]])
    y_all = npz["label"].astype(int)
    bio44 = npz["bio44_intensive"].astype(np.float64)
    X_all33 = npz["esm_mean_all33"].astype(np.float32)

    tr_m = parts == "train_cv"
    te_m = parts == "test_holdout"

    # Frozen L33 BBB linear probe strictly on Train_CV (557) — identical to WP1.5
    sc_probe = StandardScaler().fit(X_all33[tr_m, 32, :])
    clf_probe = LogisticRegression(C=0.01, class_weight="balanced", max_iter=500).fit(
        sc_probe.transform(X_all33[tr_m, 32, :]), y_all[tr_m]
    )
    w_bbb = clf_probe.coef_[0].astype(np.float32)
    b_bbb = float(clf_probe.intercept_[0])
    mu_p = sc_probe.mean_.astype(np.float32)
    sd_p = sc_probe.scale_.astype(np.float32)

    # Identical orthogonalized and CAA steering vectors from Train_CV
    y_tr = y_all[tr_m]
    acid_tr = (bio44[tr_m, 22] > 0.05).astype(int)
    cys_tr = (bio44[tr_m, 42] >= 0.5).astype(int)
    rw_tr = (bio44[tr_m, 41] >= 0.15).astype(int)
    len_tr = (npz["length"][tr_m] >= np.median(npz["length"][tr_m])).astype(int)
    hyd_tr = (bio44[tr_m, 27] >= np.median(bio44[tr_m, 27])).astype(int)

    eval_depths = [4, 16, 28, 32]
    alphas = [0.0, 6.0, 15.0, 30.0, 50.0]

    orth_vecs, caa_vecs = {}, {}
    for l in eval_depths:
        Xl = X_all33[tr_m, l - 1, :]
        v_bbb = unit(Xl[y_tr == 1].mean(0) - Xl[y_tr == 0].mean(0))
        v_acid = unit(Xl[acid_tr == 1].mean(0) - Xl[acid_tr == 0].mean(0))
        v_cys = unit(Xl[cys_tr == 1].mean(0) - Xl[cys_tr == 0].mean(0))
        v_rw = unit(Xl[rw_tr == 1].mean(0) - Xl[rw_tr == 0].mean(0))
        v_len = unit(Xl[len_tr == 1].mean(0) - Xl[len_tr == 0].mean(0))
        v_hyd = unit(Xl[hyd_tr == 1].mean(0) - Xl[hyd_tr == 0].mean(0))
        v_target = unit(0.6 * v_rw + 0.4 * v_cys - 0.6 * v_acid)
        orth_vecs[l] = gram_schmidt_orth(v_target, [v_len, v_hyd])
        caa_vecs[l] = v_bbb

    # Load exact same 6 peptides from WP1.5 JSON for 1-to-1 continuity
    wp15_prev = json.loads((RES_DIR / "wp1_5_per_peptide_and_stratified_steering.json").read_text(encoding="utf-8"))
    six_specs = [(r["label"], r["seq"], r["split"]) for r in wp15_prev["six_individual_peptides"]]

    # Exact same stratified n = 120 non-BBB cohort (seed 42)
    rng = np.random.default_rng(42)
    te_neg = list(np.where(te_m & (y_all == 0))[0])
    tr_neg = list(np.where(tr_m & (y_all == 0))[0])
    extra_tr = list(rng.choice(tr_neg, size=120 - len(te_neg), replace=False))
    cohort_idx = te_neg + extra_tr
    c_seqs = [str(seqs[i]) for i in cohort_idx]
    assert len(c_seqs) == 120

    # Pre-generate 3 fixed random unit vectors per layer (reproducible across alphas)
    rng_rand = np.random.default_rng(2026)
    rand_vecs = {l: [unit(rng_rand.standard_normal(1280)) for _ in range(3)] for l in eval_depths}

    tok = AutoTokenizer.from_pretrained("facebook/esm2_t33_650M_UR50D")
    model = AutoModelForMaskedLM.from_pretrained(
        "facebook/esm2_t33_650M_UR50D",
        dtype=torch.float16 if device.type == "cuda" else torch.float32,
    ).to(device)
    model.eval()
    blocks = model.esm.encoder.layer

    if device.type == "cuda":
        alloc_gb = torch.cuda.memory_allocated() / 1e9
        print(f"  Model loaded in {time.time()-t0:.1f}s | torch allocated: {alloc_gb:.2f} GB", flush=True)

    def score_prob(h_vec_np):
        z = (h_vec_np - mu_p) / sd_p
        logit = float(np.dot(z, w_bbb) + b_bbb)
        return logit, float(1.0 / (1.0 + math.exp(-max(-30.0, min(30.0, logit)))))

    @torch.no_grad()
    def steer_batch(seq_list, layer_idx_1based, vec_np, alpha=0.0, capture_norm=False):
        enc = tok(seq_list, return_tensors="pt", padding=True).to(device)
        attn = enc["attention_mask"]
        ids = enc["input_ids"]
        res_mask = (attn == 1) & (ids != tok.cls_token_id) & (ids != tok.eos_token_id) & (ids != tok.pad_token_id)
        v_t = torch.from_numpy(vec_np).to(device=device, dtype=model.dtype).view(1, 1, -1)
        m_t = res_mask.unsqueeze(-1).to(dtype=model.dtype)
        norms = []

        def hook(mod, inp, out):
            h_main = out[0] if isinstance(out, tuple) else out
            if capture_norm:
                h_f = h_main.float()
                nrm = torch.linalg.vector_norm(h_f, dim=-1)  # (B, T)
                vals = nrm[res_mask].cpu().numpy()
                norms.append(vals)
            if alpha != 0.0:
                h_new = h_main + alpha * m_t * v_t
                return (h_new,) + out[1:] if isinstance(out, tuple) else h_new
            return out

        h = blocks[layer_idx_1based - 1].register_forward_hook(hook) if (layer_idx_1based is not None and (alpha != 0.0 or capture_norm)) else None
        try:
            out = model.esm(**enc, output_hidden_states=False)
            last_h = out.last_hidden_state.float()
            mf = res_mask.unsqueeze(-1).float()
            pooled = ((last_h * mf).sum(dim=1) / mf.sum(dim=1).clamp(min=1.0)).cpu().numpy()
        finally:
            if h is not None:
                h.remove()
        if capture_norm:
            return pooled, np.concatenate(norms)
        return pooled

    bs = 16  # conservative batch size for minimal VRAM footprint alongside running jobs

    def eval_cohort(l_num, vec_np, alpha_val, capture_norm=False):
        probs, logits, all_norms = [], [], []
        for st in range(0, len(c_seqs), bs):
            sub = c_seqs[st:st + bs]
            if capture_norm:
                po, nm = steer_batch(sub, l_num, vec_np, alpha=alpha_val, capture_norm=True)
                all_norms.append(nm)
            else:
                po = steer_batch(sub, l_num, vec_np, alpha=alpha_val, capture_norm=False)
            for row in po:
                lg, pr = score_prob(row)
                logits.append(lg)
                probs.append(pr)
        if capture_norm:
            return np.array(logits), np.array(probs), np.concatenate(all_norms)
        return np.array(logits), np.array(probs)

    # 1. Measure baseline unsteered predictions and live residual-stream norms per depth
    zero_v = np.zeros(1280, dtype=np.float32)
    base_lg, base_pr = eval_cohort(None, zero_v, 0.0, capture_norm=False)
    init_neg_mask = base_pr < 0.50
    n_init_neg = int(init_neg_mask.sum())
    n_init_pos = int((~init_neg_mask).sum())
    print(f"  Baseline n=120: median P={np.median(base_pr):.4f}, already>=0.50: {n_init_pos}/120 ({100*n_init_pos/120:.1f}%), initially<0.50: {n_init_neg}/120", flush=True)

    layer_norms = {}
    for l in eval_depths:
        _, _, nms = eval_cohort(l, zero_v, 0.0, capture_norm=True)
        layer_norms[l] = float(np.mean(nms))
        print(f"  Layer L{l:02d} mean residue ||h_l||_2 = {layer_norms[l]:.2f} (SD {np.std(nms):.2f})", flush=True)

    # 2. Cohort dose-response sweep
    cohort_rows = []
    boot_rng = np.random.default_rng(777)
    for l in eval_depths:
        hnorm = layer_norms[l]
        for a in alphas:
            if a == 0.0:
                pr_o, pr_c, pr_r = base_pr, base_pr, base_pr
                lg_o, lg_c, lg_r = base_lg, base_lg, base_lg
                p_or, p_co = 1.0, 1.0
            else:
                lg_o, pr_o = eval_cohort(l, orth_vecs[l], a)
                lg_c, pr_c = eval_cohort(l, caa_vecs[l], a)
                rt_lg, rt_pr = [], []
                for rv in rand_vecs[l]:
                    lgr, prr = eval_cohort(l, rv, a)
                    rt_lg.append(lgr)
                    rt_pr.append(prr)
                lg_r = np.mean(rt_lg, axis=0)
                pr_r = np.mean(rt_pr, axis=0)
                p_or = exact_paired_boot_p(pr_o - pr_r, boot_rng)
                p_co = exact_paired_boot_p(pr_c - pr_o, boot_rng)

            rec = {
                "layer": f"L{l}", "layer_num": l, "alpha": a,
                "mean_h_norm": round(hnorm, 3),
                "rel_perturbation_pct": round(100.0 * a / hnorm, 2),
                "base_median_prob": round(float(np.median(base_pr)), 4),
                "orth_median_prob": round(float(np.median(pr_o)), 4),
                "orth_q25": round(float(np.percentile(pr_o, 25)), 4),
                "orth_q75": round(float(np.percentile(pr_o, 75)), 4),
                "caa_median_prob": round(float(np.median(pr_c)), 4),
                "caa_q25": round(float(np.percentile(pr_c, 25)), 4),
                "caa_q75": round(float(np.percentile(pr_c, 75)), 4),
                "rand_median_prob": round(float(np.median(pr_r)), 4),
                "orth_total_ge050_pct": round(100.0 * float((pr_o >= 0.50).mean()), 2),
                "caa_total_ge050_pct": round(100.0 * float((pr_c >= 0.50).mean()), 2),
                "rand_total_ge050_pct": round(100.0 * float((pr_r >= 0.50).mean()), 2),
                "orth_true_flip_pct": round(100.0 * float((pr_o[init_neg_mask] >= 0.50).mean()), 2),
                "caa_true_flip_pct": round(100.0 * float((pr_c[init_neg_mask] >= 0.50).mean()), 2),
                "rand_true_flip_pct": round(100.0 * float((pr_r[init_neg_mask] >= 0.50).mean()), 2),
                "orth_mean_dlogit": round(float((lg_o - base_lg).mean()), 4),
                "caa_mean_dlogit": round(float((lg_c - base_lg).mean()), 4),
                "rand_mean_dlogit": round(float((lg_r - base_lg).mean()), 4),
                "mean_delta_orth_minus_rand": round(float((pr_o - pr_r).mean()), 4),
                "mean_delta_caa_minus_orth": round(float((pr_c - pr_o).mean()), 4),
                "p_orth_vs_rand": p_or,
                "p_caa_vs_orth": p_co,
            }
            cohort_rows.append(rec)
            print(
                f"  L{l:02d} a={a:4.0f} ({rec['rel_perturbation_pct']:5.1f}% ||h||) | "
                f"Orth={rec['orth_median_prob']:.3f} (flip {rec['orth_true_flip_pct']:5.1f}%) | "
                f"CAA={rec['caa_median_prob']:.3f} (flip {rec['caa_true_flip_pct']:5.1f}%) | "
                f"Rand={rec['rand_median_prob']:.3f} (flip {rec['rand_true_flip_pct']:5.1f}%) | "
                f"d(O-R)={rec['mean_delta_orth_minus_rand']:+.4f} p={p_or:.2e}",
                flush=True,
            )

    # 3. Individual dose-response curves for the exact 6 WP1.5 peptides at L28 and L32
    six_seqs = [s for _, s, _ in six_specs]
    base_six = steer_batch(six_seqs, None, zero_v, alpha=0.0)
    six_data = []
    for i, (lbl, sq, sp) in enumerate(six_specs):
        bl, bp = score_prob(base_six[i])
        entry = {"label": lbl, "seq": sq, "split": sp, "base_logit": round(bl, 4), "base_prob": round(bp, 4), "layers": {}}
        six_data.append(entry)

    for l in [28, 32]:
        for i in range(6):
            six_data[i]["layers"][f"L{l}"] = {"alphas": alphas, "orth_probs": [], "caa_probs": [], "rand_probs": []}
        for a in alphas:
            if a == 0.0:
                po_o, po_c, po_r_list = base_six, base_six, [base_six]
            else:
                po_o = steer_batch(six_seqs, l, orth_vecs[l], alpha=a)
                po_c = steer_batch(six_seqs, l, caa_vecs[l], alpha=a)
                po_r_list = [steer_batch(six_seqs, l, rv, alpha=a) for rv in rand_vecs[l]]
            for i in range(6):
                _, p_o = score_prob(po_o[i])
                _, p_c = score_prob(po_c[i])
                p_r = float(np.mean([score_prob(pr_arr[i])[1] for pr_arr in po_r_list]))
                six_data[i]["layers"][f"L{l}"]["orth_probs"].append(round(p_o, 4))
                six_data[i]["layers"][f"L{l}"]["caa_probs"].append(round(p_c, 4))
                six_data[i]["layers"][f"L{l}"]["rand_probs"].append(round(p_r, 4))

    # Save JSON + CSV
    out = {
        "runtime_sec": round(time.time() - t0, 1),
        "device": str(device),
        "n_cohort": 120,
        "n_initially_lt_050": n_init_neg,
        "n_initially_ge_050": n_init_pos,
        "eval_depths": eval_depths,
        "alphas": alphas,
        "layer_mean_h_norms": {f"L{k}": round(v, 3) for k, v in layer_norms.items()},
        "cohort_dose_response": cohort_rows,
        "six_peptide_dose_response": six_data,
    }
    (RES_DIR / "wp1_5b_alpha_dose_response_steering.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    pd.DataFrame(cohort_rows).to_csv(RES_DIR / "wp1_5b_alpha_dose_response_summary.csv", index=False)

    # Render Figure 1: Cohort Dose-Response (2-panel spacious layout, pitch-black #000000 text)
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "axes.edgecolor": "#000000",
        "text.color": "#000000",
        "xtick.color": "#000000",
        "ytick.color": "#000000",
        "axes.labelcolor": "#000000",
        "figure.facecolor": "#FFFFFF",
    })
    df = pd.DataFrame(cohort_rows)

    fig = plt.figure(figsize=(14.2, 5.9), dpi=300)
    ax1 = fig.add_axes([0.065, 0.16, 0.405, 0.68])
    ax2 = fig.add_axes([0.555, 0.16, 0.415, 0.68])

    sub32 = df[df["layer"] == "L32"]
    sub28 = df[df["layer"] == "L28"]
    ax1.fill_between(sub32["alpha"], sub32["orth_q25"], sub32["orth_q75"], color="#009E73", alpha=0.18, label="L32 Orth. IQR (25th–75th)")
    ax1.plot(sub32["alpha"], sub32["orth_median_prob"], "-o", color="#009E73", lw=2.2, ms=5.5, label="L32 Orthogonalized")
    ax1.plot(sub32["alpha"], sub32["caa_median_prob"], "--s", color="#0072B2", lw=2.0, ms=5.0, label="L32 Raw CAA")
    ax1.plot(sub32["alpha"], sub32["rand_median_prob"], ":^", color="#475569", lw=1.6, ms=5.0, label="L32 Random (3-trial)")
    ax1.plot(sub28["alpha"], sub28["orth_median_prob"], "-d", color="#D55E00", lw=1.6, ms=4.5, alpha=0.9, label="L28 Orthogonalized")
    ax1.axhline(0.50, color="#DC2626", linestyle="--", lw=1.0, label="Flip threshold = 0.50")
    ax1.set_xticks(alphas)
    ax1.set_ylim(0.0, 1.05)
    ax1.set_xlabel("Steering Magnitude α (L32: 0% to {:.0f}% of ||h||)".format(100 * 50 / layer_norms[32]), fontsize=9.2, fontweight="bold")
    ax1.set_ylabel("Cohort Median P(BBB+) (n = 120)", fontsize=9.2, fontweight="bold")
    ax1.set_title("A. Cohort Median P(BBB+) vs. α (L28 and L32)", fontsize=10.2, fontweight="bold", pad=12)
    ax1.legend(loc="upper left", fontsize=7.0, frameon=True, edgecolor="#000000")
    ax1.grid(linestyle=":", alpha=0.45)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)

    depth_colors = {4: "#64748B", 16: "#E69F00", 28: "#D55E00", 32: "#009E73"}
    for l in eval_depths:
        sd = df[df["layer_num"] == l]
        pct50 = 100.0 * 50.0 / layer_norms[l]
        ax2.plot(sd["alpha"], sd["orth_true_flip_pct"], "-o", color=depth_colors[l], lw=2.0, ms=5.0,
                 label=f"L{l} Orth. (α=50 ≈ {pct50:.0f}% ||h||)")
        ax2.plot(sd["alpha"], sd["rand_true_flip_pct"], ":", color=depth_colors[l], lw=1.1, alpha=0.7)
    ax2.plot([], [], ":", color="#000000", lw=1.2, label="Dotted = 3-trial random ctrl.")
    ax2.set_xticks(alphas)
    ax2.set_ylim(-2, 105)
    ax2.set_xlabel("Steering Magnitude α", fontsize=9.2, fontweight="bold")
    ax2.set_ylabel(f"True Flip Rate (%, n = {n_init_neg} initially < 0.50)", fontsize=9.2, fontweight="bold")
    ax2.set_title("B. True Flip Rate Across Layers vs. α (Random Dotted)", fontsize=10.2, fontweight="bold", pad=12)
    ax2.legend(loc="upper left", fontsize=7.0, frameon=True, edgecolor="#000000")
    ax2.grid(linestyle=":", alpha=0.45)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    fig.savefig(FIG_DIR / "Fig_WP1_5b_Alpha_DoseResponse_Cohort.png", dpi=300, facecolor="#FFFFFF")
    plt.close(fig)

    # Render Figure 2: 6 Individual Peptide Dose-Response Curves (L28 solid vs L32 dashed)
    fig, axes = plt.subplots(2, 3, figsize=(14.5, 8.3), dpi=300, sharex=True, sharey=True)
    for ax, sr in zip(axes.flat, six_data):
        d28, d32 = sr["layers"]["L28"], sr["layers"]["L32"]
        ax.axhline(sr["base_prob"], color="#64748B", linestyle="--", lw=1.0, label=f"Unsteered ({sr['base_prob']:.2f})")
        ax.axhline(0.50, color="#DC2626", linestyle=":", lw=0.9, label="Flip = 0.50")
        ax.plot(alphas, d32["orth_probs"], "-o", color="#009E73", lw=2.0, ms=4.5, label="L32 Orth.")
        ax.plot(alphas, d32["caa_probs"], "--s", color="#0072B2", lw=1.5, ms=3.8, label="L32 CAA")
        ax.plot(alphas, d32["rand_probs"], ":^", color="#64748B", lw=1.2, ms=3.5, label="L32 Random")
        ax.plot(alphas, d28["orth_probs"], "-d", color="#D55E00", lw=1.5, ms=3.8, alpha=0.85, label="L28 Orth.")
        ax.set_xticks(alphas)
        ax.set_ylim(-0.03, 1.05)
        ax.set_title(f"{sr['label']}\n{sr['seq'][:22]} ({sr['split']})", fontsize=8.4, fontweight="bold", color="#000000")
        ax.grid(linestyle=":", alpha=0.4)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
    for ax in axes[1, :]:
        ax.set_xlabel("Steering Magnitude α", fontsize=8.8, fontweight="bold")
    for ax in axes[:, 0]:
        ax.set_ylabel("L33 Probe P(BBB+)", fontsize=8.8, fontweight="bold")
    axes[0, 0].legend(loc="upper left", fontsize=6.4, frameon=True, edgecolor="#000000")
    fig.suptitle("Individual Dose-Response Steering Curves: α = 0, 6, 15, 30, 50 (L28 & L32)", fontsize=12.0, fontweight="bold", y=0.98, color="#000000")
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(FIG_DIR / "Fig_WP1_5b_6Peptide_DoseResponse_Curves.png", dpi=300, facecolor="#FFFFFF")
    plt.close(fig)

    print(f"[DONE] WP1.5b completed in {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
