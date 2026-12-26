#!/usr/bin/env python3
"""
QUEUED GPU SCRIPT — WP1.6 (Backlog #7 + Q10):
Top-K SAE Sparsity Sweep (k = 16 vs. k = 32 vs. k = 64) at Key ESM-2 650M Layers
(L7 early peak, L26 carboxyl bundle, L27 2-Cys, L28 Acidic brake, L29 Arg/Trp)
across 3 random seeds (42, 123, 777), strictly unsupervised on Train_CV (n = 557)!

Metrics per (layer, k):
  - Held-out / Train_CV reconstruction R^2 & MSE
  - 5-fold cluster-disjoint OOF BBB AUROC (unstandardized L2-logistic)
  - Monosemanticity margin (|r1| - |r2_independent|, descriptor |r_desc| < 0.65)
  - Polysemanticity fraction (>= 2 distinct phenomena at |r| >= 0.30, active >= 10)
  - Top-1 descriptor recovery |r|

Renders 300-DPI Pareto figure: figures/gpu_wave1/Fig_WP1_6_TopK_Sparsity_Sweep_16_32_64.png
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
import torch.nn as nn
import torch.nn.functional as F
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold

ROOT = Path(__file__).resolve().parent.parent
RES_DIR = ROOT / "results"
FIG_DIR = ROOT / "figures" / "gpu_wave1"
FIG_DIR.mkdir(parents=True, exist_ok=True)


class TopKSAE(nn.Module):
    def __init__(self, d_in=1280, d_sae=4096, k_top=32):
        super().__init__()
        self.d_in, self.d_sae, self.k_top = d_in, d_sae, k_top
        self.b_pre = nn.Parameter(torch.zeros(d_in))
        self.enc = nn.Linear(d_in, d_sae, bias=True)
        self.dec = nn.Linear(d_sae, d_in, bias=False)
        nn.init.kaiming_uniform_(self.enc.weight, a=math.sqrt(5))
        with torch.no_grad():
            self.dec.weight.copy_(self.enc.weight.T)
            self.dec.weight.div_(self.dec.weight.norm(dim=0, keepdim=True) + 1e-8)

    def forward(self, x):
        xc = x - self.b_pre
        pre = F.relu(self.enc(xc))
        vals, idx = torch.topk(pre, k=self.k_top, dim=-1)
        z = torch.zeros_like(pre)
        z.scatter_(-1, idx, vals)
        x_hat = self.dec(z) + self.b_pre
        return x_hat, z

    def norm_decoder(self):
        with torch.no_grad():
            self.dec.weight.div_(self.dec.weight.norm(dim=0, keepdim=True) + 1e-8)


def fast_correl_mat(Z, Y):
    Zc = Z.astype(np.float64) - Z.astype(np.float64).mean(axis=0, keepdims=True)
    Yc = Y.astype(np.float64) - Y.astype(np.float64).mean(axis=0, keepdims=True)
    zn = np.sqrt((Zc * Zc).sum(axis=0, keepdims=True)).T
    yn = np.sqrt((Yc * Yc).sum(axis=0, keepdims=True))
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(zn * yn > 1e-12, (Zc.T @ Yc) / (zn * yn), 0.0)


def main():
    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[WP1.6] Running Top-K SAE Sparsity Sweep (k=16,32,64; 3 seeds) on {device}...", flush=True)

    npz = np.load(ROOT / "data" / "feature_cache" / "stageB_features_all33.npz", allow_pickle=True)
    parts = np.array([str(p) for p in npz["partition"]])
    tr_m = parts == "train_cv"
    te_m = parts == "test_holdout"
    y_tr = npz["label"][tr_m].astype(int)
    cids_tr = npz["cluster_id"][tr_m].astype(int)
    Y_tr = np.hstack([npz["bio44_intensive"], npz["bio2_extensive"], npz["chem18"]])[tr_m].astype(np.float64)
    desc_corr = np.abs(fast_correl_mat(Y_tr, Y_tr))

    layers = [7, 26, 27, 28, 29]
    ks = [16, 32, 64]
    seeds = [42, 123, 777]
    sgkf = StratifiedGroupKFold(n_splits=5)
    folds = list(sgkf.split(np.zeros(len(y_tr)), y_tr, groups=cids_tr))

    rows = []
    for lnum in layers:
        X_tr_raw = npz["esm_mean_all33"][tr_m, lnum - 1, :].astype(np.float32)
        X_te_raw = npz["esm_mean_all33"][te_m, lnum - 1, :].astype(np.float32)
        mu = X_tr_raw.mean(axis=0)
        sd = X_tr_raw.std(axis=0) + 1e-8
        X_tr_t = torch.from_numpy((X_tr_raw - mu) / sd).to(device)
        X_te_t = torch.from_numpy((X_te_raw - mu) / sd).to(device)

        for k in ks:
            r2_tr_s, r2_te_s, auc_s, marg_s, poly_s, top1_s = [], [], [], [], [], []
            for seed in seeds:
                torch.manual_seed(seed)
                np.random.seed(seed)
                model = TopKSAE(1280, 4096, k_top=k).to(device)
                opt = torch.optim.AdamW(model.parameters(), lr=1.5e-3, weight_decay=0.0)
                model.train()
                bs = 128
                for ep in range(180):
                    perm = torch.randperm(X_tr_t.size(0), device=device)
                    for st in range(0, X_tr_t.size(0), bs):
                        xb = X_tr_t[perm[st:st + bs]]
                        xh, _ = model(xb)
                        loss = F.mse_loss(xh, xb)
                        opt.zero_grad()
                        loss.backward()
                        opt.step()
                        model.norm_decoder()
                model.eval()
                with torch.no_grad():
                    xh_tr, Z_tr_t = model(X_tr_t)
                    xh_te, _ = model(X_te_t)
                r2_tr = float(1.0 - ((xh_tr - X_tr_t) ** 2).sum() / (((X_tr_t - X_tr_t.mean(0)) ** 2).sum() + 1e-12))
                r2_te = float(1.0 - ((xh_te - X_te_t) ** 2).sum() / (((X_te_t - X_te_t.mean(0)) ** 2).sum() + 1e-12))
                Z_tr = Z_tr_t.cpu().numpy()

                # 5-fold cluster-disjoint BBB AUROC (unstd L2 LogReg)
                oof = np.zeros(len(y_tr))
                for ti, vi in folds:
                    clf = LogisticRegression(C=0.01, class_weight="balanced", max_iter=500)
                    clf.fit(Z_tr[ti], y_tr[ti])
                    oof[vi] = clf.predict_proba(Z_tr[vi])[:, 1]
                auc = float(roc_auc_score(y_tr, oof))

                # Monosemanticity margin & polysemanticity fraction (active >= 10 peptides)
                act_cnt = (Z_tr > 0).sum(axis=0)
                R = fast_correl_mat(Z_tr, Y_tr)
                margins, n_poly, n_sig = [], 0, 0
                best_desc_r = 0.0
                for sw in np.where(act_cnt >= 10)[0]:
                    row = np.abs(R[sw])
                    t1 = int(np.argmax(row))
                    r1 = float(row[t1])
                    if r1 > best_desc_r:
                        best_desc_r = r1
                    if r1 >= 0.30:
                        n_sig += 1
                        indep = desc_corr[t1] < 0.65
                        r2_ind = float(row[indep].max()) if indep.any() else 0.0
                        margins.append(r1 - r2_ind)
                        if r2_ind >= 0.30:
                            n_poly += 1

                r2_tr_s.append(r2_tr)
                r2_te_s.append(r2_te)
                auc_s.append(auc)
                marg_s.append(float(np.mean(margins)) if margins else 0.0)
                poly_s.append(float(n_poly / max(1, n_sig)))
                top1_s.append(best_desc_r)

            def ms(a):
                return round(float(np.mean(a)), 4), round(float(np.std(a, ddof=1) / math.sqrt(len(a))), 4)

            rec = {
                "layer": f"L{lnum}", "k_top": k,
                "r2_train_mean": ms(r2_tr_s)[0], "r2_train_sem": ms(r2_tr_s)[1],
                "r2_test_mean": ms(r2_te_s)[0], "r2_test_sem": ms(r2_te_s)[1],
                "oof_bbb_auroc_mean": ms(auc_s)[0], "oof_bbb_auroc_sem": ms(auc_s)[1],
                "mono_margin_mean": ms(marg_s)[0], "mono_margin_sem": ms(marg_s)[1],
                "polysemantic_frac_mean": ms(poly_s)[0], "polysemantic_frac_sem": ms(poly_s)[1],
                "best_desc_r_mean": ms(top1_s)[0],
            }
            rows.append(rec)
            print(f"  L{lnum:02d} k={k:2d} | R2_te={rec['r2_test_mean']:.3f}±{rec['r2_test_sem']:.3f} | "
                  f"BBB_AUC={rec['oof_bbb_auroc_mean']:.3f}±{rec['oof_bbb_auroc_sem']:.3f} | "
                  f"Margin={rec['mono_margin_mean']:.3f} | Poly={100*rec['polysemantic_frac_mean']:.1f}% | Top1|r|={rec['best_desc_r_mean']:.3f}", flush=True)

    df = pd.DataFrame(rows)
    df.to_csv(RES_DIR / "wp1_6_topk_sparsity_sweep_16_32_64.csv", index=False)
    (RES_DIR / "wp1_6_topk_sparsity_sweep_16_32_64.json").write_text(json.dumps({"runtime_sec": round(time.time() - t0, 1), "device": str(device), "rows": rows}, indent=2), encoding="utf-8")

    # 300-DPI Pareto Figure
    plt.rcParams.update({"font.family": "DejaVu Sans", "axes.edgecolor": "#000000", "text.color": "#000000", "figure.facecolor": "#FFFFFF"})
    fig = plt.figure(figsize=(14.0, 5.8), dpi=300)
    ax1 = fig.add_axes([0.07, 0.16, 0.40, 0.69])
    ax2 = fig.add_axes([0.56, 0.16, 0.41, 0.69])
    xl = np.arange(len(layers))
    w = 0.25
    colors = {16: "#0072B2", 32: "#009E73", 64: "#E69F00"}
    for idx_k, k in enumerate(ks):
        sub = df[df["k_top"] == k]
        ax1.bar(xl + (idx_k - 1) * w, sub["r2_test_mean"], yerr=sub["r2_test_sem"], capsize=2.5, width=w,
                color=colors[k], edgecolor="#000000", lw=0.7, label=f"Top-K = {k}")
        ax2.bar(xl + (idx_k - 1) * w, sub["mono_margin_mean"], yerr=sub["mono_margin_sem"], capsize=2.5, width=w,
                color=colors[k], edgecolor="#000000", lw=0.7, label=f"Top-K = {k}")
    ax1.set_xticks(xl); ax1.set_xticklabels([f"L{l}" for l in layers], fontsize=8.5, fontweight="bold")
    ax1.set_ylim(0.0, 0.78); ax1.set_ylabel("Unseen Test Reconstruction R² (Mean ± SEM)", fontsize=9.0, fontweight="bold")
    ax1.set_title("A. Test Reconstruction R² vs. Sparsity (k = 16, 32, 64)", fontsize=10.0, fontweight="bold", pad=12)
    ax1.legend(loc="upper left", fontsize=7.8, frameon=True, edgecolor="#000000")
    ax1.grid(axis="y", linestyle=":", alpha=0.4); ax1.spines["top"].set_visible(False); ax1.spines["right"].set_visible(False)

    ax2.set_xticks(xl); ax2.set_xticklabels([f"L{l}" for l in layers], fontsize=8.5, fontweight="bold")
    ax2.set_ylabel("Monosemanticity Margin (|r₁| − |r₂_indep.|)", fontsize=9.0, fontweight="bold")
    ax2.set_title("B. Concept Purity vs. Sparsity Level (3 Seeds)", fontsize=10.0, fontweight="bold", pad=12)
    ax2.legend(loc="upper right", fontsize=7.8, frameon=True, edgecolor="#000000")
    ax2.grid(axis="y", linestyle=":", alpha=0.4); ax2.spines["top"].set_visible(False); ax2.spines["right"].set_visible(False)
    fig.savefig(FIG_DIR / "Fig_WP1_6_TopK_Sparsity_Sweep_16_32_64.png", dpi=300, facecolor="#FFFFFF")
    plt.close(fig)
    print(f"[DONE] WP1.6 finished in {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
