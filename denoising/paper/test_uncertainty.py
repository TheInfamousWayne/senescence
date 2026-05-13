#!/usr/bin/env python3
"""Test Direction C: MC-Tweedie uncertainty per subject.

Outputs:
  - {subj}_mc_mean.nii.gz   : per-voxel mean across N=30 MC samples (4D)
  - {subj}_mc_std.nii.gz    : per-voxel std  across N=30 MC samples (4D)
  - {subj}_tumor_uncertainty.png : 4-panel figure
      (a) tumor uncertainty std at frame=8 (mid-uptake)
      (b) histogram of std values per BIC cluster
      (c) cluster contours overlaid on the std map
      (d) per-cluster mean std summary
"""
import argparse
import os
import sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
import nibabel as nib
import torch
import torch.nn as nn
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.mixture import GaussianMixture
from sklearn.preprocessing import StandardScaler

from score_network import ScoreUNet25D
from uncertainty import mc_tweedie_4d

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from n2v_phase1 import save_volume                                       # noqa: E402


class EpsToXhat(nn.Module):
    def __init__(self, m): super().__init__(); self.m = m
    def forward(self, x, sigma):
        eps = self.m(x, sigma)
        sigma_b = sigma.view(-1, 1, 1, 1)
        return x[:, 1:2] - sigma_b * eps


def cluster_tumor(tacs_NxT, k_max=6, random_state=0):
    scaler = StandardScaler().fit(tacs_NxT)
    X = scaler.transform(tacs_NxT)
    best = None
    for k in range(1, k_max + 1):
        if k > X.shape[0]: break
        gm = GaussianMixture(n_components=k, covariance_type="diag",
                              random_state=random_state, max_iter=200,
                              reg_covar=1e-4)
        gm.fit(X)
        bic = gm.bic(X)
        if best is None or bic < best[0]:
            best = (bic, k, gm)
    bic, K, gm = best
    return K, gm.predict(X)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--input", required=True)
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--masks_npz", required=True)
    p.add_argument("--out_dir", required=True)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--sigma", type=float, default=0.003)
    p.add_argument("--n_samples", type=int, default=30)
    p.add_argument("--subject", required=True)
    args = p.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    device = torch.device(args.device)
    img = nib.load(args.input)
    raw = np.asarray(img.dataobj, dtype=np.float32)
    affine = img.affine
    zero_mask = (raw == 0)
    vmin, vmax = float(raw.min()), float(raw.max())
    norm4d = (raw - vmin) / (vmax - vmin + 1e-8)
    norm_t = torch.from_numpy(norm4d).to(device)

    data = np.load(args.masks_npz)
    tumor_mask = data["tumor_mask"]; blood_mask = data["blood_mask"]

    model = ScoreUNet25D(in_ch=3, out_ch=1, base=32).to(device)
    model.load_state_dict(torch.load(args.checkpoint, map_location=device))
    model.eval()
    score_model = EpsToXhat(model).to(device)

    print(f"[{args.subject}] running N={args.n_samples} MC Tweedie samples ...")
    mean_t, std_t = mc_tweedie_4d(score_model, norm_t, args.sigma,
                                    n_samples=args.n_samples, device=device,
                                    patch=64, overlap=0.5)
    mean_4d = mean_t.cpu().numpy() * (vmax - vmin) + vmin
    std_4d  = std_t.cpu().numpy()  * (vmax - vmin)   # std is multiplicative

    out_mean = f"{args.out_dir}/{args.subject}_mc_mean.nii.gz"
    out_std  = f"{args.out_dir}/{args.subject}_mc_std.nii.gz"
    save_volume(mean_4d, affine, out_mean, support_mask=zero_mask)
    save_volume(std_4d,  affine, out_std,  support_mask=zero_mask)
    print(f"  saved mean → {out_mean}")
    print(f"  saved std  → {out_std}")

    # ---- Tumor uncertainty analysis ----
    tumor_tacs_den = mean_4d[tumor_mask]      # (N_tumor, T)
    tumor_std_T    = std_4d[tumor_mask]       # (N_tumor, T)
    # Per-voxel uncertainty proxy: time-mean of std
    tumor_unc = tumor_std_T.mean(axis=1)
    # Cluster the DENOISED tumor TACs (so clusters align with the denoised image)
    K, labels = cluster_tumor(tumor_tacs_den)

    fig, axes = plt.subplots(2, 2, figsize=(14, 10))

    # (a) Tumor uncertainty map at frame 8
    ax = axes[0, 0]
    z_counts = tumor_mask.sum(axis=(0, 1))
    z_best = int(np.argmax(z_counts))
    bg = mean_4d[..., 8].mean() if False else mean_4d[:, :, z_best, :].mean(-1)
    sl_std = std_4d[:, :, z_best, :].mean(-1)
    body = bg > np.percentile(bg[bg > 0], 5)
    im = ax.imshow(sl_std.T, cmap="hot", origin="lower",
                    vmin=0, vmax=np.percentile(std_4d[tumor_mask].mean(-1), 99))
    ax.set_title(f"(a) Per-voxel MC uncertainty (time-mean)\n"
                  f"axial z={z_best}, N={args.n_samples}", fontsize=11)
    ax.set_xticks([]); ax.set_yticks([])
    plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    # (b) Histogram per cluster
    ax = axes[0, 1]
    cmap = plt.get_cmap("tab10")
    for k in range(K):
        ax.hist(tumor_unc[labels == k], bins=24, alpha=0.55,
                 color=cmap(k), label=f"cluster {k}  (n={int((labels==k).sum())})")
    ax.set_xlabel("per-voxel MC std (Bq/mL)")
    ax.set_ylabel("voxel count")
    ax.set_title("(b) MC uncertainty by tumor cluster", fontsize=11)
    ax.legend(fontsize=8, loc="best"); ax.grid(alpha=0.3)

    # (c) Cluster contours overlaid on uncertainty map
    ax = axes[1, 0]
    im2 = ax.imshow(sl_std.T, cmap="hot", origin="lower",
                     vmin=0, vmax=np.percentile(std_4d[tumor_mask].mean(-1), 99))
    map3d = np.full(tumor_mask.shape, -1, dtype=int)
    map3d[tumor_mask] = labels
    sl_lab = map3d[:, :, z_best]
    for k in range(K):
        m = (sl_lab == k)
        if m.any():
            ax.contour(m.T, levels=[0.5], colors=[cmap(k)], linewidths=1.5)
    ax.set_title("(c) MC uncertainty with cluster contours", fontsize=11)
    ax.set_xticks([]); ax.set_yticks([])

    # (d) Per-cluster mean uncertainty summary
    ax = axes[1, 1]
    cluster_means = [tumor_unc[labels == k].mean() for k in range(K)]
    cluster_stds  = [tumor_unc[labels == k].std()  for k in range(K)]
    cluster_sizes = [int((labels == k).sum())      for k in range(K)]
    bars = ax.bar(range(K), cluster_means, yerr=cluster_stds,
                   color=[cmap(k) for k in range(K)], alpha=0.85,
                   edgecolor="black", capsize=4)
    for i, (m, s, n) in enumerate(zip(cluster_means, cluster_stds, cluster_sizes)):
        ax.text(i, m + s + 0.01 * max(cluster_means), f"n={n}",
                 ha="center", fontsize=9)
    ax.set_xticks(range(K))
    ax.set_xticklabels([f"cluster {k}" for k in range(K)])
    ax.set_ylabel("mean MC uncertainty (Bq/mL)")
    ax.set_title("(d) Per-cluster mean MC uncertainty ± SD", fontsize=11)
    ax.grid(alpha=0.3, axis="y")

    fig.suptitle(f"Subject {args.subject} — MC-Tweedie uncertainty   "
                  f"(N={args.n_samples}, σ={args.sigma}, "
                  f"K_BIC={K}, n_tumor={int(tumor_mask.sum())})",
                  fontsize=12)
    plt.tight_layout()
    out_png = f"{args.out_dir}/{args.subject}_tumor_uncertainty.png"
    plt.savefig(out_png, dpi=130, bbox_inches="tight")
    plt.close(fig)
    print(f"  saved figure → {out_png}")

    # Console summary
    print(f"\nMC uncertainty summary (subject {args.subject}):")
    print(f"  Tumor voxels: {tumor_mask.sum()}")
    print(f"  Mean per-voxel std (time-mean) over tumor: {tumor_unc.mean():.2f} Bq/mL")
    print(f"  Median: {np.median(tumor_unc):.2f},  P90: {np.percentile(tumor_unc, 90):.2f}")
    print(f"  Clusters (BIC): K={K}")
    for k in range(K):
        n = int((labels == k).sum())
        m = tumor_unc[labels == k].mean()
        print(f"    cluster {k}  n={n:>4}  mean std = {m:.2f} Bq/mL")


if __name__ == "__main__":
    main()
