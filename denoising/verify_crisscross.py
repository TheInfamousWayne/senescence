#!/usr/bin/env python3
"""
Verify the criss-cross-from-mean-TTA hypothesis on the Phase 1.5 PET output.

Produces three PNGs:
  1. per_axis_compare.png — input + each per-axis prediction + mean + median,
     in axial/coronal/sagittal views. If the hypothesis is right:
       - axis0 prediction shows stripes along axes 1,2 (in-plane of axial cut)
       - axis1 prediction shows stripes along axes 0,2 (in-plane of coronal)
       - axis2 prediction shows stripes along axes 0,1 (in-plane of sagittal)
       - the mean shows the criss-cross superposition
       - the median is mostly free of stripes
  2. fft_compare.png — 2-D log-magnitude FFT of a uniform body region for
     each variant. Stripe artifacts appear as bright spikes along the
     orthogonal frequency axes; isotropic noise gives a smooth blob.
  3. residual.png — (mean − median) and (per-axis − median) difference
     images. Highlights exactly what the median is rejecting.
"""

import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import nibabel as nib
import numpy as np

ROOT = "/home/wsic/Projects/senescence/denoising"
SUBJ = "007"
PER_AXIS_DIR = f"{ROOT}/results/phase1_5_median/pet/{SUBJ}_per_axis"
INPUT_PATH   = f"{ROOT}/results/phase1/pet/{SUBJ}_input_meantime.nii.gz"
MEAN_PATH    = f"{ROOT}/results/phase1_5/pet/{SUBJ}_meantime.nii.gz"        # old TTA=mean
MEDIAN_PATH  = f"{ROOT}/results/phase1_5_median/pet/{SUBJ}_meantime_median.nii.gz"
OUT_DIR      = f"{ROOT}/results/phase1_5_median/pet"


def load(path):
    img = nib.load(path)
    return np.asarray(img.dataobj, dtype=np.float32), img.affine


def main():
    inp, aff = load(INPUT_PATH)
    ax0, _ = load(f"{PER_AXIS_DIR}/axis0.nii.gz")
    ax1, _ = load(f"{PER_AXIS_DIR}/axis1.nii.gz")
    ax2, _ = load(f"{PER_AXIS_DIR}/axis2.nii.gz")
    mean_tta, _   = load(MEAN_PATH)
    median_tta, _ = load(MEDIAN_PATH)
    # Per-axis files were saved in normalised [0,1] space (before
    # denormalisation in denoise_3d); rescale them to the input intensity
    # range so they're directly comparable.
    vmin, vmax = float(inp.min()), float(inp.max())
    for v in (ax0, ax1, ax2):
        np.clip(v, 0.0, None, out=v)
    ax0 = ax0 * (vmax - vmin) + vmin
    ax1 = ax1 * (vmax - vmin) + vmin
    ax2 = ax2 * (vmax - vmin) + vmin
    # Restore zero support so they match the mean/median saved earlier
    zero_mask = (inp == 0)
    for v in (ax0, ax1, ax2):
        v[zero_mask] = 0.0
    print(f"Input shape {inp.shape}, range {inp.min():.0f}..{inp.max():.0f}")

    # ------------------------------------------------------------------
    # Choose mid-COM slices in each view
    # ------------------------------------------------------------------
    def com(vol, axis):
        proj = vol.sum(axis=tuple(i for i in range(3) if i != axis))
        return int(np.round((np.arange(proj.size) * proj).sum() / max(proj.sum(), 1)))

    ax_idx  = com(inp, 2)   # axial slice index (axis 2 is S/I)
    cor_idx = com(inp, 1)
    sag_idx = com(inp, 0)

    nz = inp[inp > 0]
    vmin, vmax = np.percentile(nz, (1, 99))
    print(f"  display range: {vmin:.0f}..{vmax:.0f}")

    variants = [
        ("Input",      inp),
        ("Axis 0 only", ax0),
        ("Axis 1 only", ax1),
        ("Axis 2 only", ax2),
        ("TTA: mean",   mean_tta),
        ("TTA: median", median_tta),
    ]

    # ------------------------------------------------------------------
    # Plot 1: per-axis comparison, axial/coronal/sagittal
    # ------------------------------------------------------------------
    fig, axes = plt.subplots(3, len(variants), figsize=(24, 12))
    for ri, (label, idx, slicer) in enumerate([
        ("Axial",    ax_idx,  lambda v: v[:, :, ax_idx].T),
        ("Coronal",  cor_idx, lambda v: v[:, cor_idx, :].T[::-1]),
        ("Sagittal", sag_idx, lambda v: v[sag_idx, :, :].T[::-1]),
    ]):
        # Tight crop
        ref = slicer(inp)
        if (ref > 0).any():
            mask = ref > np.percentile(ref[ref > 0], 5)
            ys, xs = np.where(mask)
            pad = 8
            y0, y1 = max(0, ys.min() - pad), min(ref.shape[0], ys.max() + pad)
            x0, x1 = max(0, xs.min() - pad), min(ref.shape[1], xs.max() + pad)
        else:
            y0, y1, x0, x1 = 0, ref.shape[0], 0, ref.shape[1]

        for ci, (name, vol) in enumerate(variants):
            sl = slicer(vol)[y0:y1, x0:x1]
            ax = axes[ri, ci]
            ax.imshow(sl, cmap="gray", vmin=vmin, vmax=vmax)
            if ri == 0:
                ax.set_title(name, fontsize=11)
            if ci == 0:
                ax.set_ylabel(label, fontsize=11)
            ax.set_xticks([]); ax.set_yticks([])
    fig.suptitle(f"PET {SUBJ}: per-axis TTA verification (Phase 1.5)", fontsize=13)
    plt.tight_layout()
    out1 = f"{OUT_DIR}/{SUBJ}_per_axis_compare.png"
    plt.savefig(out1, dpi=130, bbox_inches="tight")
    plt.close(fig)
    print(f"saved {out1}")

    # ------------------------------------------------------------------
    # Plot 2: FFT log-magnitude in a uniform body region
    # ------------------------------------------------------------------
    # Use a 128×128 patch centred on the body in axial mid-slice.
    ref = inp[:, :, ax_idx]
    nz_ax = ref > np.percentile(ref[ref > 0], 5) if (ref > 0).any() else None
    if nz_ax is not None and nz_ax.any():
        ys, xs = np.where(nz_ax)
        cy, cx = int(ys.mean()), int(xs.mean())
    else:
        cy, cx = ref.shape[0] // 2, ref.shape[1] // 2
    half = 64
    cy = max(half, min(ref.shape[0] - half, cy))
    cx = max(half, min(ref.shape[1] - half, cx))

    fig, axes = plt.subplots(2, len(variants), figsize=(24, 8))
    for ci, (name, vol) in enumerate(variants):
        sl = vol[cy - half:cy + half, cx - half:cx + half, ax_idx].astype(np.float32)
        axes[0, ci].imshow(sl, cmap="gray", vmin=vmin, vmax=vmax)
        axes[0, ci].set_title(name, fontsize=11)
        axes[0, ci].set_xticks([]); axes[0, ci].set_yticks([])

        # FFT
        sl_centered = sl - sl.mean()
        F = np.fft.fftshift(np.fft.fft2(sl_centered))
        mag = np.log1p(np.abs(F))
        axes[1, ci].imshow(mag, cmap="magma")
        axes[1, ci].set_xticks([]); axes[1, ci].set_yticks([])
    axes[0, 0].set_ylabel("Image (128×128)", fontsize=11)
    axes[1, 0].set_ylabel("log|FFT|", fontsize=11)
    fig.suptitle(f"PET {SUBJ}: spectral check — stripes appear as bright spikes "
                 "along kx, ky axes", fontsize=12)
    plt.tight_layout()
    out2 = f"{OUT_DIR}/{SUBJ}_fft_compare.png"
    plt.savefig(out2, dpi=130, bbox_inches="tight")
    plt.close(fig)
    print(f"saved {out2}")

    # ------------------------------------------------------------------
    # Plot 3: residual (mean − median)
    # ------------------------------------------------------------------
    fig, axes = plt.subplots(1, 3, figsize=(16, 5))
    diff = mean_tta - median_tta
    rng = np.percentile(np.abs(diff[diff != 0]), 99) if (diff != 0).any() else 1
    for ai, (label, slicer) in enumerate([
        ("Axial",    lambda v: v[:, :, ax_idx].T),
        ("Coronal",  lambda v: v[:, cor_idx, :].T[::-1]),
        ("Sagittal", lambda v: v[sag_idx, :, :].T[::-1]),
    ]):
        ax = axes[ai]
        im = ax.imshow(slicer(diff), cmap="seismic", vmin=-rng, vmax=rng)
        ax.set_title(f"{label}: mean − median", fontsize=11)
        ax.set_xticks([]); ax.set_yticks([])
    plt.colorbar(im, ax=axes.ravel().tolist(), shrink=0.7)
    fig.suptitle(f"PET {SUBJ}: what the median TTA rejected (the criss-cross residual)",
                 fontsize=12)
    out3 = f"{OUT_DIR}/{SUBJ}_residual_mean_minus_median.png"
    plt.savefig(out3, dpi=130, bbox_inches="tight")
    plt.close(fig)
    print(f"saved {out3}")


if __name__ == "__main__":
    main()
