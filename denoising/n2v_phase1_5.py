#!/usr/bin/env python3
"""
Phase 1.5 N2V2 self-supervised denoiser.

Targets specific complaints from Phase 1:
  - PET horizontal stripes near hot spots → multi-orientation training
    (random axial/coronal/sagittal patches) + 3-axis TTA at inference.
  - MRI residual noise in air background → body-mask-aware L2-toward-zero.
  - MRI/PET residual noise inside body (without re-smudging) →
    edge-aware total-variation regularizer weighted by 1/(1 + |∇input|).

Architecture and self-supervision identical to Phase 1 (2.5D 3-channel U-Net,
GroupNorm, MaxBlurPool, no first skip, median blind-spot masking on the
centre slice). Only the dataset, loss, and inference change.

Note: PET voxels are anisotropic (≈0.39×0.41×0.82 mm). Multi-orientation
training feeds patches whose physical aspect ratio differs by ~2× along z
vs in-plane. We accept this for now; resampling to isotropic before
training is a tracked future improvement.
"""

import argparse
import os
import random

import nibabel as nib
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader

from n2v_phase1 import (
    N2V2UNet25D, ssim_loss, grad_l1, _hann2d,
    save_volume, load_volume,
)


# ---------------------------------------------------------------------------
# Body mask
# ---------------------------------------------------------------------------

def compute_body_mask(volume, method="auto", low_pct=10.0):
    """Body mask from input intensity. Returns float32 in {0, 1}.

    method="auto":
        - PET-like (zero_frac ≥ 5%, i.e. exact zeros outside FOV): body =
          (volume > p10-of-nonzero). Cheap and accurate when "background"
          means literal zero.
        - MRI-like (zero_frac < 5%, air has thermal noise): low-threshold +
          **largest connected component + hole-filling**. A pure intensity
          threshold misclassifies dark organ interior as air; the morphology
          step recovers the proper body silhouette.
    method="percentile" / "otsu" / "morphology" forces a specific path.
    """
    from scipy.ndimage import binary_fill_holes, label
    from skimage.filters import threshold_otsu

    nz = volume[volume > 0]
    if nz.size == 0:
        return np.ones_like(volume, dtype=np.float32)

    if method == "auto":
        method = "percentile" if (volume == 0).mean() >= 0.05 else "morphology"

    if method == "percentile":
        thresh = float(np.percentile(nz, low_pct))
        return (volume > thresh).astype(np.float32)

    if method == "otsu":
        try:
            thresh = float(threshold_otsu(nz))
            return (volume > thresh).astype(np.float32)
        except Exception:
            thresh = float(np.percentile(nz, low_pct))
            return (volume > thresh).astype(np.float32)

    if method == "morphology":
        from scipy.ndimage import binary_opening
        # Threshold above the air-noise band, then morphologically open to
        # remove scattered speckle "islands" before taking the largest
        # connected component. Hole-filling at the end recovers dark organs.
        thresh = float(np.percentile(volume, 40.0))
        seed = volume > thresh
        seed = binary_opening(seed, iterations=2)
        labeled, n_cc = label(seed)
        if n_cc == 0:
            return seed.astype(np.float32)
        sizes = np.bincount(labeled.ravel())
        sizes[0] = 0
        body_seed = (labeled == int(sizes.argmax()))
        body = binary_fill_holes(body_seed)
        return body.astype(np.float32)

    raise ValueError(f"Unknown body-mask method: {method}")


# ---------------------------------------------------------------------------
# Loss additions
# ---------------------------------------------------------------------------

def edge_aware_tv(pred, ref, body, sigma=None):
    """Anisotropic TV inside body mask, weighted by 1 / (1 + |∇ref|/σ).
    Smooths flat tissue, leaves edges alone."""
    if sigma is None:
        # adaptive sigma: 5% of in-batch input range
        with torch.no_grad():
            sigma = (ref.amax() - ref.amin()).clamp_min(1e-3) * 0.05
    dx_pred = pred[..., :, 1:] - pred[..., :, :-1]
    dy_pred = pred[..., 1:, :] - pred[..., :-1, :]
    dx_ref  = (ref[..., :, 1:] - ref[..., :, :-1]).abs()
    dy_ref  = (ref[..., 1:, :] - ref[..., :-1, :]).abs()
    wx = 1.0 / (1.0 + dx_ref / sigma)
    wy = 1.0 / (1.0 + dy_ref / sigma)
    mx = body[..., :, 1:] * body[..., :, :-1]
    my = body[..., 1:, :] * body[..., :-1, :]
    lx = (dx_pred.abs() * wx * mx).sum() / mx.sum().clamp_min(1e-8)
    ly = (dy_pred.abs() * wy * my).sum() / my.sum().clamp_min(1e-8)
    return lx + ly


def air_l2(pred, body):
    """L2 toward zero outside the body mask. Quiets the air background
    without affecting body voxels."""
    air = 1.0 - body
    return (pred * pred * air).sum() / air.sum().clamp_min(1e-8)


# ---------------------------------------------------------------------------
# Multi-orientation 2.5D dataset with median masking
# ---------------------------------------------------------------------------

class N2V2DatasetMulti(Dataset):
    """Random axis (axial/coronal/sagittal), random 3-slice context along it,
    random 64×64 crop, N2V2 median masking on the centre slice."""

    def __init__(self, volume, body_mask, patch=64, steps=200, batch=64,
                 mask_frac=0.02, neighbor_radius=5):
        self.v = volume
        self.body = body_mask
        self.fov = (volume != 0).astype(np.float32)
        self.patch = patch
        self.n = steps * batch
        self.mask_frac = mask_frac
        self.r = neighbor_radius
        self.shape = volume.shape

    def __len__(self):
        return self.n

    def _three_slice(self, axis, idx):
        s_low  = max(0, idx - 1)
        s_high = min(self.shape[axis] - 1, idx + 1)
        sl_m = np.take(self.v, s_low,  axis=axis)
        sl_c = np.take(self.v, idx,    axis=axis)
        sl_p = np.take(self.v, s_high, axis=axis)
        return np.stack([sl_m, sl_c, sl_p], axis=0)

    def __getitem__(self, _):
        # Pick axis whose plane is large enough for a patch
        for _try in range(5):
            axis = random.randint(0, 2)
            other = [a for a in range(3) if a != axis]
            if all(self.shape[a] >= self.patch for a in other):
                break

        idx = random.randint(0, self.shape[axis] - 1)
        sl3 = self._three_slice(axis, idx)               # (3, A, B)
        fov = np.take(self.fov,  idx, axis=axis)
        body = np.take(self.body, idx, axis=axis)

        H, W = sl3.shape[1], sl3.shape[2]
        # Pad if a slice happens to be smaller than the patch
        ph = max(0, self.patch - H)
        pw = max(0, self.patch - W)
        if ph or pw:
            sl3 = np.pad(sl3,  ((0, 0), (0, ph), (0, pw)))
            fov = np.pad(fov,  ((0, ph), (0, pw)))
            body = np.pad(body, ((0, ph), (0, pw)))
            H, W = sl3.shape[1], sl3.shape[2]

        top  = random.randint(0, H - self.patch)
        left = random.randint(0, W - self.patch)
        sl3   = sl3[:, top:top + self.patch, left:left + self.patch].copy()
        fov   = fov[top:top + self.patch,    left:left + self.patch].copy()
        body  = body[top:top + self.patch,   left:left + self.patch].copy()

        # Median masking on the centre slice
        n_masked = max(1, int(self.mask_frac * self.patch * self.patch))
        ys = np.random.randint(0, self.patch, n_masked)
        xs = np.random.randint(0, self.patch, n_masked)

        mask = np.zeros((self.patch, self.patch), dtype=np.float32)
        target = sl3[1].copy()
        noisy_centre = sl3[1].copy()
        r = self.r
        for y, x in zip(ys, xs):
            if fov[y, x] == 0:
                continue
            mask[y, x] = 1.0
            y0, y1 = max(0, y - r), min(self.patch, y + r + 1)
            x0, x1 = max(0, x - r), min(self.patch, x + r + 1)
            neighbors = sl3[1, y0:y1, x0:x1].flatten().tolist()
            cidx = (y - y0) * (x1 - x0) + (x - x0)
            if 0 <= cidx < len(neighbors):
                neighbors.pop(cidx)
            if not neighbors:
                neighbors = [sl3[1, y, x]]
            noisy_centre[y, x] = float(np.median(neighbors))
        sl3[1] = noisy_centre

        return (
            torch.from_numpy(sl3),                            # (3,P,P) input
            torch.from_numpy(target).unsqueeze(0),            # (1,P,P) target
            torch.from_numpy(mask).unsqueeze(0),              # (1,P,P) blind-spot mask
            torch.from_numpy(fov).unsqueeze(0),               # (1,P,P) FOV (loss weight)
            torch.from_numpy(body).unsqueeze(0),              # (1,P,P) body mask
        )


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------

def train(model, volume, body_mask, args, device):
    ds = N2V2DatasetMulti(volume, body_mask, patch=args.patch_size,
                          steps=args.steps_per_epoch, batch=args.batch_size,
                          mask_frac=0.02)
    loader = DataLoader(ds, batch_size=args.batch_size, shuffle=True,
                        num_workers=2, pin_memory=(device.type == "cuda"))
    opt = optim.Adam(model.parameters(), lr=args.lr)
    sched = optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)

    w = dict(l1=1.0, ssim=0.1, grad=0.05, tv=0.05, air=0.1)

    for epoch in range(args.epochs):
        model.train()
        running = {k: 0.0 for k in ("loss", "l1", "ssim", "grad", "tv", "air")}
        nb = 0
        for inp, tgt, msk, fov, body in loader:
            inp = inp.to(device); tgt = tgt.to(device)
            msk = msk.to(device); fov = fov.to(device); body = body.to(device)
            ref_centre = inp[:, 1:2]                 # input centre slice (3-channel inp[:,1])

            pred = model(inp)
            l_l1   = ((pred - tgt).abs() * msk).sum() / msk.sum().clamp_min(1e-8)
            l_ss   = ssim_loss(pred, tgt, fov)
            l_gr   = grad_l1(pred, tgt, fov)
            l_tv   = edge_aware_tv(pred, ref_centre, body)
            l_air  = air_l2(pred, body)

            loss = (w["l1"] * l_l1 + w["ssim"] * l_ss + w["grad"] * l_gr
                    + w["tv"] * l_tv + w["air"] * l_air)

            opt.zero_grad()
            loss.backward()
            opt.step()

            running["loss"] += loss.item()
            running["l1"]   += l_l1.item()
            running["ssim"] += l_ss.item()
            running["grad"] += l_gr.item()
            running["tv"]   += l_tv.item()
            running["air"]  += l_air.item()
            nb += 1
        sched.step()
        avg = {k: v / max(nb, 1) for k, v in running.items()}
        print(f"Epoch [{epoch+1}/{args.epochs}]  loss={avg['loss']:.5f}"
              f"  l1={avg['l1']:.5f}  ssim={avg['ssim']:.5f}"
              f"  grad={avg['grad']:.5f}  tv={avg['tv']:.5f}"
              f"  air={avg['air']:.5f}  lr={sched.get_last_lr()[0]:.2e}")
    return model


# ---------------------------------------------------------------------------
# Inference: 2.5D Hann-windowed tile averaging along one axis.
# Outer wrapper applies it along all three axes and averages (TTA).
# ---------------------------------------------------------------------------

def _infer_along_axis_zero(model, volume, device, patch=64, overlap=0.5):
    """Same recipe as Phase-1 infer_volume25d but assumes axis 0 is the
    slicing direction. Returned array has same shape as input."""
    model.eval()
    Nz, H, W = volume.shape
    out = np.zeros_like(volume); wsum = np.zeros_like(volume)
    stride = max(1, int(patch * (1 - overlap)))
    win = _hann2d(patch)

    with torch.no_grad():
        for z in range(Nz):
            zm, zp = max(0, z - 1), min(Nz - 1, z + 1)
            sl3 = np.stack([volume[zm], volume[z], volume[zp]], axis=0)
            ys = list(range(0, H - patch + 1, stride))
            if not ys or ys[-1] + patch < H: ys.append(max(0, H - patch))
            xs = list(range(0, W - patch + 1, stride))
            if not xs or xs[-1] + patch < W: xs.append(max(0, W - patch))
            for top in ys:
                for left in xs:
                    p = sl3[:, top:top + patch, left:left + patch]
                    t = torch.from_numpy(p).unsqueeze(0).to(device)
                    pred = model(t).squeeze().cpu().numpy()
                    out[z, top:top + patch, left:left + patch]  += pred * win
                    wsum[z, top:top + patch, left:left + patch] += win
    return out / np.maximum(wsum, 1e-8)


def infer_tta(model, volume, device, patch=64, overlap=0.5, axes=(0, 1, 2),
              aggregation="mean", per_axis_dir=None, affine=None):
    """Multi-axis test-time augmentation. `aggregation` ∈ {"mean", "median"}.
    Median rejects the per-axis residual stripe as an outlier vs the other
    two axes — kills the criss-cross pattern that mean averaging creates.
    If `per_axis_dir` is set, each axis's denoised volume is saved as
    NIfTI (requires `affine`)."""
    per_axis = []
    for axis in axes:
        permuted = np.moveaxis(volume, axis, 0).copy()
        denoised = _infer_along_axis_zero(model, permuted, device, patch=patch, overlap=overlap)
        denoised_back = np.moveaxis(denoised, 0, axis).astype(np.float32)
        per_axis.append(denoised_back)
        if per_axis_dir is not None:
            os.makedirs(per_axis_dir, exist_ok=True)
            out_path = os.path.join(per_axis_dir, f"axis{axis}.nii.gz")
            nib.save(nib.Nifti1Image(denoised_back, affine if affine is not None else np.eye(4)),
                     out_path)
            print(f"  TTA axis={axis} done → {out_path}")
        else:
            print(f"  TTA axis={axis} done")
    stack = np.stack(per_axis, axis=0)
    if aggregation == "median":
        return np.median(stack, axis=0)
    if aggregation == "mean":
        return stack.mean(axis=0)
    raise ValueError(f"Unknown aggregation: {aggregation}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def denoise_3d(volume, args, device, affine=None):
    # Ensure C-contiguous: nibabel hands back F-contig arrays, on which
    # np.take is ~600× slower (turns N2V2DatasetMulti into a tar pit).
    volume = np.ascontiguousarray(volume)
    vmin, vmax = volume.min(), volume.max()
    norm = np.ascontiguousarray((volume - vmin) / (vmax - vmin + 1e-8))
    body = np.ascontiguousarray(compute_body_mask(norm, low_pct=args.body_pct))
    print(f"  body voxels: {body.mean()*100:.1f}%")

    model = N2V2UNet25D(in_ch=3, out_ch=1, base=32).to(device)
    print(f"  Model params: {sum(p.numel() for p in model.parameters()):,}")
    model = train(model, norm, body, args, device)

    den_norm = infer_tta(
        model, norm, device, patch=args.patch_size, overlap=0.5,
        aggregation=args.tta_aggregation,
        per_axis_dir=args.per_axis_dir,
        affine=affine,
    )
    return den_norm * (vmax - vmin) + vmin


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--input", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--epochs", type=int, default=50)
    p.add_argument("--patch_size", type=int, default=64)
    p.add_argument("--batch_size", type=int, default=64)
    p.add_argument("--steps_per_epoch", type=int, default=200)
    p.add_argument("--lr", type=float, default=4e-4)
    p.add_argument("--body_pct", type=float, default=10.0,
                   help="Percentile of nonzero values to use as body-vs-air threshold.")
    p.add_argument("--tta_aggregation", choices=("mean", "median"), default="mean",
                   help="How to combine per-axis TTA predictions.")
    p.add_argument("--per_axis_dir", default=None,
                   help="If set, save each TTA axis's denoised volume here as axis{0,1,2}.nii.gz")
    p.add_argument("--device", default=None)
    args = p.parse_args()

    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    print(f"Device: {device}")

    print(f"Loading {args.input} ...")
    raw, affine = load_volume(args.input)

    if raw.ndim == 4:
        n_frames = raw.shape[-1]
        print(f"4D volume {raw.shape} — denoising {n_frames} frames independently")
        frames_out = []
        for i in range(n_frames):
            print(f"\n--- Frame {i+1}/{n_frames} ---")
            vol = raw[..., i]
            print(f"  shape={vol.shape}  range=[{vol.min():.2f},{vol.max():.2f}]")
            frames_out.append(denoise_3d(vol, args, device, affine=affine))
        denoised = np.stack(frames_out, axis=-1)
        save_volume(denoised, affine, args.output, support_mask=(raw == 0))
        print(f"\nSaved → {args.output}")
        return

    print(f"shape={raw.shape}  range=[{raw.min():.2f},{raw.max():.2f}]")
    denoised = denoise_3d(raw, args, device)
    save_volume(denoised, affine, args.output, support_mask=(raw == 0))
    print(f"Saved → {args.output}")


if __name__ == "__main__":
    main()
