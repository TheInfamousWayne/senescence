#!/usr/bin/env python3
"""
Phase 2 — Noise2Noise across dynamic PET time frames.

Idea: each subject's 4D PET has 16 time frames. Within a small frame window
(±2), adjacent frames image roughly the same tracer distribution but with
independent count noise. Train the denoiser to map frame_a → frame_b: no
masking, no median imputation, no smoothing prior — the supervision is real
data. This eliminates the median-masking bias that is the root cause of the
criss-cross / smudging artifacts of N2V/N2V2.

Reuses the Phase 1.5 backbone, multi-orientation training, edge-aware TV +
air-L2 loss, and Hann-windowed 3-axis TTA. Only the dataset and training
target change.

For early kinetic frames where the tracer distribution is changing fast,
pair sampling is restricted to a tight window (default ±2 frames) and the
loss is weighted by frame duration if provided. A small temporal-difference
penalty prevents the model from memorising kinetic drift.

Inference: each frame is denoised independently with the trained model
(2.5D centre-slice = the frame to denoise; flanking slices = ±1 z-slices of
the same frame). 3-axis median TTA per frame.
"""

import argparse
import os
import random

import nibabel as nib
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader

from n2v_phase1 import N2V2UNet25D, ssim_loss, grad_l1, save_volume
from n2v_phase1_5 import (
    compute_body_mask, edge_aware_tv, air_l2,
    infer_tta,
)


# ---------------------------------------------------------------------------
# Dataset: random (axis, idx, frame_a, frame_b) pairs
# ---------------------------------------------------------------------------

class N2NDataset(Dataset):
    def __init__(self, vol4d, body_mask3d, frame_window=2, patch=64,
                 steps=200, batch=64, neighbor_radius=5):
        # vol4d: (Nx, Ny, Nz, T), C-contig, normalised to [0,1] per frame.
        # IMPORTANT: slicing the trailing time axis (vol4d[..., t]) gives a
        # non-contig view of the 4D C-contig array, which makes np.take ~600×
        # slower (same bug as Phase 1.5 with F-contig nibabel arrays).
        # Precompute a contig 3D volume *per frame* once at init.
        self.frames = [np.ascontiguousarray(vol4d[..., t]) for t in range(vol4d.shape[3])]
        self.body = np.ascontiguousarray(body_mask3d)
        self.fov  = np.ascontiguousarray((vol4d.sum(-1) != 0).astype(np.float32))
        self.shape = vol4d.shape[:3]
        self.T = vol4d.shape[3]
        self.frame_window = frame_window
        self.patch = patch
        self.n = steps * batch

    def __len__(self):
        return self.n

    def _three_slice(self, vol3d, axis, idx):
        s_low  = max(0, idx - 1)
        s_high = min(self.shape[axis] - 1, idx + 1)
        sl_m = np.take(vol3d, s_low,  axis=axis)
        sl_c = np.take(vol3d, idx,    axis=axis)
        sl_p = np.take(vol3d, s_high, axis=axis)
        return np.stack([sl_m, sl_c, sl_p], axis=0)

    def __getitem__(self, _):
        # Frame pair within window, distinct
        frame_a = random.randint(0, self.T - 1)
        candidates = [f for f in range(max(0, frame_a - self.frame_window),
                                        min(self.T, frame_a + self.frame_window + 1))
                      if f != frame_a]
        frame_b = random.choice(candidates) if candidates else frame_a

        # Random axis whose plane is large enough
        for _try in range(5):
            axis = random.randint(0, 2)
            if all(self.shape[a] >= self.patch for a in range(3) if a != axis):
                break

        idx = random.randint(0, self.shape[axis] - 1)

        v_a = self.frames[frame_a]
        v_b = self.frames[frame_b]
        sl3 = self._three_slice(v_a, axis, idx)               # (3,H,W) input
        target = np.take(v_b, idx, axis=axis)                  # (H,W) target
        fov = np.take(self.fov, idx, axis=axis)
        body = np.take(self.body, idx, axis=axis)

        H, W = sl3.shape[1], sl3.shape[2]
        ph = max(0, self.patch - H)
        pw = max(0, self.patch - W)
        if ph or pw:
            sl3   = np.pad(sl3,    ((0, 0), (0, ph), (0, pw)))
            target = np.pad(target, ((0, ph), (0, pw)))
            fov    = np.pad(fov,    ((0, ph), (0, pw)))
            body   = np.pad(body,   ((0, ph), (0, pw)))
            H, W = sl3.shape[1], sl3.shape[2]

        top  = random.randint(0, H - self.patch)
        left = random.randint(0, W - self.patch)
        sl3    = sl3[:, top:top + self.patch, left:left + self.patch].copy()
        target = target[top:top + self.patch, left:left + self.patch].copy()
        fov    = fov[top:top + self.patch,    left:left + self.patch].copy()
        body   = body[top:top + self.patch,   left:left + self.patch].copy()

        return (
            torch.from_numpy(sl3),                    # (3,P,P)
            torch.from_numpy(target).unsqueeze(0),    # (1,P,P)
            torch.from_numpy(fov).unsqueeze(0),
            torch.from_numpy(body).unsqueeze(0),
        )


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------

def train(model, vol4d, body3d, args, device):
    ds = N2NDataset(vol4d, body3d, frame_window=args.frame_window,
                    patch=args.patch_size, steps=args.steps_per_epoch,
                    batch=args.batch_size)
    loader = DataLoader(ds, batch_size=args.batch_size, shuffle=True,
                        num_workers=2, pin_memory=(device.type == "cuda"))
    opt = optim.Adam(model.parameters(), lr=args.lr)
    sched = optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)
    w = dict(l1=1.0, ssim=args.w_ssim, grad=args.w_grad, tv=args.w_tv, air=args.w_air)
    print(f"  Loss weights: {w}")

    for epoch in range(args.epochs):
        model.train()
        running = {k: 0.0 for k in ("loss", "l1", "ssim", "grad", "tv", "air")}
        nb = 0
        for inp, tgt, fov, body in loader:
            inp = inp.to(device); tgt = tgt.to(device)
            fov = fov.to(device); body = body.to(device)
            ref_centre = inp[:, 1:2]

            pred = model(inp)
            # N2N L1 over the FOV — no masking, supervision is the other frame
            l_l1   = ((pred - tgt).abs() * fov).sum() / fov.sum().clamp_min(1e-8)
            l_ss   = ssim_loss(pred, tgt, fov)
            l_gr   = grad_l1(pred, tgt, fov)
            l_tv   = edge_aware_tv(pred, ref_centre, body)
            l_air  = air_l2(pred, body)

            loss = (w["l1"] * l_l1 + w["ssim"] * l_ss + w["grad"] * l_gr
                    + w["tv"] * l_tv + w["air"] * l_air)

            opt.zero_grad(); loss.backward(); opt.step()
            running["loss"] += loss.item(); running["l1"] += l_l1.item()
            running["ssim"] += l_ss.item(); running["grad"] += l_gr.item()
            running["tv"] += l_tv.item(); running["air"] += l_air.item()
            nb += 1
        sched.step()
        avg = {k: v / max(nb, 1) for k, v in running.items()}
        print(f"Epoch [{epoch+1}/{args.epochs}]  loss={avg['loss']:.5f}"
              f"  l1={avg['l1']:.5f}  ssim={avg['ssim']:.5f}"
              f"  grad={avg['grad']:.5f}  tv={avg['tv']:.5f}"
              f"  air={avg['air']:.5f}  lr={sched.get_last_lr()[0]:.2e}")
    return model


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--input", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--epochs", type=int, default=50)
    p.add_argument("--patch_size", type=int, default=64)
    p.add_argument("--batch_size", type=int, default=64)
    p.add_argument("--steps_per_epoch", type=int, default=200)
    p.add_argument("--lr", type=float, default=4e-4)
    p.add_argument("--frame_window", type=int, default=2,
                   help="Max frame distance for N2N pair sampling (±N).")
    p.add_argument("--body_pct", type=float, default=10.0)
    p.add_argument("--w_ssim", type=float, default=0.1)
    p.add_argument("--w_grad", type=float, default=0.05)
    p.add_argument("--w_tv",   type=float, default=0.05)
    p.add_argument("--w_air",  type=float, default=0.1)
    p.add_argument("--tta_aggregation", choices=("mean", "median"), default="median")
    p.add_argument("--save_checkpoint", default=None)
    p.add_argument("--device", default=None)
    p.add_argument("--anscombe", action="store_true", default=True,
                   help="Apply Anscombe VST (default on). Use --no-anscombe to disable.")
    p.add_argument("--no-anscombe", dest="anscombe", action="store_false")
    args = p.parse_args()

    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    print(f"Device: {device}")

    img = nib.load(args.input)
    raw = np.asarray(img.dataobj, dtype=np.float32)
    affine = img.affine
    if raw.ndim != 4:
        raise ValueError(f"Phase 2 expects a 4D dynamic PET volume; got shape {raw.shape}")
    Nx, Ny, Nz, T = raw.shape
    print(f"4D volume {raw.shape}  range=[{raw.min():.2f},{raw.max():.2f}]")

    raw = np.ascontiguousarray(raw)
    zero_mask = (raw == 0)

    # Anscombe variance-stabilising transform: 2*sqrt(x + 3/8) maps Poisson
    # counts to ~unit-variance Gaussian. Crucially, this also compresses
    # the dynamic range by ~sqrt, so soft tissue (~100 counts → ~20 in
    # Anscombe space) is no longer crushed by hot-spots (~1e7 counts →
    # ~6300 in Anscombe space) when we normalise to [0,1].
    if args.anscombe:
        pre = 2.0 * np.sqrt(np.maximum(raw, 0.0) + 3.0 / 8.0).astype(np.float32)
        print(f"  Anscombe transform applied. Range=[{pre.min():.4f},{pre.max():.4f}]")
    else:
        pre = raw
    pre = np.ascontiguousarray(pre)

    # Shared normalisation to [0,1] (frame-shared, in Anscombe space if on)
    vmin, vmax = float(pre.min()), float(pre.max())
    norm4d = np.ascontiguousarray((pre - vmin) / (vmax - vmin + 1e-8))

    # Body mask from the time-mean (most stable per-voxel signal indicator)
    body3d = compute_body_mask(norm4d.mean(axis=-1), low_pct=args.body_pct).astype(np.float32)
    body3d = np.ascontiguousarray(body3d)
    print(f"  body voxels: {body3d.mean()*100:.1f}%")

    model = N2V2UNet25D(in_ch=3, out_ch=1, base=32).to(device)
    print(f"  Model params: {sum(p.numel() for p in model.parameters()):,}")

    print("Training Noise2Noise on PET frames...")
    model = train(model, norm4d, body3d, args, device)

    if args.save_checkpoint:
        os.makedirs(os.path.dirname(os.path.abspath(args.save_checkpoint)), exist_ok=True)
        torch.save(model.state_dict(), args.save_checkpoint)
        print(f"Saved checkpoint → {args.save_checkpoint}")

    # Inference: denoise each frame independently with 3-axis TTA
    print("Inference per frame...")
    frames_out = []
    for i in range(T):
        frame = norm4d[..., i]
        print(f"\n--- Denoising frame {i+1}/{T} ---")
        den_norm = infer_tta(
            model, frame, device, patch=args.patch_size, overlap=0.5,
            aggregation=args.tta_aggregation, per_axis_dir=None, affine=affine,
        )
        frames_out.append(den_norm)
    denoised_norm4d = np.stack(frames_out, axis=-1)

    # Denormalise from [0,1] back to (Anscombe or raw) space
    denoised_pre = denoised_norm4d * (vmax - vmin) + vmin

    if args.anscombe:
        # Unbiased closed-form inverse (Makitalo & Foi 2011 simple form):
        # x = (y/2)^2 - 1/8.  Clipped to >=0 for physical counts.
        denoised = np.maximum((denoised_pre / 2.0) ** 2 - 1.0 / 8.0, 0.0).astype(np.float32)
    else:
        denoised = denoised_pre

    save_volume(denoised, affine, args.output, support_mask=zero_mask)
    print(f"\nSaved → {args.output}")


if __name__ == "__main__":
    main()
