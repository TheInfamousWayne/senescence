#!/usr/bin/env python3
"""Phase 6 — Static MR denoising via Neighbor2Neighbor (Huang et al. 2021).

Static MR has no time dimension, so frame-pair N2N doesn't apply. Instead,
generate two noisy realisations of the same scene by random sub-sampling
within 2×2×2 voxel cells:
  - For each 2×2×2 cell, pick one voxel for INPUT, another (different) for TARGET.
  - Treat as Noise2Noise pair: input → target.
  - Random redraws each batch via a stochastic mask.

The trained model is then applied at full resolution (no subsampling) at
inference. 3-axis median TTA. Uses the same 2.5D N2V2UNet25D backbone.

This is a per-subject training (each MR is one volume; no temporal pairs).
50 epochs × 200 steps × batch 64 on 0.25mm MR should be ~5–10 minutes
on a 4090.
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
from n2v_phase1_5 import compute_body_mask, edge_aware_tv, air_l2, infer_tta


def neighbor_pair(vol, rng):
    """Build a Neighbor2Neighbor input/target pair from a 3D MR volume.

    Within each 2×2×2 cell, pick two different voxel indices: one for
    input, one for target. The result: two half-resolution volumes (one
    is the input, the other the noisy target).
    """
    Nx, Ny, Nz = vol.shape
    # crop to even
    Nx -= Nx % 2; Ny -= Ny % 2; Nz -= Nz % 2
    v = vol[:Nx, :Ny, :Nz]
    # reshape into (Nx/2, 2, Ny/2, 2, Nz/2, 2)
    blocks = v.reshape(Nx // 2, 2, Ny // 2, 2, Nz // 2, 2)
    # permute to (Nx/2, Ny/2, Nz/2, 2, 2, 2)
    blocks = blocks.transpose(0, 2, 4, 1, 3, 5)
    # flat 8 corners
    flat = blocks.reshape(-1, 8)
    # for each block, pick two distinct corner indices
    N = flat.shape[0]
    idx_a = rng.integers(0, 8, size=N)
    idx_b = (idx_a + rng.integers(1, 8, size=N)) % 8
    a_vals = flat[np.arange(N), idx_a]
    b_vals = flat[np.arange(N), idx_b]
    a = a_vals.reshape(Nx // 2, Ny // 2, Nz // 2)
    b = b_vals.reshape(Nx // 2, Ny // 2, Nz // 2)
    return a, b


class N2NRandomNeighborDataset(Dataset):
    """Generates random Neighbor2Neighbor input/target patches each call."""
    def __init__(self, vol3d, body3d, patch=64, steps=200, batch=64, seed=0):
        self.vol = np.ascontiguousarray(vol3d.astype(np.float32))
        self.body = np.ascontiguousarray(body3d.astype(np.float32))
        self.shape = vol3d.shape
        self.patch = patch
        self.n = steps * batch
        self.rng = np.random.default_rng(seed)

    def __len__(self):
        return self.n

    def _three_slice(self, vol3d, axis, idx):
        s_low = max(0, idx - 1); s_high = min(self.shape[axis] - 1, idx + 1)
        return np.stack([np.take(vol3d, s_low, axis=axis),
                         np.take(vol3d, idx, axis=axis),
                         np.take(vol3d, s_high, axis=axis)], axis=0)

    def __getitem__(self, _):
        # Build a fresh N2N pair every call (stochastic)
        a, b = neighbor_pair(self.vol, self.rng)  # half-resolution
        # Random axis
        for _try in range(5):
            axis = random.randint(0, 2)
            if all(a.shape[ax] >= self.patch for ax in range(3) if ax != axis):
                break
        idx = random.randint(0, a.shape[axis] - 1)
        inp3 = self._three_slice_arr(a, axis, idx)            # (3,H,W)
        target = np.take(b, idx, axis=axis)
        # body mask at half-resolution
        body_half = self.body[::2, ::2, ::2][:a.shape[0], :a.shape[1], :a.shape[2]]
        body = np.take(body_half, idx, axis=axis)

        H, W = inp3.shape[1], inp3.shape[2]
        ph = max(0, self.patch - H); pw = max(0, self.patch - W)
        if ph or pw:
            inp3 = np.pad(inp3, ((0, 0), (0, ph), (0, pw)))
            target = np.pad(target, ((0, ph), (0, pw)))
            body = np.pad(body, ((0, ph), (0, pw)))
            H, W = inp3.shape[1], inp3.shape[2]

        top = random.randint(0, H - self.patch)
        left = random.randint(0, W - self.patch)
        inp3 = inp3[:, top:top+self.patch, left:left+self.patch].copy()
        target = target[top:top+self.patch, left:left+self.patch].copy()
        body = body[top:top+self.patch, left:left+self.patch].copy()
        fov = np.ones_like(body)

        return (torch.from_numpy(inp3),
                torch.from_numpy(target).unsqueeze(0),
                torch.from_numpy(fov).unsqueeze(0),
                torch.from_numpy(body).unsqueeze(0))

    @staticmethod
    def _three_slice_arr(vol3d, axis, idx):
        n = vol3d.shape[axis]
        s_low = max(0, idx - 1); s_high = min(n - 1, idx + 1)
        return np.stack([np.take(vol3d, s_low, axis=axis),
                         np.take(vol3d, idx, axis=axis),
                         np.take(vol3d, s_high, axis=axis)], axis=0)


def train(model, vol3d, body3d, args, device):
    ds = N2NRandomNeighborDataset(vol3d, body3d, patch=args.patch_size,
                                    steps=args.steps_per_epoch, batch=args.batch_size)
    loader = DataLoader(ds, batch_size=args.batch_size, shuffle=True,
                        num_workers=2, pin_memory=(device.type == "cuda"))
    opt = optim.Adam(model.parameters(), lr=args.lr)
    sched = optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)
    w = dict(l1=1.0, ssim=0.1, grad=0.05, tv=0.03, air=0.05)
    print(f"  Loss weights: {w}")

    for epoch in range(args.epochs):
        model.train()
        running = {k: 0.0 for k in ("loss", "l1", "ssim", "grad", "tv", "air")}
        nb = 0
        for inp, tgt, fov, body in loader:
            inp = inp.to(device); tgt = tgt.to(device)
            fov = fov.to(device); body = body.to(device)
            ref = inp[:, 1:2]
            pred = model(inp)
            l_l1 = ((pred - tgt).abs() * fov).sum() / fov.sum().clamp_min(1e-8)
            l_ss = ssim_loss(pred, tgt, fov)
            l_gr = grad_l1(pred, tgt, fov)
            l_tv = edge_aware_tv(pred, ref, body)
            l_air = air_l2(pred, body)
            loss = (w["l1"]*l_l1 + w["ssim"]*l_ss + w["grad"]*l_gr
                    + w["tv"]*l_tv + w["air"]*l_air)
            opt.zero_grad(); loss.backward(); opt.step()
            running["loss"] += loss.item(); running["l1"] += l_l1.item()
            running["ssim"] += l_ss.item(); running["grad"] += l_gr.item()
            running["tv"] += l_tv.item(); running["air"] += l_air.item()
            nb += 1
        sched.step()
        avg = {k: v / max(nb, 1) for k, v in running.items()}
        print(f"Epoch [{epoch+1}/{args.epochs}]  loss={avg['loss']:.5f}  "
              f"l1={avg['l1']:.5f}  ssim={avg['ssim']:.5f}  grad={avg['grad']:.5f}  "
              f"tv={avg['tv']:.5f}  air={avg['air']:.5f}  lr={sched.get_last_lr()[0]:.2e}")
    return model


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--input", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--epochs", type=int, default=50)
    p.add_argument("--patch_size", type=int, default=64)
    p.add_argument("--batch_size", type=int, default=64)
    p.add_argument("--steps_per_epoch", type=int, default=200)
    p.add_argument("--lr", type=float, default=4e-4)
    p.add_argument("--body_pct", type=float, default=10.0)
    p.add_argument("--device", default=None)
    p.add_argument("--save_checkpoint", default=None)
    args = p.parse_args()

    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    print(f"Device: {device}")

    img = nib.load(args.input)
    raw = np.asarray(img.dataobj, dtype=np.float32)
    affine = img.affine
    assert raw.ndim == 3
    raw = np.ascontiguousarray(raw)
    zero_mask = (raw == 0)
    print(f"3D MR {raw.shape}  range=[{raw.min():.3f},{raw.max():.3f}]")

    vmin, vmax = float(raw.min()), float(raw.max())
    norm = np.ascontiguousarray((raw - vmin) / (vmax - vmin + 1e-8))

    body3d = compute_body_mask(norm, low_pct=args.body_pct).astype(np.float32)
    body3d = np.ascontiguousarray(body3d)
    print(f"  body voxels: {body3d.mean()*100:.1f}%")

    model = N2V2UNet25D(in_ch=3, out_ch=1, base=32).to(device)
    print(f"  Model params: {sum(p.numel() for p in model.parameters()):,}")

    print("Training Neighbor2Neighbor on MR...")
    model = train(model, norm, body3d, args, device)

    if args.save_checkpoint:
        os.makedirs(os.path.dirname(os.path.abspath(args.save_checkpoint)), exist_ok=True)
        torch.save(model.state_dict(), args.save_checkpoint)
        print(f"Saved checkpoint → {args.save_checkpoint}")

    print("Inference at full resolution (3-axis median TTA)...")
    den_norm = infer_tta(model, norm, device, patch=args.patch_size, overlap=0.5,
                          aggregation="median", per_axis_dir=None, affine=affine)
    denoised = den_norm * (vmax - vmin) + vmin
    save_volume(denoised, affine, args.output, support_mask=zero_mask)
    print(f"\nSaved → {args.output}")


if __name__ == "__main__":
    main()
