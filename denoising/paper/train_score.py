#!/usr/bin/env python3
"""P1a — train the noise-conditional score network via N2N supervision.

Architecture: ScoreUNet25D (FiLM-modulated U-Net with σ-embedding).
Supervision: identical to Phase 2 (frame_a → frame_b within ± frame_window)
plus an extra Gaussian noise level σ sampled per training step from a
log-uniform distribution.

We predict the Tweedie posterior mean x̂; the score is recoverable at
inference as  s = (x̂ − x_t) / σ².

Per-subject training on the chosen 4D PET. After Phase 1 validation, the
same script will be repurposed for population pre-training (Phase 2 of
the paper plan).
"""
import argparse
import math
import os
import random
import sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import nibabel as nib
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader

from score_network import ScoreUNet25D
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from n2v_phase1 import save_volume, ssim_loss, grad_l1                    # noqa: E402
from n2v_phase1_5 import compute_body_mask, edge_aware_tv, air_l2         # noqa: E402


# ----------------------------------------------------------------------
# Dataset
# ----------------------------------------------------------------------

class N2NScoreDataset(Dataset):
    """N2N pairs + per-step sampled noise level σ.

    Each __getitem__ returns:
        x_t       = y_a + σ ε  (noisy input to the network), σ sampled log-uniform
        y_b       = N2N target frame (the supervision)
        fov, body = boolean masks (per-patch)
        σ_in      = the sampled noise level (so the network can condition on it)
    """
    def __init__(self, vol4d, body_mask3d, frame_window=2, patch=64,
                 steps=200, batch=64, sigma_min=0.005, sigma_max=0.5):
        self.frames = [np.ascontiguousarray(vol4d[..., t])
                       for t in range(vol4d.shape[3])]
        self.body = np.ascontiguousarray(body_mask3d)
        self.fov = np.ascontiguousarray((vol4d.sum(-1) != 0).astype(np.float32))
        self.shape = vol4d.shape[:3]
        self.T = vol4d.shape[3]
        self.frame_window = frame_window
        self.patch = patch
        self.n = steps * batch
        self.log_sigma_min = math.log(sigma_min)
        self.log_sigma_max = math.log(sigma_max)

    def __len__(self):
        return self.n

    def _three_slice(self, vol3d, axis, idx):
        s_low  = max(0, idx - 1)
        s_high = min(self.shape[axis] - 1, idx + 1)
        return np.stack([np.take(vol3d, s_low,  axis=axis),
                         np.take(vol3d, idx,    axis=axis),
                         np.take(vol3d, s_high, axis=axis)], axis=0)

    def __getitem__(self, _):
        frame_a = random.randint(0, self.T - 1)
        cands = [f for f in range(max(0, frame_a - self.frame_window),
                                    min(self.T, frame_a + self.frame_window + 1))
                 if f != frame_a]
        frame_b = random.choice(cands) if cands else frame_a

        for _try in range(5):
            axis = random.randint(0, 2)
            if all(self.shape[a] >= self.patch for a in range(3) if a != axis):
                break
        idx = random.randint(0, self.shape[axis] - 1)

        v_a = self.frames[frame_a]
        v_b = self.frames[frame_b]
        pet3 = self._three_slice(v_a, axis, idx)            # (3,H,W)
        target = np.take(v_b, idx, axis=axis)
        fov = np.take(self.fov, idx, axis=axis)
        body = np.take(self.body, idx, axis=axis)

        H, W = pet3.shape[1], pet3.shape[2]
        ph = max(0, self.patch - H); pw = max(0, self.patch - W)
        if ph or pw:
            pet3   = np.pad(pet3,   ((0, 0), (0, ph), (0, pw)))
            target = np.pad(target, ((0, ph), (0, pw)))
            fov    = np.pad(fov,    ((0, ph), (0, pw)))
            body   = np.pad(body,   ((0, ph), (0, pw)))
            H, W = pet3.shape[1], pet3.shape[2]

        top  = random.randint(0, H - self.patch)
        left = random.randint(0, W - self.patch)
        pet3   = pet3[:, top:top + self.patch, left:left + self.patch].copy()
        target = target[top:top + self.patch, left:left + self.patch].copy()
        fov    = fov[top:top + self.patch,    left:left + self.patch].copy()
        body   = body[top:top + self.patch,   left:left + self.patch].copy()

        # Sample noise level σ log-uniformly
        u = random.random()
        log_sigma = self.log_sigma_min + u * (self.log_sigma_max - self.log_sigma_min)
        sigma = math.exp(log_sigma)
        eps = np.random.randn(*pet3.shape).astype(np.float32)
        x_t = pet3 + sigma * eps

        # ε-prediction parameterisation: target is the noise direction on the
        # centre slice (the only one we supervise). This keeps the loss
        # scale-invariant across σ. The denoised estimate is recoverable as
        #   x̂ = x_t - σ · ε_pred   (single-slice form)
        eps_centre = (x_t[1] - target).astype(np.float32) / max(sigma, 1e-6)

        return (torch.from_numpy(x_t).float(),
                torch.from_numpy(target).unsqueeze(0).float(),
                torch.from_numpy(eps_centre).unsqueeze(0).float(),
                torch.from_numpy(fov).unsqueeze(0).float(),
                torch.from_numpy(body).unsqueeze(0).float(),
                torch.tensor(sigma, dtype=torch.float32))


# ----------------------------------------------------------------------
# Training
# ----------------------------------------------------------------------

def train(model, vol4d, body3d, args, device):
    ds = N2NScoreDataset(vol4d, body3d, frame_window=args.frame_window,
                          patch=args.patch_size, steps=args.steps_per_epoch,
                          batch=args.batch_size,
                          sigma_min=args.sigma_min, sigma_max=args.sigma_max)
    loader = DataLoader(ds, batch_size=args.batch_size, shuffle=True,
                        num_workers=2, pin_memory=(device.type == "cuda"))
    opt = optim.Adam(model.parameters(), lr=args.lr)
    sched = optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)
    # Same loss weights that made Phase 2 work — without them L1 over FOV is
    # dominated by air voxels and the network collapses to output ≈ 0.
    w = dict(l1=1.0, ssim=0.1, grad=0.05, tv=0.05, air=0.1)
    print(f"  Loss weights: {w}")

    for epoch in range(args.epochs):
        model.train()
        running = {k: 0.0 for k in ("loss", "eps_l2", "x_l1", "ssim", "grad", "tv", "air")}
        nb = 0
        for x_t, tgt, eps_tgt, fov, body, sigma in loader:
            x_t = x_t.to(device); tgt = tgt.to(device); eps_tgt = eps_tgt.to(device)
            fov = fov.to(device); body = body.to(device); sigma = sigma.to(device)
            ref_centre = x_t[:, 1:2]    # the centre slice of the noisy input

            # ε-prediction: network outputs noise direction; x̂ = x_t_centre - σ · ε_pred
            eps_pred = model(x_t, sigma)
            sigma_b = sigma.view(-1, 1, 1, 1)
            x_hat = ref_centre - sigma_b * eps_pred

            # Primary loss: ε MSE (scale-invariant across σ)
            l_eps = ((eps_pred - eps_tgt) ** 2 * fov).sum() / fov.sum().clamp_min(1e-8)
            # Body-grounded auxiliaries on the implicit x̂
            l_x_l1 = ((x_hat - tgt).abs() * fov).sum() / fov.sum().clamp_min(1e-8)
            l_ss   = ssim_loss(x_hat, tgt, fov)
            l_gr   = grad_l1(x_hat, tgt, fov)
            l_tv   = edge_aware_tv(x_hat, ref_centre, body)
            l_air  = air_l2(x_hat, body)
            loss = (l_eps + w["l1"] * l_x_l1 + w["ssim"] * l_ss + w["grad"] * l_gr
                    + w["tv"] * l_tv + w["air"] * l_air)

            opt.zero_grad(); loss.backward(); opt.step()
            running["loss"] += loss.item();      running["eps_l2"] += l_eps.item()
            running["x_l1"] += l_x_l1.item();    running["ssim"] += l_ss.item()
            running["grad"] += l_gr.item();      running["tv"] += l_tv.item()
            running["air"] += l_air.item()
            nb += 1
        sched.step()
        avg = {k: v / max(nb, 1) for k, v in running.items()}
        print(f"Epoch [{epoch+1}/{args.epochs}]  loss={avg['loss']:.5f}  "
              f"eps={avg['eps_l2']:.5f}  x_l1={avg['x_l1']:.5f}  ssim={avg['ssim']:.5f}  "
              f"grad={avg['grad']:.5f}  tv={avg['tv']:.5f}  air={avg['air']:.5f}  "
              f"lr={sched.get_last_lr()[0]:.2e}")
    return model


# ----------------------------------------------------------------------
# Inference — Tweedie denoising (unconditional, no posterior guidance yet)
# ----------------------------------------------------------------------

def tweedie_denoise(model, vol3d, device, sigma=0.005, patch=64, overlap=0.5):
    """Single-pass Tweedie denoise at noise level σ.
       Model predicts ε; we recover x̂ = x_t_centre − σ · ε_pred."""
    from n2v_phase1_5 import _infer_along_axis_zero
    class _Wrap(nn.Module):
        def __init__(self, m, s):
            super().__init__()
            self.m = m; self.s = s
        def forward(self, x):
            sig_b = torch.full((x.shape[0],), self.s, device=x.device, dtype=x.dtype)
            eps_pred = self.m(x, sig_b)
            return x[:, 1:2] - self.s * eps_pred
    wrapped = _Wrap(model, sigma).to(device)
    out = _infer_along_axis_zero(wrapped, vol3d, device, patch=patch, overlap=overlap)
    return out


# ----------------------------------------------------------------------
# Main
# ----------------------------------------------------------------------

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--input", required=True, help="4D PET nifti")
    p.add_argument("--output", required=True, help="Denoised output (σ=0 baseline)")
    p.add_argument("--epochs", type=int, default=50)
    p.add_argument("--patch_size", type=int, default=64)
    p.add_argument("--batch_size", type=int, default=64)
    p.add_argument("--steps_per_epoch", type=int, default=200)
    p.add_argument("--lr", type=float, default=4e-4)
    p.add_argument("--frame_window", type=int, default=2)
    p.add_argument("--body_pct", type=float, default=10.0)
    p.add_argument("--sigma_min", type=float, default=0.005)
    p.add_argument("--sigma_max", type=float, default=0.5)
    p.add_argument("--device", default=None)
    p.add_argument("--save_checkpoint", default=None)
    args = p.parse_args()

    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    print(f"Device: {device}")

    img = nib.load(args.input)
    raw = np.asarray(img.dataobj, dtype=np.float32)
    affine = img.affine
    assert raw.ndim == 4
    print(f"4D PET {raw.shape}  range=[{raw.min():.2f},{raw.max():.2f}]")
    raw = np.ascontiguousarray(raw)
    zero_mask = (raw == 0)
    vmin, vmax = float(raw.min()), float(raw.max())
    norm4d = np.ascontiguousarray((raw - vmin) / (vmax - vmin + 1e-8))

    body3d = compute_body_mask(norm4d.mean(axis=-1), low_pct=args.body_pct).astype(np.float32)
    body3d = np.ascontiguousarray(body3d)
    print(f"  body voxels: {body3d.mean()*100:.1f}%")

    model = ScoreUNet25D(in_ch=3, out_ch=1, base=32).to(device)
    print(f"  Model params: {sum(p.numel() for p in model.parameters()):,}")

    print("Training noise-conditional score network via N2N...")
    model = train(model, norm4d, body3d, args, device)

    if args.save_checkpoint:
        os.makedirs(os.path.dirname(os.path.abspath(args.save_checkpoint)), exist_ok=True)
        torch.save(model.state_dict(), args.save_checkpoint)
        print(f"Saved checkpoint → {args.save_checkpoint}")

    # Sanity: σ=σ_min denoising baseline (Tweedie posterior mean of clean PET).
    # σ=0 is OOD because the network never saw it during training (log-uniform
    # in [σ_min, σ_max]). Use σ_min instead.
    print(f"Inference per frame (σ={args.sigma_min} baseline, no posterior guidance)...")
    T = raw.shape[3]
    frames_out = []
    for i in range(T):
        print(f"  frame {i+1}/{T}")
        den_norm = tweedie_denoise(model, norm4d[..., i], device,
                                    sigma=args.sigma_min, patch=args.patch_size, overlap=0.5)
        frames_out.append(den_norm)
    denoised_norm4d = np.stack(frames_out, axis=-1)
    denoised = denoised_norm4d * (vmax - vmin) + vmin
    save_volume(denoised, affine, args.output, support_mask=zero_mask)
    print(f"\nSaved → {args.output}")


if __name__ == "__main__":
    main()
