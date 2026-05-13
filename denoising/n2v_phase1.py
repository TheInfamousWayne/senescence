#!/usr/bin/env python3
"""
Phase 1 N2V2 self-supervised denoiser.

Improvements over n2v_denoise.py (a.k.a. Phase 0):
  - 2.5D input: 3 adjacent axial slices stacked as channels (predict the center).
  - GroupNorm instead of BatchNorm (more stable for small batches, less blur).
  - Loss: L1 + 0.1*SSIM + 0.05*grad-magnitude (favors sharpness over MSE blur).
  - Hann-windowed tile averaging at inference (no weight discontinuity at seams).
  - FOV-edge mask: pixels where the input volume is exactly zero are excluded
    from the loss and zeroed in the output (kills the boundary-bias stripe).

Self-supervision unchanged: N2V2-style median blind-spot masking on the centre
slice; the 3-channel input keeps adjacent slices intact (no leakage of the
masked pixel value via the centre channel).
"""

import argparse
import math
import os
import random

import nibabel as nib
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader


# ---------------------------------------------------------------------------
# I/O
# ---------------------------------------------------------------------------

def load_volume(path):
    img = nib.load(path)
    data = np.asarray(img.dataobj, dtype=np.float32)
    return data, img.affine


def save_volume(vol, affine, path, support_mask=None, clip_min=0.0):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    if affine is None:
        affine = np.eye(4)
    out = vol.astype(np.float32)
    if clip_min is not None:
        np.clip(out, clip_min, None, out=out)
    if support_mask is not None:
        out[support_mask] = 0.0
    nib.save(nib.Nifti1Image(out, affine), path)


# ---------------------------------------------------------------------------
# Network
# ---------------------------------------------------------------------------

def gn(c):
    """GroupNorm with up to 8 groups, gracefully degrading for small c."""
    g = 1
    for k in (8, 4, 2, 1):
        if c % k == 0:
            g = k
            break
    return nn.GroupNorm(g, c)


class MaxBlurPool2d(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.maxpool = nn.MaxPool2d(2, 2)
        kernel = torch.tensor([[1, 2, 1], [2, 4, 2], [1, 2, 1]], dtype=torch.float32) / 16.0
        self.register_buffer("k", kernel.view(1, 1, 3, 3).repeat(channels, 1, 1, 1))
        self.c = channels

    def forward(self, x):
        x = self.maxpool(x)
        return F.conv2d(x, self.k, padding=1, groups=self.c)


class ConvBlock(nn.Module):
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 3, padding=1, bias=False),
            gn(out_ch), nn.SiLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, 3, padding=1, bias=False),
            gn(out_ch), nn.SiLU(inplace=True),
        )

    def forward(self, x): return self.block(x)


class N2V2UNet25D(nn.Module):
    """N2V2 U-Net taking 3 stacked slices, predicting the centre slice.
    No first-level skip (prevents identity shortcut to the masked pixel)."""

    def __init__(self, in_ch=3, out_ch=1, base=32):
        super().__init__()
        b = base
        self.enc1 = ConvBlock(in_ch, b)
        self.down1 = MaxBlurPool2d(b)
        self.enc2 = ConvBlock(b, b * 2);   self.down2 = MaxBlurPool2d(b * 2)
        self.enc3 = ConvBlock(b * 2, b * 4); self.down3 = MaxBlurPool2d(b * 4)
        self.enc4 = ConvBlock(b * 4, b * 8); self.down4 = MaxBlurPool2d(b * 8)
        self.bottleneck = ConvBlock(b * 8, b * 16)
        self.up4 = nn.ConvTranspose2d(b * 16, b * 8, 2, stride=2)
        self.dec4 = ConvBlock(b * 16, b * 8)
        self.up3 = nn.ConvTranspose2d(b * 8, b * 4, 2, stride=2)
        self.dec3 = ConvBlock(b * 8, b * 4)
        self.up2 = nn.ConvTranspose2d(b * 4, b * 2, 2, stride=2)
        self.dec2 = ConvBlock(b * 4, b * 2)
        self.up1 = nn.ConvTranspose2d(b * 2, b, 2, stride=2)
        self.dec1 = ConvBlock(b, b)  # NO skip from enc1
        self.out_conv = nn.Conv2d(b, out_ch, 1)

    def forward(self, x):
        e1 = self.enc1(x)
        e2 = self.enc2(self.down1(e1))
        e3 = self.enc3(self.down2(e2))
        e4 = self.enc4(self.down3(e3))
        bn = self.bottleneck(self.down4(e4))
        d4 = self.dec4(torch.cat([self.up4(bn), e4], 1))
        d3 = self.dec3(torch.cat([self.up3(d4), e3], 1))
        d2 = self.dec2(torch.cat([self.up2(d3), e2], 1))
        d1 = self.dec1(self.up1(d2))
        return self.out_conv(d1)


# ---------------------------------------------------------------------------
# Loss components
# ---------------------------------------------------------------------------

def _gaussian_window(window_size, sigma, device):
    coords = torch.arange(window_size, device=device, dtype=torch.float32) - window_size // 2
    g = torch.exp(-(coords ** 2) / (2 * sigma ** 2))
    g = g / g.sum()
    win = g.unsqueeze(0) * g.unsqueeze(1)  # (W,W)
    return win.unsqueeze(0).unsqueeze(0)   # (1,1,W,W)


def ssim_loss(pred, target, mask=None, window_size=11, sigma=1.5):
    """1 - mean(SSIM map) over masked pixels (or all if mask is None).
    pred, target: (B,1,H,W), values nominally in [0,1] (we normalise inputs)."""
    win = _gaussian_window(window_size, sigma, pred.device)
    pad = window_size // 2

    mu_p = F.conv2d(pred,   win, padding=pad)
    mu_t = F.conv2d(target, win, padding=pad)
    mu_pp = mu_p * mu_p
    mu_tt = mu_t * mu_t
    mu_pt = mu_p * mu_t
    sig_pp = F.conv2d(pred * pred,     win, padding=pad) - mu_pp
    sig_tt = F.conv2d(target * target, win, padding=pad) - mu_tt
    sig_pt = F.conv2d(pred * target,   win, padding=pad) - mu_pt
    C1, C2 = 0.01 ** 2, 0.03 ** 2
    ssim_map = ((2 * mu_pt + C1) * (2 * sig_pt + C2)) / ((mu_pp + mu_tt + C1) * (sig_pp + sig_tt + C2))
    if mask is not None:
        denom = mask.sum().clamp_min(1e-8)
        return 1.0 - (ssim_map * mask).sum() / denom
    return 1.0 - ssim_map.mean()


def grad_l1(pred, target, mask=None):
    """L1 on horizontal+vertical finite differences. Encourages edges to align."""
    dp_x = pred[..., :, 1:] - pred[..., :, :-1]
    dt_x = target[..., :, 1:] - target[..., :, :-1]
    dp_y = pred[..., 1:, :] - pred[..., :-1, :]
    dt_y = target[..., 1:, :] - target[..., :-1, :]
    if mask is None:
        return (dp_x - dt_x).abs().mean() + (dp_y - dt_y).abs().mean()
    mx = mask[..., :, 1:] * mask[..., :, :-1]
    my = mask[..., 1:, :] * mask[..., :-1, :]
    lx = ((dp_x - dt_x).abs() * mx).sum() / mx.sum().clamp_min(1e-8)
    ly = ((dp_y - dt_y).abs() * my).sum() / my.sum().clamp_min(1e-8)
    return lx + ly


# ---------------------------------------------------------------------------
# 2.5D dataset with median masking on centre slice
# ---------------------------------------------------------------------------

class N2V2Dataset25D(Dataset):
    def __init__(self, volume, patch=64, steps=200, batch=64, mask_frac=0.02, r=5):
        # volume: 3D (Nz, H, W), normalised to ~[0,1]
        self.v = volume
        self.patch = patch
        self.n = steps * batch
        self.mask_frac = mask_frac
        self.r = r
        self.Nz, self.H, self.W = volume.shape
        # FOV mask (positions that are exactly zero in input → exclude from loss)
        self.fov_mask = (volume != 0).astype(np.float32)

    def __len__(self):
        return self.n

    def _three_slice(self, z):
        zm = max(0, z - 1)
        zp = min(self.Nz - 1, z + 1)
        return np.stack([self.v[zm], self.v[z], self.v[zp]], axis=0)  # (3,H,W)

    def __getitem__(self, idx):
        z = random.randint(0, self.Nz - 1)
        sl3 = self._three_slice(z)            # (3,H,W)
        fov = self.fov_mask[z]                # (H,W)

        top = random.randint(0, self.H - self.patch)
        left = random.randint(0, self.W - self.patch)
        patch3 = sl3[:, top:top + self.patch, left:left + self.patch].copy()
        patch_fov = fov[top:top + self.patch, left:left + self.patch].copy()
        H, W = self.patch, self.patch

        n_masked = max(1, int(self.mask_frac * H * W))
        ys = np.random.randint(0, H, n_masked)
        xs = np.random.randint(0, W, n_masked)

        mask = np.zeros((H, W), dtype=np.float32)
        target = patch3[1].copy()              # centre slice = supervision target
        noisy_centre = patch3[1].copy()
        r = self.r
        for y, x in zip(ys, xs):
            if patch_fov[y, x] == 0:           # skip masked positions outside FOV
                continue
            mask[y, x] = 1.0
            y0, y1 = max(0, y - r), min(H, y + r + 1)
            x0, x1 = max(0, x - r), min(W, x + r + 1)
            neighbors = patch3[1, y0:y1, x0:x1].flatten().tolist()
            cidx = (y - y0) * (x1 - x0) + (x - x0)
            if 0 <= cidx < len(neighbors):
                neighbors.pop(cidx)
            if not neighbors:
                neighbors = [patch3[1, y, x]]
            noisy_centre[y, x] = float(np.median(neighbors))
        patch3[1] = noisy_centre

        return (torch.from_numpy(patch3),                     # (3,H,W)
                torch.from_numpy(target).unsqueeze(0),        # (1,H,W)
                torch.from_numpy(mask).unsqueeze(0),          # (1,H,W)
                torch.from_numpy(patch_fov).unsqueeze(0))     # (1,H,W)


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------

def train(model, volume, args, device):
    ds = N2V2Dataset25D(volume, patch=args.patch_size, steps=args.steps_per_epoch,
                        batch=args.batch_size, mask_frac=0.02)
    loader = DataLoader(ds, batch_size=args.batch_size, shuffle=True,
                        num_workers=2, pin_memory=(device.type == "cuda"))
    opt = optim.Adam(model.parameters(), lr=args.lr)
    sched = optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)
    w_l1, w_ssim, w_grad = 1.0, 0.1, 0.05

    for epoch in range(args.epochs):
        model.train()
        running = 0.0
        nb = 0
        for inp, tgt, msk, fov in loader:
            inp, tgt, msk, fov = inp.to(device), tgt.to(device), msk.to(device), fov.to(device)
            pred = model(inp)
            # masked-pixel L1 (the N2V2 self-supervision signal)
            l1_masked = ((pred - tgt).abs() * msk).sum() / msk.sum().clamp_min(1e-8)
            # SSIM and gradient loss on FOV (non-masked-pixel contribution stabilises sharpness)
            l_ssim = ssim_loss(pred, tgt, fov)
            l_grad = grad_l1(pred, tgt, fov)
            loss = w_l1 * l1_masked + w_ssim * l_ssim + w_grad * l_grad

            opt.zero_grad()
            loss.backward()
            opt.step()
            running += loss.item()
            nb += 1
        sched.step()
        print(f"Epoch [{epoch+1}/{args.epochs}]  loss={running/max(nb,1):.5f}  lr={sched.get_last_lr()[0]:.2e}")
    return model


# ---------------------------------------------------------------------------
# Hann-windowed 2.5D inference
# ---------------------------------------------------------------------------

def _hann2d(p):
    w = np.hanning(p + 2)[1:-1]    # avoid zeros at edges
    return (w[:, None] * w[None, :]).astype(np.float32)


def infer_volume25d(model, volume, device, patch=64, overlap=0.5):
    """Tiled 2D inference on each axial slice, with 3-slice channel context
    and Hann-windowed averaging at tile edges."""
    model.eval()
    Nz, H, W = volume.shape
    out = np.zeros_like(volume)
    wsum = np.zeros_like(volume)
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
                    t = torch.from_numpy(p).unsqueeze(0).to(device)  # (1,3,H,W)
                    pred = model(t).squeeze().cpu().numpy()          # (H,W)
                    out[z, top:top + patch, left:left + patch]  += pred * win
                    wsum[z, top:top + patch, left:left + patch] += win
    return out / np.maximum(wsum, 1e-8)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def denoise_3d(volume, args, device):
    vmin, vmax = volume.min(), volume.max()
    norm = (volume - vmin) / (vmax - vmin + 1e-8)
    model = N2V2UNet25D(in_ch=3, out_ch=1, base=32).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"  Model params: {n_params:,}")
    model = train(model, norm, args, device)
    den = infer_volume25d(model, norm, device, patch=args.patch_size, overlap=0.5)
    return den * (vmax - vmin) + vmin


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--input", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--epochs", type=int, default=50)
    p.add_argument("--patch_size", type=int, default=64)
    p.add_argument("--batch_size", type=int, default=64)
    p.add_argument("--steps_per_epoch", type=int, default=200)
    p.add_argument("--lr", type=float, default=4e-4)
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
            frames_out.append(denoise_3d(vol, args, device))
        denoised = np.stack(frames_out, axis=-1)
        zero_mask = (raw == 0)
        save_volume(denoised, affine, args.output, support_mask=zero_mask)
        print(f"\nSaved → {args.output}")
        return

    print(f"shape={raw.shape}  range=[{raw.min():.2f},{raw.max():.2f}]")
    denoised = denoise_3d(raw, args, device)
    save_volume(denoised, affine, args.output, support_mask=(raw == 0))
    print(f"Saved → {args.output}")


if __name__ == "__main__":
    main()
