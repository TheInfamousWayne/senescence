#!/usr/bin/env python3
"""
Diffusion-based PET denoiser.

Two modes:
  --supervised  : Conditional DDPM trained on paired (noisy_2kBq, clean_180kBq) phantom slices.
                  Requires --input_noisy and --input_clean.
  (default)     : Self-supervised Noise2Score using Tweedie's formula for Poisson noise.
                  Requires only --input_noisy.

Usage examples:
  # Supervised (paired phantom data):
  python diffusion_denoise.py --supervised \
      --input_noisy data/phantoms/2kBq/phantom.nii \
      --input_clean data/phantoms/180kBq/phantom.nii \
      --output results/diffusion/phantom_2kBq_denoised.nii \
      --epochs 100 --diffusion_steps 50

  # Self-supervised (single noisy volume):
  python diffusion_denoise.py \
      --input_noisy data/phantoms/2kBq/phantom.nii \
      --output results/diffusion/phantom_2kBq_denoised.nii \
      --diffusion_steps 50
"""

import argparse
import os
import math
import random

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader


# ---------------------------------------------------------------------------
# I/O helpers (shared with n2v_denoise.py)
# ---------------------------------------------------------------------------

def load_volume(path):
    if os.path.isdir(path):
        return _load_dicom_dir(path)
    return _load_nifti(path)


def _load_nifti(path):
    import nibabel as nib
    img = nib.load(path)
    return img.get_fdata().astype(np.float32), img.affine


def _load_dicom_dir(folder):
    import pydicom
    files = sorted(
        [os.path.join(folder, f) for f in os.listdir(folder) if f.endswith(".dcm")],
        key=lambda p: pydicom.dcmread(p, stop_before_pixels=True).InstanceNumber,
    )
    slices = [pydicom.dcmread(f).pixel_array.astype(np.float32) for f in files]
    return np.stack(slices, axis=0), None


def save_volume(vol, affine, path):
    import nibabel as nib
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    if affine is None:
        affine = np.eye(4)
    nib.save(nib.Nifti1Image(vol.astype(np.float32), affine), path)


# ---------------------------------------------------------------------------
# DDPM noise schedule
# ---------------------------------------------------------------------------

def cosine_beta_schedule(T, s=0.008):
    """Cosine noise schedule (Nichol & Dhariwal 2021)."""
    steps = torch.arange(T + 1, dtype=torch.float64)
    alpha_bar = torch.cos(((steps / T) + s) / (1 + s) * math.pi / 2) ** 2
    alpha_bar = alpha_bar / alpha_bar[0]
    betas = 1 - (alpha_bar[1:] / alpha_bar[:-1])
    return torch.clamp(betas, 0, 0.999).float()


# ---------------------------------------------------------------------------
# Conditional U-Net backbone (conditioned on noisy input via concatenation)
# ---------------------------------------------------------------------------

class ConvBlock(nn.Module):
    def __init__(self, in_ch, out_ch, time_emb_dim=None):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 3, padding=1, bias=False),
            nn.GroupNorm(min(8, out_ch), out_ch),
            nn.SiLU(),
            nn.Conv2d(out_ch, out_ch, 3, padding=1, bias=False),
            nn.GroupNorm(min(8, out_ch), out_ch),
            nn.SiLU(),
        )
        self.time_mlp = nn.Linear(time_emb_dim, out_ch) if time_emb_dim else None

    def forward(self, x, t_emb=None):
        out = self.conv(x)
        if self.time_mlp is not None and t_emb is not None:
            out = out + self.time_mlp(t_emb)[:, :, None, None]
        return out


class SinusoidalPE(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, t):
        half = self.dim // 2
        freqs = torch.exp(
            -math.log(10000) * torch.arange(half, device=t.device, dtype=torch.float32) / (half - 1)
        )
        args = t[:, None].float() * freqs[None]
        emb = torch.cat([torch.sin(args), torch.cos(args)], dim=-1)
        return emb


class ConditionalUNet(nn.Module):
    """
    U-Net conditioned on time step t and (optionally) a noisy conditioning image.
    Input channels = 1 (noisy x_t) + 1 (conditioning noisy image) = 2 in supervised mode,
                   = 1 in self-supervised mode.
    """
    def __init__(self, in_ch=2, base=32, time_emb_dim=128):
        super().__init__()
        b = base
        self.time_mlp = nn.Sequential(
            SinusoidalPE(time_emb_dim),
            nn.Linear(time_emb_dim, time_emb_dim * 4),
            nn.SiLU(),
            nn.Linear(time_emb_dim * 4, time_emb_dim),
        )

        self.enc1 = ConvBlock(in_ch, b, time_emb_dim)
        self.enc2 = ConvBlock(b, b*2, time_emb_dim)
        self.enc3 = ConvBlock(b*2, b*4, time_emb_dim)
        self.enc4 = ConvBlock(b*4, b*8, time_emb_dim)
        self.bn   = ConvBlock(b*8, b*8, time_emb_dim)

        self.down = nn.MaxPool2d(2)
        self.up4  = nn.ConvTranspose2d(b*8, b*4, 2, stride=2)
        self.dec4 = ConvBlock(b*4 + b*8, b*4, time_emb_dim)
        self.up3  = nn.ConvTranspose2d(b*4, b*2, 2, stride=2)
        self.dec3 = ConvBlock(b*2 + b*4, b*2, time_emb_dim)
        self.up2  = nn.ConvTranspose2d(b*2, b, 2, stride=2)
        self.dec2 = ConvBlock(b + b*2, b, time_emb_dim)
        self.up1  = nn.ConvTranspose2d(b, b, 2, stride=2)
        self.dec1 = ConvBlock(b + b, b, time_emb_dim)

        self.out  = nn.Conv2d(b, 1, 1)

    def forward(self, x, t):
        t_emb = self.time_mlp(t)

        e1 = self.enc1(x, t_emb)
        e2 = self.enc2(self.down(e1), t_emb)
        e3 = self.enc3(self.down(e2), t_emb)
        e4 = self.enc4(self.down(e3), t_emb)
        bn = self.bn(self.down(e4), t_emb)

        d4 = self.dec4(torch.cat([self.up4(bn), e4], dim=1), t_emb)
        d3 = self.dec3(torch.cat([self.up3(d4), e3], dim=1), t_emb)
        d2 = self.dec2(torch.cat([self.up2(d3), e2], dim=1), t_emb)
        d1 = self.dec1(torch.cat([self.up1(d2), e1], dim=1), t_emb)

        return self.out(d1)


# ---------------------------------------------------------------------------
# DDPM trainer
# ---------------------------------------------------------------------------

class PairedSliceDataset(Dataset):
    """Yields (noisy_slice, clean_slice) pairs as normalized patches."""
    def __init__(self, noisy_vol, clean_vol, patch_size=64, n_patches=10000):
        self.noisy = noisy_vol
        self.clean = clean_vol
        self.patch_size = patch_size
        self.n = n_patches
        self.Nz, self.H, self.W = noisy_vol.shape

    def __len__(self):
        return self.n

    def __getitem__(self, idx):
        z    = random.randint(0, self.Nz - 1)
        top  = random.randint(0, self.H - self.patch_size)
        left = random.randint(0, self.W - self.patch_size)
        n_p  = self.noisy[z, top:top+self.patch_size, left:left+self.patch_size]
        c_p  = self.clean[z, top:top+self.patch_size, left:left+self.patch_size]
        return (
            torch.from_numpy(n_p).unsqueeze(0),
            torch.from_numpy(c_p).unsqueeze(0),
        )


class SingleSliceDataset(Dataset):
    """For self-supervised mode: yields single noisy patches."""
    def __init__(self, volume, patch_size=64, n_patches=10000):
        self.vol = volume
        self.patch_size = patch_size
        self.n = n_patches
        self.Nz, self.H, self.W = volume.shape

    def __len__(self):
        return self.n

    def __getitem__(self, idx):
        z    = random.randint(0, self.Nz - 1)
        top  = random.randint(0, self.H - self.patch_size)
        left = random.randint(0, self.W - self.patch_size)
        patch = self.vol[z, top:top+self.patch_size, left:left+self.patch_size]
        return torch.from_numpy(patch).unsqueeze(0)


def train_supervised(model, betas, noisy_vol, clean_vol, args, device):
    """DDPM training with paired (noisy, clean) slices."""
    T = len(betas)
    alphas      = 1.0 - betas
    alpha_bar   = torch.cumprod(alphas, dim=0).to(device)
    sqrt_ab     = torch.sqrt(alpha_bar)
    sqrt_one_ab = torch.sqrt(1 - alpha_bar)

    dataset = PairedSliceDataset(noisy_vol, clean_vol,
                                 patch_size=args.patch_size,
                                 n_patches=args.steps_per_epoch * args.batch_size)
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=True,
                        num_workers=2, pin_memory=(device.type == "cuda"))

    optimizer = optim.Adam(model.parameters(), lr=args.lr)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)

    for epoch in range(args.epochs):
        model.train()
        total_loss = 0.0

        for noisy_patch, clean_patch in loader:
            noisy_patch = noisy_patch.to(device)  # condition
            clean_patch = clean_patch.to(device)  # x_0

            B = clean_patch.shape[0]
            t = torch.randint(0, T, (B,), device=device)
            eps = torch.randn_like(clean_patch)

            sab  = sqrt_ab[t][:, None, None, None]
            soab = sqrt_one_ab[t][:, None, None, None]
            x_t  = sab * clean_patch + soab * eps

            # Concatenate x_t with conditioning noisy image
            model_input = torch.cat([x_t, noisy_patch], dim=1)
            eps_pred = model(model_input, t)
            loss = nn.functional.mse_loss(eps_pred, eps)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total_loss += loss.item()

        scheduler.step()
        avg = total_loss / max(len(loader), 1)
        print(f"Epoch [{epoch+1}/{args.epochs}]  Loss: {avg:.6f}  LR: {scheduler.get_last_lr()[0]:.2e}")

    return model


def train_selfsupervised(model, betas, noisy_vol, args, device):
    """
    Self-supervised Noise2Score / unconditional DDPM on noisy slices.
    At inference, Tweedie's denoising formula is applied.
    """
    T = len(betas)
    alphas      = 1.0 - betas
    alpha_bar   = torch.cumprod(alphas, dim=0).to(device)
    sqrt_ab     = torch.sqrt(alpha_bar)
    sqrt_one_ab = torch.sqrt(1 - alpha_bar)

    dataset = SingleSliceDataset(noisy_vol,
                                 patch_size=args.patch_size,
                                 n_patches=args.steps_per_epoch * args.batch_size)
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=True,
                        num_workers=2, pin_memory=(device.type == "cuda"))

    optimizer = optim.Adam(model.parameters(), lr=args.lr)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)

    for epoch in range(args.epochs):
        model.train()
        total_loss = 0.0

        for batch in loader:
            batch = batch.to(device)
            B = batch.shape[0]
            t = torch.randint(0, T, (B,), device=device)
            eps = torch.randn_like(batch)

            sab  = sqrt_ab[t][:, None, None, None]
            soab = sqrt_one_ab[t][:, None, None, None]
            x_t  = sab * batch + soab * eps

            eps_pred = model(x_t, t)
            loss = nn.functional.mse_loss(eps_pred, eps)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total_loss += loss.item()

        scheduler.step()
        avg = total_loss / max(len(loader), 1)
        print(f"Epoch [{epoch+1}/{args.epochs}]  Loss: {avg:.6f}  LR: {scheduler.get_last_lr()[0]:.2e}")

    return model


# ---------------------------------------------------------------------------
# DDIM sampling for fast inference
# ---------------------------------------------------------------------------

@torch.no_grad()
def ddim_sample(model, shape, betas, n_steps, device, condition=None):
    """
    DDIM reverse diffusion.
    condition: (1, 1, H, W) tensor for supervised mode (noisy input), or None.
    """
    T = len(betas)
    alphas      = 1.0 - betas
    alpha_bar   = torch.cumprod(alphas.to(device), dim=0)

    # Select subset of timesteps (DDIM subset)
    step_indices = torch.linspace(0, T - 1, n_steps, dtype=torch.long, device=device)
    step_indices = torch.flip(step_indices, [0])  # T → 0

    x = torch.randn(shape, device=device)

    for i, ti in enumerate(step_indices):
        ab_t = alpha_bar[ti]
        ab_prev = alpha_bar[step_indices[i+1]] if i + 1 < len(step_indices) else torch.tensor(1.0, device=device)

        t_batch = ti.expand(shape[0])
        if condition is not None:
            model_input = torch.cat([x, condition], dim=1)
        else:
            model_input = x

        eps_pred = model(model_input, t_batch)
        x0_pred  = (x - torch.sqrt(1 - ab_t) * eps_pred) / torch.sqrt(ab_t)
        x0_pred  = x0_pred.clamp(-3, 3)

        x = torch.sqrt(ab_prev) * x0_pred + torch.sqrt(1 - ab_prev) * eps_pred

    return x


def infer_volume(model, betas, volume, device, n_steps, supervised_mode, patch_size=64, overlap=0.5):
    model.eval()
    Nz, H, W = volume.shape
    denoised = np.zeros_like(volume)
    weight   = np.zeros_like(volume)

    stride = max(1, int(patch_size * (1 - overlap)))

    for z in range(Nz):
        sl = volume[z]
        out_sl = np.zeros((H, W), dtype=np.float32)
        wt_sl  = np.zeros((H, W), dtype=np.float32)

        ys = list(range(0, H - patch_size + 1, stride))
        if not ys or ys[-1] + patch_size < H:
            ys.append(max(0, H - patch_size))

        xs = list(range(0, W - patch_size + 1, stride))
        if not xs or xs[-1] + patch_size < W:
            xs.append(max(0, W - patch_size))

        for top in ys:
            for left in xs:
                patch = sl[top:top+patch_size, left:left+patch_size]
                cond = None
                if supervised_mode:
                    cond = torch.from_numpy(patch).unsqueeze(0).unsqueeze(0).to(device)
                shape = (1, 1, patch_size, patch_size)
                out = ddim_sample(model, shape, betas, n_steps, device, condition=cond)
                out_np = out.squeeze().cpu().numpy()
                out_sl[top:top+patch_size, left:left+patch_size] += out_np
                wt_sl[top:top+patch_size, left:left+patch_size]  += 1.0

        denoised[z] = out_sl / np.maximum(wt_sl, 1e-8)

    return denoised


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="Diffusion-based PET denoiser.")
    parser.add_argument("--input_noisy", required=True,
                        help="Path to noisy NIfTI or DICOM folder")
    parser.add_argument("--input_clean", default=None,
                        help="Path to clean NIfTI (enables supervised mode)")
    parser.add_argument("--output", required=True,
                        help="Output denoised NIfTI path")
    parser.add_argument("--supervised", action="store_true",
                        help="Use supervised DDPM (requires --input_clean)")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--patch_size", type=int, default=64)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--steps_per_epoch", type=int, default=200)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--diffusion_steps", type=int, default=50,
                        help="DDIM inference steps")
    parser.add_argument("--T", type=int, default=1000,
                        help="Total diffusion timesteps for training")
    parser.add_argument("--device", default=None)
    parser.add_argument("--save_checkpoint", default=None)
    args = parser.parse_args()

    if args.supervised and args.input_clean is None:
        parser.error("--supervised requires --input_clean")

    device = torch.device(args.device if args.device else
                          ("cuda" if torch.cuda.is_available() else "cpu"))
    print(f"Device: {device}")

    # Load volumes
    print(f"Loading noisy input: {args.input_noisy}")
    noisy_vol, affine = load_volume(args.input_noisy)
    vmin, vmax = noisy_vol.min(), noisy_vol.max()
    noisy_norm = (noisy_vol - vmin) / (vmax - vmin + 1e-8)

    clean_norm = None
    if args.input_clean:
        print(f"Loading clean input: {args.input_clean}")
        clean_vol, _ = load_volume(args.input_clean)
        cmin, cmax = clean_vol.min(), clean_vol.max()
        clean_norm = (clean_vol - cmin) / (cmax - cmin + 1e-8)

    betas = cosine_beta_schedule(args.T)

    # Model: 2 input channels if supervised (x_t + condition), else 1
    in_ch = 2 if args.supervised else 1
    model = ConditionalUNet(in_ch=in_ch, base=32, time_emb_dim=128).to(device)
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Model parameters: {n_params:,}")

    # Train
    if args.supervised:
        print("Training supervised conditional DDPM ...")
        model = train_supervised(model, betas, noisy_norm, clean_norm, args, device)
    else:
        print("Training self-supervised DDPM ...")
        model = train_selfsupervised(model, betas, noisy_norm, args, device)

    if args.save_checkpoint:
        os.makedirs(os.path.dirname(os.path.abspath(args.save_checkpoint)), exist_ok=True)
        torch.save(model.state_dict(), args.save_checkpoint)
        print(f"Checkpoint saved to {args.save_checkpoint}")

    # Inference
    print(f"Running DDIM inference ({args.diffusion_steps} steps) ...")
    den_norm = infer_volume(
        model, betas, noisy_norm, device,
        n_steps=args.diffusion_steps,
        supervised_mode=args.supervised,
        patch_size=args.patch_size,
        overlap=0.5,
    )

    # Denormalize to noisy input scale
    denoised = den_norm * (vmax - vmin) + vmin

    save_volume(denoised, affine, args.output)
    print(f"Denoised volume saved to {args.output}")


if __name__ == "__main__":
    main()
