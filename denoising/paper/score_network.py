#!/usr/bin/env python3
"""Noise-conditional score network for self-supervised dynamic PET.

Architecture: 2.5D U-Net backbone (reused from Phase 2) augmented with
noise-level conditioning via FiLM (scale + shift on each conv stage).

The score s_θ(x_t, σ) is parameterised as the negative scaled noise
direction (variance-exploding SDE parameterisation):

    s_θ(x_t, σ) ≈ ∇_{x_t} log p(x_t) ≈ −(x_t − x̂(x_t, σ)) / σ²

where x̂ is the Tweedie posterior mean predicted by the network.

Training (P1a):
- At each step pick a frame pair (a, b) within window W.
- Sample a noise level σ from a log-uniform distribution.
- Add Gaussian noise: y_a_noisy = y_a + σ · ε
- The network predicts x̂(y_a_noisy, σ) supervised by y_b (the N2N target).
- Optionally supervise x̂ directly (denoised-image target) rather than the
  noise direction, then convert to score at inference.

This is the noise-conditional analogue of Phase 2.
"""
import math
import torch
import torch.nn as nn
import torch.nn.functional as F


def sinusoidal_embedding(sigma, dim=128):
    """Sinusoidal embedding of the noise level. sigma: (B,). Returns (B, dim)."""
    half = dim // 2
    freqs = torch.exp(-math.log(10000) * torch.arange(half, device=sigma.device) / half)
    args = sigma[:, None] * freqs[None, :]
    return torch.cat([torch.sin(args), torch.cos(args)], dim=-1)


class FiLM(nn.Module):
    """Feature-wise Linear Modulation: produces per-channel (scale, shift)
    from the sigma embedding."""
    def __init__(self, emb_dim, channels):
        super().__init__()
        self.fc = nn.Linear(emb_dim, 2 * channels)

    def forward(self, h, emb):
        scale_shift = self.fc(F.silu(emb))                 # (B, 2C)
        scale, shift = scale_shift.chunk(2, dim=-1)
        return h * (1 + scale[..., None, None]) + shift[..., None, None]


class ConvBlock(nn.Module):
    def __init__(self, in_c, out_c, emb_dim=128, groups=8):
        super().__init__()
        self.conv1 = nn.Conv2d(in_c, out_c, 3, padding=1)
        self.norm1 = nn.GroupNorm(groups, out_c)
        self.conv2 = nn.Conv2d(out_c, out_c, 3, padding=1)
        self.norm2 = nn.GroupNorm(groups, out_c)
        self.film1 = FiLM(emb_dim, out_c)
        self.film2 = FiLM(emb_dim, out_c)
        self.skip = nn.Conv2d(in_c, out_c, 1) if in_c != out_c else nn.Identity()

    def forward(self, x, emb):
        h = self.norm1(self.conv1(x))
        h = self.film1(h, emb)
        h = F.silu(h)
        h = self.norm2(self.conv2(h))
        h = self.film2(h, emb)
        h = F.silu(h)
        return h + self.skip(x)


class ScoreUNet25D(nn.Module):
    """Noise-conditional U-Net for 2.5D PET denoising.

    Input:  x_t of shape (B, in_ch, H, W) — 3 adjacent PET slices.
    Cond:   sigma of shape (B,) — noise level.
    Output: x̂ of shape (B, 1, H, W) — Tweedie posterior mean of the centre slice.

    Score is derived externally: s = (x̂ − x_t) / σ²  (see sampler.py).
    """
    def __init__(self, in_ch=3, out_ch=1, base=32, emb_dim=128):
        super().__init__()
        self.emb_dim = emb_dim
        self.sigma_proj = nn.Sequential(
            nn.Linear(emb_dim, 4 * emb_dim),
            nn.SiLU(),
            nn.Linear(4 * emb_dim, emb_dim),
        )

        self.down1 = ConvBlock(in_ch,    base,     emb_dim)
        self.down2 = ConvBlock(base,     base * 2, emb_dim)
        self.down3 = ConvBlock(base * 2, base * 4, emb_dim)
        self.bottle = ConvBlock(base * 4, base * 8, emb_dim)
        self.up3   = ConvBlock(base * 8 + base * 4, base * 4, emb_dim)
        self.up2   = ConvBlock(base * 4 + base * 2, base * 2, emb_dim)
        self.up1   = ConvBlock(base * 2 + base,     base,     emb_dim)
        self.out   = nn.Conv2d(base, out_ch, 1)

        self.pool = nn.AvgPool2d(2)
        self.up   = nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False)

    def forward(self, x, sigma):
        # x: (B, in_ch, H, W); sigma: (B,)
        # Use log(sigma) as the embedding input for log-uniform schedules
        emb = sinusoidal_embedding(torch.log(sigma + 1e-8), self.emb_dim)
        emb = self.sigma_proj(emb)

        h1 = self.down1(x, emb)
        h2 = self.down2(self.pool(h1), emb)
        h3 = self.down3(self.pool(h2), emb)
        b  = self.bottle(self.pool(h3), emb)
        u3 = self.up3(torch.cat([self.up(b),  h3], dim=1), emb)
        u2 = self.up2(torch.cat([self.up(u3), h2], dim=1), emb)
        u1 = self.up1(torch.cat([self.up(u2), h1], dim=1), emb)
        return self.out(u1)


# ----------------------------------------------------------------------
# Self-test
# ----------------------------------------------------------------------
if __name__ == "__main__":
    torch.manual_seed(0)
    model = ScoreUNet25D(in_ch=3, out_ch=1, base=32)
    print(f"params: {sum(p.numel() for p in model.parameters()):,}")
    x = torch.randn(2, 3, 64, 64)
    sigma = torch.tensor([0.5, 0.05])
    y = model(x, sigma)
    print(f"in {tuple(x.shape)}  sigma {tuple(sigma.shape)}  out {tuple(y.shape)}")
    # Backward check
    y.sum().backward()
    g = sum(p.grad.norm().item() for p in model.parameters() if p.grad is not None)
    print(f"total grad norm: {g:.4f}  (non-zero → backprop OK)")
    print("OK — score network forward + backward working.")
