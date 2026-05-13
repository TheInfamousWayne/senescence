#!/usr/bin/env python3
"""P1d — Kinetic-constrained posterior sampler.

Reverse-time sampling from p(x | y, M, K) where the prior is a noise-
conditional score model trained via N2N (paper/score_network.py) and
the likelihoods are:
  • Kinetic — log p_kinetic from paper/kinetic_likelihood.py
  • MR-edge — log p_MR     from paper/mr_likelihood.py

Sampler design:
  Variance-exploding schedule σ_T > σ_{T-1} > ... > σ_1 → σ_0 = 0.
  At each step:
    x̂  = network(x_t, σ_t)
    grad_constraint = ∂/∂x_t [λ_K · log p_kinetic(x̂) + λ_M · log p_MR(x̂)]
    x̂_guided = x̂ + ε_step · grad_constraint
    x_{t-1}  = x̂_guided + σ_{t-1} · ξ      (re-noise to next level)
  This is the DPS-style guidance step adapted to a ScoreUNet25D that
  outputs the Tweedie posterior mean directly.

Per-frame sampling: each of the 16 PET frames is denoised independently
with the same model. Kinetic-likelihood guidance, however, sees the
*entire 4D volume's current sample state* because the Patlak fit needs
all 16 frames at once. Concretely we sample all 16 frames in lock-step.
"""
import argparse
import os
import sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
import nibabel as nib
import torch
from typing import Optional

from score_network import ScoreUNet25D
from kinetic_likelihood import log_p_kinetic_patlak, log_p_kinetic_logan
from mr_likelihood import mr_edge_weight, log_p_mr

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from n2v_phase1 import save_volume                                        # noqa: E402


# ----------------------------------------------------------------------
# Hann-windowed tiled "Tweedie denoise" for one slice
# ----------------------------------------------------------------------

def _tweedie_2d(model, slc, sigma, device, patch=64, overlap=0.5):
    """Tiled forward pass of the score model on a 3-channel 2D slice.
    slc shape: (3, H, W) — adjacent z-slices. Returns (H, W) x̂.
    """
    H, W = slc.shape[1], slc.shape[2]
    out = torch.zeros((H, W), device=device, dtype=torch.float32)
    wgt = torch.zeros((H, W), device=device, dtype=torch.float32)
    hy = torch.hann_window(patch, device=device, dtype=torch.float32)
    hx = torch.hann_window(patch, device=device, dtype=torch.float32)
    hann = (hy[:, None] * hx[None, :]).clamp_min(1e-3)
    stride = max(1, int(patch * (1 - overlap)))
    ys = list(range(0, max(1, H - patch + 1), stride))
    if ys[-1] != max(0, H - patch): ys.append(max(0, H - patch))
    xs = list(range(0, max(1, W - patch + 1), stride))
    if xs[-1] != max(0, W - patch): xs.append(max(0, W - patch))

    sigma_t = torch.tensor([sigma], device=device, dtype=torch.float32)
    with torch.no_grad():
        for y in ys:
            for x in xs:
                p = slc[:, y:y+patch, x:x+patch]
                if p.shape[1] != patch or p.shape[2] != patch:
                    continue
                inp = p.unsqueeze(0).to(device)
                pred = model(inp, sigma_t)[0, 0]
                out[y:y+patch, x:x+patch] += pred * hann
                wgt[y:y+patch, x:x+patch] += hann
    return out / wgt.clamp_min(1e-8)


def tweedie_volume(model, vol3d, sigma, device, patch=64, overlap=0.5):
    """Apply tweedie_2d slice-wise across one axis (default axial)."""
    Nz, H, W = vol3d.shape if vol3d.shape[0] < vol3d.shape[2] else (
        vol3d.shape[2], vol3d.shape[0], vol3d.shape[1])
    # Operate along last axis (axial) as in Phase 2
    # vol3d: (X, Y, Z), denoise z-by-z with 3-slice window
    X, Y, Z = vol3d.shape
    out = torch.zeros_like(vol3d)
    for z in range(Z):
        z_lo = max(0, z - 1); z_hi = min(Z - 1, z + 1)
        slc = torch.stack([vol3d[..., z_lo], vol3d[..., z], vol3d[..., z_hi]], dim=0)
        out[..., z] = _tweedie_2d(model, slc, sigma, device, patch=patch, overlap=overlap)
    return out


# ----------------------------------------------------------------------
# Posterior sampler
# ----------------------------------------------------------------------

def posterior_sample(
    model,
    noisy_4d_norm: torch.Tensor,       # (X, Y, Z, T) on device, normalised [0,1]
    *,
    sigma_max: float = 0.4,
    sigma_min: float = 0.005,
    n_steps: int = 20,
    lambda_kinetic: float = 0.0,
    lambda_mr: float = 0.0,
    patlak_kwargs: Optional[dict] = None,
    mr_edge_weights: Optional[torch.Tensor] = None,
    device: torch.device = torch.device("cuda"),
    patch: int = 64,
    overlap: float = 0.5,
    guidance_scale: float = 1.0,
    n_inner_steps: int = 1,
    verbose: bool = True,
) -> torch.Tensor:
    """Reverse-diffusion sampling with optional kinetic and MR guidance.

    Returns the denoised 4D volume (same shape as input)."""
    X, Y, Z, T = noisy_4d_norm.shape

    # σ schedule: log-spaced from σ_max down to σ_min
    sigmas = torch.tensor(np.exp(np.linspace(
        np.log(sigma_max), np.log(sigma_min), n_steps + 1)),
        device=device, dtype=torch.float32)

    # Init: noisy input + extra Gaussian at σ_max  (variance-exploding)
    x_t = noisy_4d_norm.clone()
    x_t = x_t + sigmas[0] * torch.randn_like(x_t)

    for step in range(n_steps):
        sigma = sigmas[step].item()
        sigma_next = sigmas[step + 1].item()

        # ----- 1. Tweedie denoise each frame at this noise level -----
        x_hat = torch.zeros_like(x_t)
        for t in range(T):
            x_hat[..., t] = tweedie_volume(model, x_t[..., t], sigma, device,
                                            patch=patch, overlap=overlap)

        # ----- 2. Compute constraint gradient w.r.t. x̂, with σ-scaled,
        #          unit-normalised DPS-style updates over n_inner_steps. -----
        if lambda_kinetic > 0 or lambda_mr > 0:
            for inner in range(n_inner_steps):
                x_hat_var = x_hat.detach().clone().requires_grad_(True)
                log_lik = torch.zeros(1, device=device)
                if lambda_kinetic > 0 and patlak_kwargs is not None:
                    vol_BTXYZ = x_hat_var.permute(3, 0, 1, 2).unsqueeze(0)
                    ll, _ = log_p_kinetic_patlak(vol_BTXYZ, **patlak_kwargs)
                    log_lik = log_lik + lambda_kinetic * ll
                if lambda_mr > 0 and mr_edge_weights is not None:
                    for t in range(T):
                        ll_mr = log_p_mr(x_hat_var[None, ..., t], mr_edge_weights.unsqueeze(0))
                        log_lik = log_lik + lambda_mr * ll_mr / T
                log_lik.backward()
                grad = x_hat_var.grad.detach()
                # Unit-normalise + σ-linear step → constraint can actually
                # move K_i without being eaten by re-noising at σ_next.
                g_norm = grad.norm().clamp_min(1e-8)
                # Unit-norm gradient, step magnitude = guidance_scale (absorbs σ).
                # Per-active-voxel update ≈ guidance_scale / sqrt(#active).
                step = guidance_scale / max(n_inner_steps, 1)
                x_hat = x_hat + step * grad / g_norm
                if verbose and inner == 0:
                    print(f"    log_lik={log_lik.item():.3e}  ‖grad‖={g_norm.item():.3e}  "
                          f"step={step:.3e}")

        # ----- 3. Re-noise to σ_next -----
        x_t = x_hat + sigma_next * torch.randn_like(x_hat)

        if verbose:
            with torch.no_grad():
                err = (x_t - noisy_4d_norm).abs().mean().item()
            print(f"  step {step+1}/{n_steps}  σ={sigma:.4f} → {sigma_next:.4f}  "
                  f"|x_t − y| = {err:.4f}")

    # Final clean Tweedie at σ ≈ 0
    x_final = torch.zeros_like(x_t)
    for t in range(T):
        x_final[..., t] = tweedie_volume(model, x_t[..., t], sigma_min, device,
                                          patch=patch, overlap=overlap)
    return x_final


# ----------------------------------------------------------------------
# Main
# ----------------------------------------------------------------------

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--input", required=True, help="4D PET nifti")
    p.add_argument("--checkpoint", required=True, help="Trained score-net .pt")
    p.add_argument("--mr_in_pet", default=None, help="MR resampled to PET grid (for λ_M > 0)")
    p.add_argument("--output", required=True)
    p.add_argument("--sigma_max", type=float, default=0.4)
    p.add_argument("--sigma_min", type=float, default=0.005)
    p.add_argument("--n_steps", type=int, default=20)
    p.add_argument("--lambda_kinetic", type=float, default=0.0)
    p.add_argument("--lambda_mr", type=float, default=0.0)
    p.add_argument("--device", default=None)
    args = p.parse_args()

    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    print(f"Device: {device}")

    img = nib.load(args.input)
    raw = np.asarray(img.dataobj, dtype=np.float32)
    affine = img.affine
    raw = np.ascontiguousarray(raw)
    zero_mask = (raw == 0)
    vmin, vmax = float(raw.min()), float(raw.max())
    norm4d = (raw - vmin) / (vmax - vmin + 1e-8)
    norm_t = torch.from_numpy(norm4d).to(device)

    model = ScoreUNet25D(in_ch=3, out_ch=1, base=32).to(device)
    model.load_state_dict(torch.load(args.checkpoint, map_location=device))
    model.eval()

    # No kinetic guidance in this MVP; full implementation needs body/blood masks.
    patlak_kwargs = None

    # MR-edge weights if provided
    mr_w = None
    if args.mr_in_pet and args.lambda_mr > 0:
        mr_vol = np.asarray(nib.load(args.mr_in_pet).dataobj, dtype=np.float32)
        mr_vol = (mr_vol - mr_vol.min()) / (mr_vol.max() - mr_vol.min() + 1e-8)
        mr_t = torch.from_numpy(mr_vol).to(device)
        mr_w = mr_edge_weight(mr_t.unsqueeze(0)).squeeze(0)
        print(f"MR edge weight stats: min {mr_w.min():.3f}, max {mr_w.max():.3f}, "
              f"mean {mr_w.mean():.3f}")

    print(f"Sampling: σ ∈ [{args.sigma_min}, {args.sigma_max}], {args.n_steps} steps, "
          f"λ_K={args.lambda_kinetic}, λ_M={args.lambda_mr}")
    den_norm_t = posterior_sample(model, norm_t,
                                    sigma_max=args.sigma_max, sigma_min=args.sigma_min,
                                    n_steps=args.n_steps,
                                    lambda_kinetic=args.lambda_kinetic,
                                    lambda_mr=args.lambda_mr,
                                    patlak_kwargs=patlak_kwargs,
                                    mr_edge_weights=mr_w,
                                    device=device)
    den_norm = den_norm_t.cpu().numpy()
    denoised = den_norm * (vmax - vmin) + vmin
    save_volume(denoised, affine, args.output, support_mask=zero_mask)
    print(f"Saved → {args.output}")


if __name__ == "__main__":
    main()
