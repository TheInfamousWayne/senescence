#!/usr/bin/env python3
"""Test the posterior sampler on subject 007 with three guidance settings:
  • λ_K = 0           — unconditional baseline (the score model alone)
  • λ_K = 1.0         — moderate kinetic guidance
  • λ_K = 10.0        — strong kinetic guidance

Each setting runs 5 reverse-diffusion steps, then reports tumor K_i / V_T
preservation. If kinetic guidance is doing its job, λ_K > 0 should
recover the tumor K_i that the bare score model under-estimates.

This is the paper's headline ablation in miniature.
"""
import argparse
import os
import sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import torch
import nibabel as nib

from score_network import ScoreUNet25D
from kinetic_likelihood import (patlak_slope, log_p_kinetic_patlak,
                                  FRAME_MIDS_MIN, FRAME_DURS_MIN)
from sampler import posterior_sample, tweedie_volume

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from n2v_phase1 import save_volume  # noqa: E402


def tumor_kinetics(vol4d_BqMl, tumor_mask, blood_mask):
    """Compute tumor Patlak K_i from a 4D PET volume."""
    target_tac = vol4d_BqMl[tumor_mask].mean(axis=0)
    blood_tac  = vol4d_BqMl[blood_mask].mean(axis=0)
    slope, intercept, r2 = patlak_slope(
        torch.from_numpy(target_tac).unsqueeze(0).float(),
        torch.from_numpy(blood_tac).unsqueeze(0).float())
    return slope.item(), intercept.item(), r2.item()


def run_one(model, norm4d_t, vmin, vmax,
            tumor_mask, blood_mask, K_obs,
            lambda_k, n_steps, sigma_max, sigma_min,
            guidance_scale, n_inner_steps,
            device):
    patlak_kwargs = None
    if lambda_k > 0:
        patlak_kwargs = dict(
            target_mask_HWD=torch.from_numpy(tumor_mask).to(device),
            blood_mask_HWD=torch.from_numpy(blood_mask).to(device),
            K_obs=K_obs,
            sigma_K=5e-4,            # tight tolerance on K_i
            r2_weight=False,
        )
    den_t = posterior_sample(
        model, norm4d_t,
        sigma_max=sigma_max, sigma_min=sigma_min, n_steps=n_steps,
        lambda_kinetic=lambda_k, lambda_mr=0.0,
        patlak_kwargs=patlak_kwargs,
        mr_edge_weights=None,
        device=device,
        patch=64, overlap=0.0,        # no overlap → 4x faster
        guidance_scale=guidance_scale,
        n_inner_steps=n_inner_steps,
        verbose=True,
    )
    return den_t.cpu().numpy() * (vmax - vmin) + vmin


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--input", required=True)
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--masks_npz", required=True)
    p.add_argument("--out_dir", required=True)
    p.add_argument("--device", default="cuda:1")
    p.add_argument("--n_steps", type=int, default=5)
    p.add_argument("--sigma_max", type=float, default=0.05)
    p.add_argument("--sigma_min", type=float, default=0.005)
    p.add_argument("--guidance_scale", type=float, default=0.05,
                    help="Unit-norm gradient step size. Default 0.05 is moderate.")
    p.add_argument("--n_inner_steps", type=int, default=3,
                    help="Inner gradient ascent steps per diffusion step.")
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
    tumor_mask = data["tumor_mask"]
    blood_mask = data["blood_mask"]
    K_obs = float(data["K_obs"])
    print(f"Subject masks: tumor {tumor_mask.sum()} voxels, blood {blood_mask.sum()} voxels")
    print(f"Observed tumor K_i: {K_obs:.5f}")

    model = ScoreUNet25D(in_ch=3, out_ch=1, base=32).to(device)
    # Wrap so the model's "x_hat" output matches the sampler's expected API.
    # train_score.py stores ε-prediction weights; we need to convert to x̂.
    class EpsToXhat(torch.nn.Module):
        def __init__(self, m): super().__init__(); self.m = m
        def forward(self, x, sigma):
            eps = self.m(x, sigma)
            sigma_b = sigma.view(-1, 1, 1, 1)
            return x[:, 1:2] - sigma_b * eps
    model.load_state_dict(torch.load(args.checkpoint, map_location=device))
    model.eval()
    score_model = EpsToXhat(model).to(device)

    # Baseline kinetics (from noisy input)
    k_in, v_in, r2_in = tumor_kinetics(raw, tumor_mask, blood_mask)
    print(f"\nInput tumor:   K_i={k_in:.5f}  V_0={v_in:.4f}  r²={r2_in:.3f}")

    for lambda_k in [0.0, 1.0, 10.0]:
        print(f"\n{'='*64}\nλ_K = {lambda_k}\n{'='*64}")
        out_4d = run_one(score_model, norm_t, vmin, vmax,
                          tumor_mask, blood_mask, K_obs,
                          lambda_k=lambda_k, n_steps=args.n_steps,
                          sigma_max=args.sigma_max, sigma_min=args.sigma_min,
                          guidance_scale=args.guidance_scale,
                          n_inner_steps=args.n_inner_steps,
                          device=device)
        k, v, r2 = tumor_kinetics(out_4d, tumor_mask, blood_mask)
        out_path = f"{args.out_dir}/sample_lambdaK_{lambda_k:.1f}.nii.gz"
        save_volume(out_4d, affine, out_path, support_mask=zero_mask)
        print(f"\nλ_K={lambda_k}  output tumor: K_i={k:.5f} ({k/k_in:.3f}×input)  "
              f"V_0={v:.4f}  r²={r2:.3f}   → {out_path}")


if __name__ == "__main__":
    main()
