#!/usr/bin/env python3
"""One-shot DPS ablation: single Tweedie denoise → N steps of gradient ascent
on log p_kinetic. No reverse-diffusion process, no σ schedule, no re-noising.

Hypothesis: the multi-step sampler's reverse-diffusion is what destroys
tumor signal; the kinetic-likelihood gradient itself works fine. If we
drop the σ schedule entirely and just do (Tweedie → ascend log_p_K), we
should get bare-Tweedie K_i preservation (~99% at λ_K=0) AND the ability
to nudge K_i toward K_obs via λ_K > 0.

This is the architecturally cleaner version of P1d for this setting.
"""
import argparse
import os
import sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import torch
import torch.nn as nn
import nibabel as nib

from score_network import ScoreUNet25D
from kinetic_likelihood import (patlak_slope, log_p_kinetic_patlak,
                                  log_p_kinetic_patlak_pervoxel,
                                  FRAME_MIDS_MIN, FRAME_DURS_MIN)
from sampler import tweedie_volume

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from n2v_phase1 import save_volume                                        # noqa: E402


def tumor_kinetics(vol4d_BqMl, tumor_mask, blood_mask):
    target_tac = vol4d_BqMl[tumor_mask].mean(axis=0)
    blood_tac  = vol4d_BqMl[blood_mask].mean(axis=0)
    slope, intercept, r2 = patlak_slope(
        torch.from_numpy(target_tac).unsqueeze(0).float(),
        torch.from_numpy(blood_tac).unsqueeze(0).float())
    return slope.item(), intercept.item(), r2.item()


def tweedie_all_frames(score_model, norm4d_t, sigma, device,
                        patch=64, overlap=0.5):
    """Apply Tweedie denoise to each of the T PET frames."""
    T = norm4d_t.shape[-1]
    out = torch.zeros_like(norm4d_t)
    for t in range(T):
        out[..., t] = tweedie_volume(score_model, norm4d_t[..., t], sigma,
                                       device, patch=patch, overlap=overlap)
    return out


def one_shot_dps(score_model, norm4d_t, *,
                  sigma_init=0.003,
                  lambda_kinetic=0.0,
                  patlak_kwargs=None,
                  per_voxel=False,
                  n_inner_steps=20,
                  step_size=0.005,
                  device=torch.device("cuda")):
    """Bare Tweedie at σ_init, followed by N pure-ascent steps on log_p_K.
    No re-noising, no σ schedule.

    If per_voxel=True, patlak_kwargs must contain K_obs_map (and optionally
    w_map) instead of a scalar K_obs.
    """
    x = tweedie_all_frames(score_model, norm4d_t, sigma_init, device)
    if lambda_kinetic <= 0 or patlak_kwargs is None:
        return x.detach()

    log_p_fn = log_p_kinetic_patlak_pervoxel if per_voxel else log_p_kinetic_patlak
    for k in range(n_inner_steps):
        x_var = x.detach().clone().requires_grad_(True)
        vol_BTXYZ = x_var.permute(3, 0, 1, 2).unsqueeze(0)
        ll, _ = log_p_fn(vol_BTXYZ, **patlak_kwargs)
        log_lik = lambda_kinetic * ll
        log_lik.backward()
        g = x_var.grad.detach()
        gn = g.norm().clamp_min(1e-8)
        x = x + step_size * g / gn
        print(f"  ascent {k+1:2d}/{n_inner_steps}  log_lik={ll.item():+.4e}  "
              f"‖grad‖={gn.item():.3e}")
    return x.detach()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--input", required=True)
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--masks_npz", required=True)
    p.add_argument("--out_dir", required=True)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--sigma_init", type=float, default=0.003)
    p.add_argument("--n_inner_steps", type=int, default=20)
    p.add_argument("--step_size", type=float, default=0.005)
    p.add_argument("--lambdas", default="0.0,1.0,10.0,100.0",
                    help="Comma list of λ_K values to test.")
    p.add_argument("--per_voxel_prior", action="store_true",
                    help="Use per-voxel K_obs map instead of scalar K_obs.")
    args = p.parse_args()
    lambdas = [float(x) for x in args.lambdas.split(",")]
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
    class EpsToXhat(nn.Module):
        def __init__(self, m): super().__init__(); self.m = m
        def forward(self, x, sigma):
            eps = self.m(x, sigma)
            sigma_b = sigma.view(-1, 1, 1, 1)
            return x[:, 1:2] - sigma_b * eps
    model.load_state_dict(torch.load(args.checkpoint, map_location=device))
    model.eval()
    score_model = EpsToXhat(model).to(device)

    k_in, v_in, r2_in = tumor_kinetics(raw, tumor_mask, blood_mask)
    print(f"\nInput tumor:   K_i={k_in:.5f}  V_0={v_in:.4f}  r²={r2_in:.3f}")

    for lambda_k in lambdas:
        tag = "pervox" if args.per_voxel_prior else "scalar"
        print(f"\n{'='*64}\nλ_K = {lambda_k}   ({tag} prior)\n{'='*64}")
        patlak_kwargs = None
        if lambda_k > 0:
            if args.per_voxel_prior:
                if "K_obs_map" not in data.files:
                    raise RuntimeError("Per-voxel prior requested but "
                                        "K_obs_map not in masks npz.")
                # Normalise per-voxel K_obs into normalised-PET space for the
                # likelihood: K_i in normalised space  = K_i_raw · (vmax-vmin).
                # Actually our log_p_kinetic_patlak_pervoxel operates on the
                # candidate volume x at whatever scale x is. The candidate is
                # in [0,1] normalised, so K_hat is in normalised units. We
                # must use the K_obs in the same units.
                # K_obs_raw was computed on raw PET; convert: K_norm = K_raw.
                # Strictly Patlak slope is unit-less (target_TAC / blood_TAC
                # ratio over integrated time), so it is invariant under linear
                # scaling. Good — no rescaling needed.
                patlak_kwargs = dict(
                    target_mask_HWD=torch.from_numpy(tumor_mask).to(device),
                    blood_mask_HWD=torch.from_numpy(blood_mask).to(device),
                    K_obs_map=torch.from_numpy(data["K_obs_map"]).float().to(device),
                    w_map=torch.from_numpy(data["w_map"]).float().to(device),
                    sigma_K=5e-4,
                )
            else:
                patlak_kwargs = dict(
                    target_mask_HWD=torch.from_numpy(tumor_mask).to(device),
                    blood_mask_HWD=torch.from_numpy(blood_mask).to(device),
                    K_obs=K_obs,
                    sigma_K=5e-4,
                    r2_weight=False,
                )
        out_t = one_shot_dps(
            score_model, norm_t,
            sigma_init=args.sigma_init,
            lambda_kinetic=lambda_k,
            patlak_kwargs=patlak_kwargs,
            per_voxel=args.per_voxel_prior,
            n_inner_steps=args.n_inner_steps,
            step_size=args.step_size,
            device=device,
        )
        out_4d = out_t.cpu().numpy() * (vmax - vmin) + vmin
        k, v, r2 = tumor_kinetics(out_4d, tumor_mask, blood_mask)
        tag_str = "pervox" if args.per_voxel_prior else "scalar"
        out_path = f"{args.out_dir}/oneshot_{tag_str}_lambdaK_{lambda_k:.1f}.nii.gz"
        save_volume(out_4d, affine, out_path, support_mask=zero_mask)
        print(f"\nλ_K={lambda_k} ({tag_str})  tumor: K_i={k:.5f} "
              f"({k/k_in:.3f}×input)  V_0={v:.4f}  r²={r2:.3f}   → {out_path}")


if __name__ == "__main__":
    main()
