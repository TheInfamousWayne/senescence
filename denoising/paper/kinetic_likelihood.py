#!/usr/bin/env python3
"""Differentiable kinetic likelihoods for posterior-guided PET denoising.

Implements log p_kinetic(K | x) where K is the Patlak K_i (irreversible
binding) or Logan V_T (reversible binding). Gradient ∇_x log p_kinetic
flows through a closed-form least-squares fit so it can be used as a
guidance term in a reverse-diffusion sampler.

All functions assume input PET volumes shape (B, T, 1, H, W, D) or
(B, T, H, W, D); TAC reductions happen along voxel dimensions according
to a mask.

Frame timings hard-coded to our scanner schedule (10 × 30 s + 5 min + 5 × 10 min).
"""
import torch

FRAME_MIDS_MIN = torch.tensor(
    [0.25, 0.75, 1.25, 1.75, 2.25, 2.75, 3.25, 3.75, 4.25, 4.75,
     7.5, 15.0, 25.0, 35.0, 45.0, 55.0], dtype=torch.float32)
FRAME_DURS_MIN = torch.tensor(
    [0.5] * 10 + [5.0] + [10.0] * 5, dtype=torch.float32)


def cumulative_integral(tac, durs=FRAME_DURS_MIN):
    """Trapezoidal cumulative integral along the last (time) axis.
    tac shape: (..., T). durs shape: (T,)."""
    durs = durs.to(tac.device).to(tac.dtype)
    T = tac.shape[-1]
    out = torch.zeros_like(tac)
    cumul = torch.zeros_like(tac[..., 0])
    for i in range(T):
        if i == 0:
            out[..., i] = tac[..., i] * durs[i] / 2
        else:
            cumul = cumul + tac[..., i - 1] * durs[i - 1]
            out[..., i] = cumul + tac[..., i] * durs[i] / 2
    return out


def patlak_slope(target_tac, blood_tac, mids=FRAME_MIDS_MIN,
                  durs=FRAME_DURS_MIN, late_min=15.0, eps=1e-6):
    """Differentiable Patlak slope (K_i) per (...) sample.

    target_tac, blood_tac: (..., T) — both must have the same TAC length.
    Returns slope shape: (...). Intercept and r² also returned.
    """
    mids = mids.to(target_tac.device).to(target_tac.dtype)
    bi = cumulative_integral(blood_tac, durs)              # (..., T)
    y = target_tac / (blood_tac + eps)                     # (..., T)
    x = bi / (blood_tac + eps)                             # (..., T)

    mask = mids >= late_min                                # (T,)
    x_l = x[..., mask]
    y_l = y[..., mask]
    n = x_l.shape[-1]
    x_mean = x_l.mean(dim=-1, keepdim=True)
    y_mean = y_l.mean(dim=-1, keepdim=True)
    x_c = x_l - x_mean
    y_c = y_l - y_mean
    Sxy = (x_c * y_c).sum(dim=-1)
    Sxx = (x_c * x_c).sum(dim=-1) + eps
    slope = Sxy / Sxx
    intercept = (y_mean.squeeze(-1) - slope * x_mean.squeeze(-1))
    # r²
    y_fit = slope[..., None] * x_l + intercept[..., None]
    ss_res = ((y_l - y_fit) ** 2).sum(dim=-1)
    ss_tot = ((y_l - y_mean) ** 2).sum(dim=-1) + eps
    r2 = 1 - ss_res / ss_tot
    return slope, intercept, r2


def logan_vt(target_tac, blood_tac, mids=FRAME_MIDS_MIN,
              durs=FRAME_DURS_MIN, late_min=15.0, eps=1e-6):
    """Differentiable Logan V_T per (...) sample. Same shapes as patlak_slope."""
    mids = mids.to(target_tac.device).to(target_tac.dtype)
    bi = cumulative_integral(blood_tac, durs)
    ti = cumulative_integral(target_tac, durs)
    y = ti / (target_tac + eps)
    x = bi / (target_tac + eps)
    mask = mids >= late_min
    x_l = x[..., mask]; y_l = y[..., mask]
    x_mean = x_l.mean(dim=-1, keepdim=True)
    y_mean = y_l.mean(dim=-1, keepdim=True)
    Sxy = ((x_l - x_mean) * (y_l - y_mean)).sum(dim=-1)
    Sxx = ((x_l - x_mean) ** 2).sum(dim=-1) + eps
    slope = Sxy / Sxx
    intercept = (y_mean.squeeze(-1) - slope * x_mean.squeeze(-1))
    y_fit = slope[..., None] * x_l + intercept[..., None]
    ss_res = ((y_l - y_fit) ** 2).sum(dim=-1)
    ss_tot = ((y_l - y_mean) ** 2).sum(dim=-1) + eps
    r2 = 1 - ss_res / ss_tot
    return slope, intercept, r2


def tac_from_volume(vol_BTHWD, mask_HWD):
    """Mean over masked voxels along all spatial dims.
    vol_BTHWD: (B, T, H, W, D). mask_HWD: bool (H, W, D).
    Returns (B, T) — one TAC per batch sample."""
    masked = vol_BTHWD * mask_HWD[None, None, ...]
    n = mask_HWD.sum().clamp_min(1.0)
    return masked.sum(dim=(-3, -2, -1)) / n


def log_p_kinetic_patlak_pervoxel(x_BTHWD, target_mask_HWD, blood_mask_HWD,
                                    K_obs_map, w_map=None, sigma_K=1e-3,
                                    mids=FRAME_MIDS_MIN, durs=FRAME_DURS_MIN,
                                    late_min=15.0):
    """Direction-B per-voxel kinetic likelihood.

    Instead of averaging tumor voxels into a single TAC and fitting one slope,
    fit one Patlak slope per tumor voxel against the (shared) blood TAC, and
    compare to a per-voxel target K_obs_map.

    x_BTHWD          : (B, T, H, W, D) candidate PET volume
    target_mask_HWD  : bool (H, W, D), N tumor voxels (any N ≥ 3)
    blood_mask_HWD   : bool (H, W, D), blood pool
    K_obs_map        : (N,) or float tensor of per-voxel observed K_i (raw PET)
    w_map            : optional (N,) reliability weights (e.g. r²_v on raw),
                       in [0, 1]; if None all voxels weighted equally
    sigma_K          : scalar tightness — std of each voxel's Gaussian prior

    Returns scalar log_lik, dict(K_hat=per-voxel slopes, r2=per-voxel r²).
    """
    B = x_BTHWD.shape[0]
    # Blood TAC: averaged across blood mask, broadcast against voxels
    blood_tac = tac_from_volume(x_BTHWD, blood_mask_HWD)        # (B, T)
    # Per-voxel target TACs: gather voxels in mask  →  (B, T, N)
    idx = target_mask_HWD.nonzero(as_tuple=False)               # (N, 3)
    target_tac_BNT = x_BTHWD[:, :, idx[:, 0], idx[:, 1], idx[:, 2]]  # (B, T, N)
    target_tac = target_tac_BNT.permute(0, 2, 1)                # (B, N, T)
    # Broadcast blood (B, 1, T) against (B, N, T)
    blood_b = blood_tac.unsqueeze(1).expand(-1, target_tac.shape[1], -1)
    K_hat, _, r2 = patlak_slope(target_tac, blood_b, mids, durs, late_min)   # (B, N)
    K_obs_map = K_obs_map.to(K_hat.device).to(K_hat.dtype)
    if K_obs_map.dim() == 0:
        K_obs_map = K_obs_map.expand_as(K_hat[0])
    err = (K_hat - K_obs_map.unsqueeze(0)) ** 2 / (2.0 * sigma_K ** 2)   # (B, N)
    if w_map is not None:
        w = w_map.to(err.device).to(err.dtype).unsqueeze(0)     # (1, N)
        log_lik = -(w * err).sum() / w.sum().clamp_min(1e-8)
    else:
        log_lik = -err.mean()
    return log_lik, dict(K_hat=K_hat.detach(), r2=r2.detach())


def log_p_kinetic_patlak(x_BTHWD, target_mask_HWD, blood_mask_HWD,
                          K_obs, sigma_K=1e-3, r2_weight=True,
                          mids=FRAME_MIDS_MIN, durs=FRAME_DURS_MIN,
                          late_min=15.0):
    """Negative-log kinetic likelihood: tracer-Patlak preservation.

    Returns scalar tensor: -(1/2σ²) ‖K̂(x) − K_obs‖²
    optionally r²-weighted (low-r² fits contribute less).
    """
    target_tac = tac_from_volume(x_BTHWD, target_mask_HWD)   # (B, T)
    blood_tac  = tac_from_volume(x_BTHWD, blood_mask_HWD)    # (B, T)
    K_hat, b_hat, r2 = patlak_slope(target_tac, blood_tac, mids, durs, late_min)
    err = (K_hat - K_obs) ** 2 / (2.0 * sigma_K ** 2)
    if r2_weight:
        w = r2.clamp_min(0).detach()
        log_lik = -(w * err).mean()
    else:
        log_lik = -err.mean()
    return log_lik, dict(K_hat=K_hat.detach(), r2=r2.detach())


def log_p_kinetic_logan(x_BTHWD, target_mask_HWD, blood_mask_HWD,
                          VT_obs, sigma_VT=1e-2, r2_weight=True,
                          mids=FRAME_MIDS_MIN, durs=FRAME_DURS_MIN,
                          late_min=15.0):
    """Same as above but with Logan V_T instead of Patlak K_i."""
    target_tac = tac_from_volume(x_BTHWD, target_mask_HWD)
    blood_tac  = tac_from_volume(x_BTHWD, blood_mask_HWD)
    VT_hat, b_hat, r2 = logan_vt(target_tac, blood_tac, mids, durs, late_min)
    err = (VT_hat - VT_obs) ** 2 / (2.0 * sigma_VT ** 2)
    if r2_weight:
        w = r2.clamp_min(0).detach()
        log_lik = -(w * err).mean()
    else:
        log_lik = -err.mean()
    return log_lik, dict(VT_hat=VT_hat.detach(), r2=r2.detach())


# ----------------------------------------------------------------------
# Self-test
# ----------------------------------------------------------------------
if __name__ == "__main__":
    torch.manual_seed(0)
    T = 16
    mids = FRAME_MIDS_MIN
    blood = 100 * torch.exp(-mids / 5.0) + 30
    K_true = 0.003
    V0 = 0.1
    bi = cumulative_integral(blood)
    target_clean = K_true * bi + V0 * blood

    # Test 1: no noise — should recover K_true exactly.
    slope, intercept, r2 = patlak_slope(target_clean.unsqueeze(0),
                                         blood.unsqueeze(0))
    print(f"[no noise]  True K_i: {K_true:.4f}  Recovered: {slope.item():.4f}  "
          f"V_0: {intercept.item():.4f}  r²: {r2.item():.4f}")
    assert abs(slope.item() - K_true) < 1e-4, "math is wrong"

    # Test 2: realistic noise on TARGET only (Patlak uses noisy input function in practice).
    for sigma in [0.05, 0.1, 0.5]:
        slopes = []
        for _ in range(20):
            noisy_target = target_clean + sigma * torch.randn(T)
            sl, _, _ = patlak_slope(noisy_target.unsqueeze(0), blood.unsqueeze(0))
            slopes.append(sl.item())
        arr = torch.tensor(slopes)
        print(f"[σ={sigma:>4.2f}]  mean recovered K_i: {arr.mean().item():+.4f}  "
              f"std: {arr.std().item():.4f}")

    # Test 3: gradient flow.
    target_var = target_clean.clone().requires_grad_(True)
    slope2, _, _ = patlak_slope(target_var.unsqueeze(0), blood.unsqueeze(0))
    slope2.backward()
    print(f"\n[grad] ∂K/∂target sum: {target_var.grad.sum().item():+.6f}  "
          f"norm: {target_var.grad.norm().item():.6f}")
    assert target_var.grad.norm().item() > 0, "gradient is zero — backprop broken"
    print("OK — differentiable Patlak slope working.")
