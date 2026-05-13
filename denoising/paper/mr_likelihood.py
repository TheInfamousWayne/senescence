#!/usr/bin/env python3
"""P1c — MR-edge anatomical likelihood for posterior-guided PET denoising.

log p_MR(M | x) = − (1/2σ_M²) · ‖∇x · (1 − σ_logistic(α · |∇M|))‖²

Intuition: PET gradients should be free where MR has edges, suppressed
where MR is flat. The logistic squashing of |∇M| produces a per-voxel
"edge mask" w ∈ [0,1]; (1−w) is the smoothness weight.

The whole thing is differentiable in x — gradient flows for posterior
sampling guidance.
"""
import torch
import torch.nn.functional as F


def gradient_magnitude_3d(vol_BHWD, eps=1e-8):
    """Sobel-style finite-difference gradient magnitude on a 3D volume.
    vol shape: (B, 1, H, W, D)  or  (B, H, W, D).  Output same spatial shape."""
    if vol_BHWD.dim() == 4:
        vol_BHWD = vol_BHWD.unsqueeze(1)
    # Central differences
    dx = vol_BHWD[..., 2:, 1:-1, 1:-1] - vol_BHWD[..., :-2, 1:-1, 1:-1]
    dy = vol_BHWD[..., 1:-1, 2:, 1:-1] - vol_BHWD[..., 1:-1, :-2, 1:-1]
    dz = vol_BHWD[..., 1:-1, 1:-1, 2:] - vol_BHWD[..., 1:-1, 1:-1, :-2]
    grad = torch.sqrt(dx * dx + dy * dy + dz * dz + eps) * 0.5
    grad = F.pad(grad, (1, 1, 1, 1, 1, 1), mode="replicate")
    return grad.squeeze(1) if vol_BHWD.shape[1] == 1 else grad


def mr_edge_weight(mr_BHWD, alpha=20.0):
    """Return per-voxel edge weight w(v) = sigmoid(α · |∇MR|).
    1 where MR has a strong edge; 0 where MR is flat."""
    g = gradient_magnitude_3d(mr_BHWD)
    # Normalise by 99th percentile to make α scale-free
    p99 = torch.quantile(g.flatten(), 0.99).clamp_min(1e-6)
    return torch.sigmoid(alpha * (g / p99 - 0.5))


def log_p_mr(x_BHWD, mr_edge_w, sigma_M=1.0):
    """Edge-aware smoothness log-likelihood.
    x_BHWD: candidate PET (B, H, W, D).
    mr_edge_w: pre-computed MR edge weight (B, H, W, D) ∈ [0,1].
    Returns scalar."""
    g = gradient_magnitude_3d(x_BHWD)
    penalty = (g * (1.0 - mr_edge_w)) ** 2
    return -penalty.mean() / (2.0 * sigma_M ** 2)


# ----------------------------------------------------------------------
# Self-test
# ----------------------------------------------------------------------
if __name__ == "__main__":
    torch.manual_seed(0)
    # MR with one big edge at x=16; flat elsewhere
    mr = torch.zeros(1, 32, 32, 32)
    mr[..., 16:, :, :] = 1.0
    w = mr_edge_weight(mr)
    print(f"MR edge weight: min {w.min():.4f}, max {w.max():.4f}, "
          f"mean at edge slice (x=15) {w[0, 15, :, :].mean():.4f}, "
          f"mean far from edge (x=0) {w[0, 0, :, :].mean():.4f}")

    # PET candidate 1: flat (should have low penalty)
    x_flat = torch.zeros(1, 32, 32, 32, requires_grad=True)
    ll_flat = log_p_mr(x_flat, w)
    print(f"\nFlat PET log p_MR: {ll_flat.item():.6f}  (should be ≈ 0)")

    # PET candidate 2: edge in same place as MR (should also be fine — edge allowed)
    x_match = torch.zeros(1, 32, 32, 32)
    x_match[..., 16:, :, :] = 1.0
    x_match = x_match.requires_grad_(True)
    ll_match = log_p_mr(x_match, w)
    print(f"PET edge matching MR: log p_MR = {ll_match.item():.6f}")

    # PET candidate 3: edge in WRONG place (where MR is flat) — should be penalised
    x_wrong = torch.zeros(1, 32, 32, 32)
    x_wrong[..., :, 8:, :] = 1.0   # edge in y direction, MR has none there
    x_wrong = x_wrong.requires_grad_(True)
    ll_wrong = log_p_mr(x_wrong, w)
    print(f"PET edge where MR is flat: log p_MR = {ll_wrong.item():.6f}  (should be MUCH more negative)")
    ll_wrong.backward()
    print(f"|∂log p_MR/∂x|: {x_wrong.grad.abs().sum().item():.4f}  (non-zero → grad flows)")
    print("OK — MR-edge likelihood module working.")
