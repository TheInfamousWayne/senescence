#!/usr/bin/env python3
"""Direction C — Monte-Carlo Tweedie uncertainty estimation.

Idea: the Tweedie denoiser x̂(y, σ) is a posterior-mean estimator. If we
inject N independent noise realisations ε_i ~ N(0, σ²) into the input and
denoise each, the per-voxel mean across the N samples is the conservative
MMSE estimate, and the per-voxel std is the network's posterior uncertainty
at that input.

High-σ voxels: the prior is unsure → likely real heterogeneity or noise
                we cannot disambiguate from prior alone.
Low-σ voxels: the prior is confident → safely smoothed.

Combined with the clustering-stability analysis (Direction A): clusters
falling inside high-σ regions are unreliable; clusters in low-σ regions
correspond to real intra-tumoural biology.
"""
import os
import sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import torch
from sampler import tweedie_volume                                       # noqa: E402


def mc_tweedie_volume_batched(model, vol3d, sigma, n_samples=30,
                                device=torch.device("cuda"), patch=64,
                                overlap=0.5, seed=0, mc_batch=8):
    """Batched MC Tweedie: process up to mc_batch noise realisations in
    parallel per patch forward pass. Returns (mean, std) over n_samples.

    vol3d : (X, Y, Z) tensor on `device`, normalised PET.
    sigma : scalar.
    n_samples : total MC samples.
    mc_batch  : how many samples processed concurrently in each model call.
                Total samples = n_samples; must be ≥ mc_batch.

    Order of work:
      for each 2D slice (z-axis) with its 3-channel context:
        for each (mc_batch) of N noise realisations:
          add eps to the 3-channel input; run model.

    Streaming Welford (n, mean, M2) accumulators ⇒ no need to keep all
    samples in memory.
    """
    X, Y, Z = vol3d.shape
    g = torch.Generator(device=device).manual_seed(int(seed))

    n_done = torch.zeros((X, Y, Z), device=device, dtype=torch.float32)
    mean = torch.zeros((X, Y, Z), device=device, dtype=torch.float32)
    M2   = torch.zeros((X, Y, Z), device=device, dtype=torch.float32)

    # Hann window for tiling
    hy = torch.hann_window(patch, device=device, dtype=torch.float32)
    hx = torch.hann_window(patch, device=device, dtype=torch.float32)
    hann = (hy[:, None] * hx[None, :]).clamp_min(1e-3)
    stride = max(1, int(patch * (1 - overlap)))

    H, W = X, Y
    ys = list(range(0, max(1, H - patch + 1), stride))
    if ys and ys[-1] != max(0, H - patch): ys.append(max(0, H - patch))
    xs = list(range(0, max(1, W - patch + 1), stride))
    if xs and xs[-1] != max(0, W - patch): xs.append(max(0, W - patch))

    sigma_b = torch.full((mc_batch,), float(sigma), device=device,
                          dtype=torch.float32)

    n_chunks = (n_samples + mc_batch - 1) // mc_batch
    samples_done = 0
    for chunk in range(n_chunks):
        cur_n = min(mc_batch, n_samples - samples_done)
        for z in range(Z):
            z_lo = max(0, z - 1); z_hi = min(Z - 1, z + 1)
            # Build the 3-channel slice (X, Y, 3)
            slc_3 = torch.stack([vol3d[..., z_lo],
                                  vol3d[..., z],
                                  vol3d[..., z_hi]], dim=0)   # (3, X, Y)
            out_slc = torch.zeros((cur_n, H, W), device=device)
            wgt = torch.zeros((H, W), device=device)
            for y in ys:
                for xx in xs:
                    if y + patch > H or xx + patch > W: continue
                    p = slc_3[:, y:y+patch, xx:xx+patch]      # (3, p, p)
                    # Add same-σ Gaussian noise (different per sample)
                    eps = torch.randn((cur_n, 3, patch, patch),
                                       device=device, generator=g) * sigma
                    inp = p.unsqueeze(0).expand(cur_n, -1, -1, -1) + eps
                    with torch.no_grad():
                        pred = model(inp, sigma_b[:cur_n])[:, 0]   # (cur_n, p, p)
                    out_slc[:, y:y+patch, xx:xx+patch] += pred * hann
                    wgt[y:y+patch, xx:xx+patch] += hann
            wgt_safe = wgt.clamp_min(1e-8)
            out_slc = out_slc / wgt_safe[None, ...]
            # Welford update for this slice across cur_n new samples
            for s in range(cur_n):
                v = out_slc[s]                                # (X, Y)
                n_done[..., z] += 1.0
                delta = v - mean[..., z]
                mean[..., z] += delta / n_done[..., z]
                delta2 = v - mean[..., z]
                M2[..., z] += delta * delta2
        samples_done += cur_n
    var = M2 / n_done.clamp_min(1.0)
    std = torch.sqrt(var.clamp_min(0.0))
    return mean, std


def mc_tweedie_volume(model, vol3d, sigma, n_samples=30,
                       device=torch.device("cuda"), patch=64, overlap=0.5,
                       seed=0):
    """N-sample MC Tweedie estimate of (mean, std) for one 3D PET frame.

    vol3d : (X, Y, Z) tensor in normalised [0, 1] PET space.
    sigma : noise level used both for input perturbation and as the
            FiLM-conditioning input to the score net.
    n_samples : number of Tweedie passes.
    Returns (mean_3d, std_3d), each shape (X, Y, Z), on `device`.
    """
    g = torch.Generator(device=device).manual_seed(int(seed))
    accum  = torch.zeros_like(vol3d)
    accum2 = torch.zeros_like(vol3d)
    for i in range(n_samples):
        eps = torch.randn(vol3d.shape, device=device, generator=g) * sigma
        vol_noisy = vol3d + eps
        x_hat = tweedie_volume(model, vol_noisy, sigma, device,
                                patch=patch, overlap=overlap)
        accum  += x_hat
        accum2 += x_hat * x_hat
    mean = accum / n_samples
    var = (accum2 / n_samples) - mean * mean
    std = torch.sqrt(var.clamp_min(0.0))
    return mean, std


def mc_tweedie_4d(model, vol4d, sigma, n_samples=30,
                   device=torch.device("cuda"), patch=64, overlap=0.5,
                   seed=0, mc_batch=8, batched=True, verbose=True):
    """Run MC Tweedie on each of the T frames of a 4D PET volume.
    vol4d : (X, Y, Z, T) on device, normalised.
    batched : if True use mc_tweedie_volume_batched (10× faster).
    """
    T = vol4d.shape[-1]
    mean = torch.zeros_like(vol4d)
    std  = torch.zeros_like(vol4d)
    fn = (mc_tweedie_volume_batched if batched else mc_tweedie_volume)
    for t in range(T):
        if verbose:
            print(f"  frame {t+1}/{T}", flush=True)
        if batched:
            m, s = fn(model, vol4d[..., t], sigma, n_samples=n_samples,
                       device=device, patch=patch, overlap=overlap,
                       seed=seed + t, mc_batch=mc_batch)
        else:
            m, s = fn(model, vol4d[..., t], sigma, n_samples=n_samples,
                       device=device, patch=patch, overlap=overlap,
                       seed=seed + t)
        mean[..., t] = m
        std[..., t]  = s
    return mean, std
