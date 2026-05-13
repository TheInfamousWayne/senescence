#!/usr/bin/env python3
"""Quantitative MR-denoising evaluation across all 10 subjects.

Metrics (since we have no clean ground truth and no MR ROIs):

  noise_proxy : std of denoised − input in air voxels (raw σ of residual where
                no anatomical signal exists). Lower means the denoiser changed
                little outside the body — minimal hallucination.
  body_std_ratio : std(denoised) / std(input) inside the body mask. A faithful
                denoiser reduces this only modestly (noise removed; structure
                kept).
  body_smooth_ratio : mean local-window std reduction inside body. Stronger
                local smoothing → lower ratio.
  ssim : SSIM(denoised, input) inside body. 1.0 = identical (no denoising);
                0.95 ≈ light denoising; <0.9 = heavy.
  hf_energy_ratio : ratio of high-frequency energy in denoised / input,
                computed via gradient magnitude. Lower = more smoothing.

Outputs: results/comparison_mri/mr_metrics.csv  +  console summary.
"""
import os
import sys
import csv
import numpy as np
import nibabel as nib
from scipy.ndimage import binary_opening, binary_fill_holes, label, uniform_filter
from skimage.metrics import structural_similarity as ssim


EXP = "/mount/ssd/datasets/Francisco/Mouse Experiments/2022-11-16-FrRe-Ise-22-02"


def body_mask(vol3d, low_pct=30.0):
    body = vol3d > np.percentile(vol3d[vol3d > 0], low_pct)
    body = binary_opening(body, iterations=2)
    lab, n = label(body)
    if n == 0: return body
    sizes = np.bincount(lab.ravel()); sizes[0] = 0
    body = lab == int(sizes.argmax())
    return binary_fill_holes(body)


def gradient_magnitude(vol3d):
    gx = np.gradient(vol3d, axis=0)
    gy = np.gradient(vol3d, axis=1)
    gz = np.gradient(vol3d, axis=2)
    return np.sqrt(gx * gx + gy * gy + gz * gz)


def local_std(vol3d, size=5):
    """Std in a uniform-cube neighbourhood per voxel."""
    mean = uniform_filter(vol3d, size=size)
    mean_sq = uniform_filter(vol3d * vol3d, size=size)
    return np.sqrt(np.maximum(mean_sq - mean ** 2, 0.0))


def eval_subject(s):
    mr  = f"{EXP}/nifti/mri/{s}/{s}.nii.gz"
    p0  = f"results/n2v2_clinical/mri/{s}.nii.gz"
    p6  = f"results/phase6_mri_n2n/mri/{s}.nii.gz"
    if not (os.path.exists(mr) and os.path.exists(p0) and os.path.exists(p6)):
        return None
    inp = np.asarray(nib.load(mr).dataobj, dtype=np.float32)
    v0  = np.asarray(nib.load(p0).dataobj, dtype=np.float32)
    v6  = np.asarray(nib.load(p6).dataobj, dtype=np.float32)

    body = body_mask(inp, low_pct=30.0)
    air  = ~body & (inp > 0)            # air-side voxels still inside FOV
    if not body.any() or not air.any():
        return None

    out = {"subject": s, "voxels_body": int(body.sum()),
           "voxels_air":  int(air.sum())}

    inp_b = inp[body]; v0_b = v0[body]; v6_b = v6[body]
    inp_a = inp[air];  v0_a = v0[air];  v6_a = v6[air]

    # 1. Noise proxy: std of (denoised − input) in air
    out["noise_proxy_P0"] = float((v0_a - inp_a).std())
    out["noise_proxy_P6"] = float((v6_a - inp_a).std())

    # 2. body_std_ratio
    out["body_std_P0/in"] = float(v0_b.std() / max(inp_b.std(), 1e-8))
    out["body_std_P6/in"] = float(v6_b.std() / max(inp_b.std(), 1e-8))

    # 3. local smoothing ratio (5×5×5 cube)
    ls_in = local_std(inp, 5)[body].mean()
    ls_p0 = local_std(v0,  5)[body].mean()
    ls_p6 = local_std(v6,  5)[body].mean()
    out["local_std_P0/in"] = float(ls_p0 / max(ls_in, 1e-8))
    out["local_std_P6/in"] = float(ls_p6 / max(ls_in, 1e-8))

    # 4. SSIM inside body (compute on full volumes, mask result)
    rmax = max(float(inp.max()), 1e-8)
    s0 = ssim(inp, v0, data_range=rmax, full=True)[1]
    s6 = ssim(inp, v6, data_range=rmax, full=True)[1]
    out["ssim_P0"] = float(s0[body].mean())
    out["ssim_P6"] = float(s6[body].mean())

    # 5. high-frequency energy ratio
    g_in = gradient_magnitude(inp)[body].mean()
    g_p0 = gradient_magnitude(v0)[body].mean()
    g_p6 = gradient_magnitude(v6)[body].mean()
    out["hf_energy_P0/in"] = float(g_p0 / max(g_in, 1e-8))
    out["hf_energy_P6/in"] = float(g_p6 / max(g_in, 1e-8))

    return out


def main():
    rows = []
    for i in range(1, 11):
        s = f"{i:03d}"
        r = eval_subject(s)
        if r: rows.append(r)
        else: print(f"[{s}] missing inputs, skip")
    if not rows:
        print("No subjects had complete inputs."); return

    out_csv = "results/comparison_mri/mr_metrics.csv"
    os.makedirs(os.path.dirname(out_csv), exist_ok=True)
    with open(out_csv, "w") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader(); w.writerows(rows)
    print(f"\nSaved → {out_csv}")

    # Aggregate
    import numpy as np
    metric_keys = [k for k in rows[0] if k not in ("subject", "voxels_body", "voxels_air")]
    print(f"\n{'metric':<22}  {'mean':>7}  {'std':>7}")
    for k in metric_keys:
        vals = np.array([r[k] for r in rows])
        print(f"{k:<22}  {vals.mean():>7.3f}  {vals.std():>7.3f}")


if __name__ == "__main__":
    main()
