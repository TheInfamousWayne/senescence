#!/usr/bin/env python3
"""Direction D — Poisson-thinning dose-reduction simulation.

Generate p-fraction-dose PETs by treating each voxel's reconstructed activity
as a Poisson count rate, drawing the integer counts, binomial-thinning by p,
and dividing back. Mean is preserved; noise scales as 1/sqrt(p).

This is the standard PET dose-reduction simulation when only reconstructed
images (not raw list-mode counts) are available. Reference: Wang et al.
2020 (low-dose PET denoising); Tsuchiya 2021.

Usage:
    python paper/poisson_thin.py --input X.nii.gz --p 0.25 --output X_p25.nii.gz
"""
import argparse
import os
import sys
import numpy as np
import nibabel as nib


def poisson_thin_4d(v_4d, p, scale=0.001, rng=None):
    """Simulate p-fraction-dose PET via Poisson resampling.

    Args
        v_4d  : (X, Y, Z, T) float32 PET in Bq/mL
        p     : retention fraction in (0, 1]
        scale : counts-per-Bq/mL calibration. For mouse PET ~0.001 gives
                noise levels consistent with low-dose acquisition.
        rng   : optional np.random.Generator.

    Returns
        v_thin (same shape and units as v_4d) with mean preserved and noise
        inflated by ~1/sqrt(p).
    """
    rng = rng or np.random.default_rng()
    v_safe = np.maximum(v_4d, 0).astype(np.float64)
    counts_orig = rng.poisson(v_safe * scale)
    counts_thin = rng.binomial(counts_orig, p)
    v_thin = counts_thin.astype(np.float32) / (scale * p)
    # Preserve exact zeros (air voxels): if input was zero, thinned is zero.
    v_thin[v_4d == 0] = 0.0
    return v_thin


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--input", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--p", type=float, required=True,
                    help="Retention fraction in (0, 1].")
    p.add_argument("--scale", type=float, default=0.001,
                    help="Counts-per-Bq/mL calibration.")
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()

    img = nib.load(args.input)
    raw = np.asarray(img.dataobj, dtype=np.float32)
    rng = np.random.default_rng(args.seed)
    thin = poisson_thin_4d(raw, args.p, scale=args.scale, rng=rng)
    out = nib.Nifti1Image(thin, img.affine, img.header)
    os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
    nib.save(out, args.output)
    print(f"[{os.path.basename(args.input)}] p={args.p}  "
          f"mean(orig)={raw.mean():.1f}  mean(thin)={thin.mean():.1f}  "
          f"std(thin)/std(orig)={thin.std()/max(raw.std(),1):.3f}  "
          f"→ {args.output}")


if __name__ == "__main__":
    main()
