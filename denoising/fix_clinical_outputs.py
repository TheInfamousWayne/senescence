#!/usr/bin/env python3
"""
Post-process existing clinical denoised outputs in-place:
  1. Restore zero support mask from the matching input (nothing should leak
     into pure-zero background — also ~5x improves .nii.gz compression for PET).
  2. Clip negatives to 0 (PET activity / MRI magnitude is non-negative).

Usage:
  python fix_clinical_outputs.py \
      --input_root ../n2v/data/senescence \
      --output_root results/n2v2_clinical \
      --modality pet         # or mri, or both
"""

import argparse
import os
import glob

import nibabel as nib
import numpy as np


def find_input(input_root, modality, subject_id):
    for split in ("train", "test", "val"):
        cand = os.path.join(input_root, modality, split, f"{subject_id}.nii.gz")
        if os.path.exists(cand):
            return cand
    return None


def fix_one(in_path, out_path, clip_min=0.0):
    in_img  = nib.load(in_path)
    out_img = nib.load(out_path)

    in_data  = np.asarray(in_img.dataobj, dtype=np.float32)
    out_data = np.asarray(out_img.dataobj, dtype=np.float32)

    if in_data.shape != out_data.shape:
        raise ValueError(f"Shape mismatch: {in_data.shape} vs {out_data.shape}")

    np.clip(out_data, clip_min, None, out=out_data)
    out_data[in_data == 0] = 0.0

    size_before = os.path.getsize(out_path)
    nib.save(nib.Nifti1Image(out_data, out_img.affine, out_img.header), out_path)
    size_after = os.path.getsize(out_path)
    return size_before, size_after


def main():
    parser = argparse.ArgumentParser(description="Restore zero mask + clip negatives on existing denoised outputs.")
    parser.add_argument("--input_root", default="../n2v/data/senescence")
    parser.add_argument("--output_root", default="results/n2v2_clinical")
    parser.add_argument("--modality", choices=["pet", "mri", "both"], default="both")
    parser.add_argument("--clip_min", type=float, default=0.0)
    args = parser.parse_args()

    modalities = ["pet", "mri"] if args.modality == "both" else [args.modality]

    grand_before = grand_after = 0
    for mod in modalities:
        out_dir = os.path.join(args.output_root, mod)
        if not os.path.isdir(out_dir):
            print(f"[{mod}] no directory at {out_dir}, skipping")
            continue

        files = sorted(glob.glob(os.path.join(out_dir, "*.nii.gz")))
        print(f"\n[{mod}] {len(files)} output file(s) in {out_dir}")
        print(f"{'subject':<12}{'before':>10}{'after':>10}{'ratio':>8}")
        print("-" * 40)

        for out_path in files:
            subj = os.path.basename(out_path).replace(".nii.gz", "")
            in_path = find_input(args.input_root, mod, subj)
            if in_path is None:
                print(f"  {subj:<10}  (no matching input — skipping)")
                continue
            try:
                before, after = fix_one(in_path, out_path, args.clip_min)
            except Exception as e:
                print(f"  {subj:<10}  ERROR: {e}")
                continue
            grand_before += before
            grand_after  += after
            print(f"{subj:<12}{before/1e6:>9.1f}M{after/1e6:>9.1f}M{after/before:>7.2f}")

    if grand_before:
        print(f"\nTotal: {grand_before/1e6:.1f}M → {grand_after/1e6:.1f}M  ({grand_after/grand_before:.2f}x)")


if __name__ == "__main__":
    main()
