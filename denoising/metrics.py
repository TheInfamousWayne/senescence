#!/usr/bin/env python3
import argparse
import csv
import glob
import os
import re

import numpy as np
import nibabel as nib


def load_nifti_as_array(path):
    img = nib.load(path)
    arr = img.get_fdata().astype(np.float32)
    return arr


def compute_crc_cv(pet_array, sphere_masks, bg_mask, C_true_sphere):
    """
    Compute CRC and CV metrics.

    Returns:
      sphere_means, bg_mean, bg_sd, crcs, cv
    """
    sphere_means = []
    for mask in sphere_masks:
        vals = pet_array[mask]
        sphere_means.append(vals.mean())
    bg_vals = pet_array[bg_mask]
    bg_mean = bg_vals.mean()
    bg_sd   = bg_vals.std(ddof=1)
    crcs = [(Ch - bg_mean) / (C_true_sphere - bg_mean) for Ch in sphere_means]
    cv = bg_sd / bg_mean
    return sphere_means, bg_mean, bg_sd, crcs, cv


def discover_sphere_masks(masks_dir):
    """
    Auto-discover sphere mask NIfTI files in masks_dir, sorted by diameter
    parsed from filename pattern sphere_mask_*_D_<diam>mm.nii*.
    Returns list of (diameter_mm, path) tuples.
    """
    pattern = os.path.join(masks_dir, "sphere_mask_*.nii*")
    files = glob.glob(pattern)
    result = []
    for f in files:
        m = re.search(r'D_([\d.]+)mm', f)
        if m:
            diam = float(m.group(1))
            result.append((diam, f))
    result.sort(key=lambda x: x[0])
    return result


def main():
    parser = argparse.ArgumentParser(description="Compute CRC/CV metrics for phantom denoising evaluation.")
    parser.add_argument("--original", required=True, help="Path to original (noisy) NIfTI")
    parser.add_argument("--denoised", required=True, help="Path to denoised NIfTI")
    parser.add_argument("--masks_dir", required=True, help="Directory containing sphere and background masks")
    parser.add_argument("--c_true_bg", type=float, required=True,
                        help="Background concentration in kBq/mL (sphere concentration = 4x this)")
    parser.add_argument("--label", default="method", help="Label for this method in CSV output")
    parser.add_argument("--output_csv", default=None, help="CSV file to append results row (optional)")
    args = parser.parse_args()

    C_true_sphere = 4.0 * args.c_true_bg

    # Load volumes
    pet_orig = load_nifti_as_array(args.original)
    pet_den  = load_nifti_as_array(args.denoised)
    if pet_orig.shape != pet_den.shape:
        raise ValueError(f"Shape mismatch: original {pet_orig.shape} vs denoised {pet_den.shape}")

    # Load background mask
    bg_mask_path = os.path.join(args.masks_dir, "background_cube_mask.nii")
    if not os.path.exists(bg_mask_path):
        # try .nii.gz
        bg_mask_path = os.path.join(args.masks_dir, "background_cube_mask.nii.gz")
    bg_mask = load_nifti_as_array(bg_mask_path).astype(bool)

    # Auto-discover sphere masks
    sphere_entries = discover_sphere_masks(args.masks_dir)
    if len(sphere_entries) == 0:
        raise ValueError(f"No sphere masks found in {args.masks_dir}")
    print(f"Found {len(sphere_entries)} sphere masks: {[f'{d:.2f}mm' for d,_ in sphere_entries]}")

    # Warn on duplicate diameters
    diams = [d for d, _ in sphere_entries]
    for i, d in enumerate(diams):
        for j in range(i+1, len(diams)):
            if diams[j] == d:
                print(f"WARNING: Duplicate diameter {d:.2f}mm detected in masks — results may be unreliable")

    sphere_masks = [load_nifti_as_array(p).astype(bool) for _, p in sphere_entries]

    # Compute metrics
    orig_means, orig_bg_mean, orig_bg_sd, orig_crcs, orig_cv = \
        compute_crc_cv(pet_orig, sphere_masks, bg_mask, C_true_sphere)
    den_means, den_bg_mean, den_bg_sd, den_crcs, den_cv = \
        compute_crc_cv(pet_den, sphere_masks, bg_mask, C_true_sphere)

    # Print table
    header = (
        "Sphere D (mm)  |  Orig Mean (kBq/mL)  |  Den Mean (kBq/mL)  |  Orig CRC  |  Den CRC"
    )
    print(f"\n[{args.label}]")
    print(header)
    print("-" * len(header))
    for i, (D, _) in enumerate(sphere_entries):
        print(
            f"  {D:5.2f}        |     {orig_means[i]:7.1f}          |"
            f"     {den_means[i]:7.1f}       |   {orig_crcs[i]:6.3f}   |   {den_crcs[i]:6.3f}"
        )

    print(f"\nBackground:")
    print(f"  Orig mean = {orig_bg_mean:.1f} kBq/mL,  Orig SD = {orig_bg_sd:.1f},  Orig CV = {orig_cv:.4f}")
    print(f"  Den  mean = {den_bg_mean:.1f} kBq/mL,  Den  SD = {den_bg_sd:.1f},  Den  CV = {den_cv:.4f}\n")

    # Append CSV row if requested
    if args.output_csv:
        file_exists = os.path.exists(args.output_csv)
        with open(args.output_csv, "a", newline="") as f:
            writer = csv.writer(f)
            if not file_exists:
                # Write header
                cols = ["label", "c_true_bg"]
                for D, _ in sphere_entries:
                    cols += [f"orig_crc_{D:.2f}mm", f"den_crc_{D:.2f}mm"]
                cols += ["orig_cv", "den_cv", "orig_bg_mean", "den_bg_mean"]
                writer.writerow(cols)
            row = [args.label, args.c_true_bg]
            for i in range(len(sphere_entries)):
                row += [f"{orig_crcs[i]:.4f}", f"{den_crcs[i]:.4f}"]
            row += [f"{orig_cv:.4f}", f"{den_cv:.4f}",
                    f"{orig_bg_mean:.2f}", f"{den_bg_mean:.2f}"]
            writer.writerow(row)
        print(f"Results appended to {args.output_csv}")


if __name__ == "__main__":
    main()
