#!/usr/bin/env python3
"""Resample each subject's MR into its PET voxel grid using the IDENTITY
world-coordinate map.

The PET and MR NIfTIs in this dataset share a world coordinate frame
(VivoQuant coregistered them before DICOM/NIfTI export — Slicer confirms
the overlay is voxel-aligned). So the right way to bring MR into PET
space is simply:

    mr_voxel = inv(aff_mr) @ aff_pet @ pet_voxel

No `.trf` to apply, no ANTs registration. This is what Slicer's overlay
does internally.

The output `<subj>_mr_in_pet.nii.gz` lives on PET's voxel grid (256×256×159)
with PET's affine, so it can be stacked as an extra channel for MR-guided
PET denoising (Phase 4) or used directly for overlays.
"""
import argparse
import os
import nibabel as nib
import numpy as np
from scipy.ndimage import map_coordinates

EXP = "/mount/ssd/datasets/Francisco/Mouse Experiments/2022-11-16-FrRe-Ise-22-02"


def find_pet(subject):
    """Locate the original 4D PET NIfTI for a subject."""
    for d in ("test", "train"):
        p = f"/home/wsic/Projects/senescence/n2v/data/senescence/pet/{d}/{subject}.nii.gz"
        if os.path.exists(p):
            return p
    return None


def find_mr(subject):
    p = f"{EXP}/nifti/mri/{subject}/{subject}.nii.gz"
    return p if os.path.exists(p) else None


def resample(pet_path, mr_path, out_path, order=1):
    pet_img = nib.load(pet_path)
    mr_img = nib.load(mr_path)
    pet_shape = pet_img.shape[:3]
    mr = np.asarray(mr_img.dataobj, dtype=np.float32)

    # IDENTITY world map: PET voxel -> PET world (via aff_pet)
    #                  -> MR world (= PET world, since shared)
    #                  -> MR voxel (via inv(aff_mr))
    mapping = np.linalg.inv(mr_img.affine) @ pet_img.affine
    i, j, k = np.indices(pet_shape, dtype=np.float32)
    homog = np.stack([i, j, k, np.ones_like(i)], axis=0).reshape(4, -1)
    mr_vox = (mapping @ homog).reshape(4, *pet_shape)[:3]

    mr_in_pet = map_coordinates(mr, mr_vox, order=order, cval=0.0,
                                 mode="constant").astype(np.float32)
    nib.save(nib.Nifti1Image(mr_in_pet, pet_img.affine), out_path)
    print(f"  saved {out_path}  ({(mr_in_pet > 0).sum():,} non-zero voxels)")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out_dir", default="dataset/slicer_ready",
                   help="Per-subject output directory root")
    p.add_argument("--subjects", nargs="+", default=None,
                   help="Subjects to process; default = 001..010")
    args = p.parse_args()
    subjects = args.subjects or [f"{i:03d}" for i in range(1, 11)]

    for s in subjects:
        pet = find_pet(s)
        mr  = find_mr(s)
        if not pet or not mr:
            print(f"[{s}] missing PET or MR, skipping"); continue
        out = os.path.join(args.out_dir, s, f"{s}_mr_in_pet.nii.gz")
        os.makedirs(os.path.dirname(out), exist_ok=True)
        resample(pet, mr, out)


if __name__ == "__main__":
    main()
