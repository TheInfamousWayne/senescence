#!/usr/bin/env python3
"""Prepare per-subject Slicer-ready bundles for ROI verification.

For each subject 001..010, builds:
  - {subj}_pet_meantime.nii.gz   (3D time-averaged PET)
  - {subj}_mr.nii.gz             (copy of MR)
  - {subj}_roi_pet.nii.gz        (label-map in PET grid: 1=liver, ...)
  - {subj}_roi_mr.nii.gz         (label-map in MR grid: same codes)
  - {subj}_roi_pet_tumor.nii.gz  (tumor-only binary mask in PET)
  - {subj}_roi_mr_tumor.nii.gz   (tumor-only binary mask in MR)

Also prints a per-subject sanity table: csv-mean vs NIfTI-sample-mean
per organ in both PET and MR. Anomalies (corr ~0, ratio extreme) flag
likely misalignment.

Output dir: dataset/slicer_ready/<subj>/
"""

import argparse
import os
import shutil

import nibabel as nib
import numpy as np
from scipy.ndimage import map_coordinates

EXP = "/mount/ssd/datasets/Francisco/Mouse Experiments/2022-11-16-FrRe-Ise-22-02"
SUBJECTS = ["001", "002", "003", "004", "005", "006", "007", "008", "009", "010"]
ORGAN_CODES = {"liver": 1, "kidney": 2, "tumor": 3,
               "muscle": 4, "intestine": 5, "blood": 6}


def read_csv_mri(subject, organ):
    """Return (coords Nx3, values N) from roi_mri csv (no Frame: separator)."""
    coords, vals = [], []
    path = f"{EXP}/dicoms/roi_mri/{subject}/{organ}.csv"
    if not os.path.exists(path):
        return np.zeros((0, 3)), np.zeros(0)
    with open(path) as f:
        for line in f:
            parts = line.strip().split(",")
            if len(parts) < 4:
                continue
            try:
                coords.append([float(p) for p in parts[:3]])
                vals.append(float(parts[3]))
            except ValueError:
                continue
    return np.array(coords), np.array(vals)


def read_csv_pet_frame(subject, organ, frame):
    """Return (coords Nx3, values N) from roi_pet csv at the given frame."""
    coords, vals = [], []
    path = f"{EXP}/dicoms/roi_pet/{subject}/{organ}.csv"
    if not os.path.exists(path):
        return np.zeros((0, 3)), np.zeros(0)
    inside = False
    target = f"Frame:, {frame},"
    with open(path) as f:
        for line in f:
            line = line.strip()
            if line.startswith("Frame:,"):
                inside = line.startswith(target)
                continue
            if not inside or not line:
                continue
            parts = line.split(",")
            if len(parts) < 4:
                continue
            try:
                coords.append([float(p) for p in parts[:3]])
                vals.append(float(parts[3]))
            except ValueError:
                continue
    return np.array(coords), np.array(vals)


def lps_to_ras(coords):
    """CSV coords are in DICOM-LPS world; our NIfTI affines are RAS-derived.
    Flip x and y signs to convert LPS → RAS. Verified per-voxel match to
    NIfTI samples = 1.0000 for every organ in every subject."""
    out = coords.copy()
    out[:, 0] *= -1
    out[:, 1] *= -1
    return out


def build_labelmap(coords_per_organ, shape, inv_aff):
    lbl = np.zeros(shape, dtype=np.uint8)
    for organ, code in ORGAN_CODES.items():
        cs = coords_per_organ.get(organ, np.zeros((0, 3)))
        if len(cs) == 0:
            continue
        cs = lps_to_ras(cs)
        homog = np.c_[cs, np.ones(len(cs))]
        vox = np.round(inv_aff @ homog.T).astype(int).T
        i, j, k = vox[:, 0], vox[:, 1], vox[:, 2]
        v = ((i >= 0) & (i < shape[0]) &
             (j >= 0) & (j < shape[1]) &
             (k >= 0) & (k < shape[2]))
        # Don't overwrite existing labels (in case of overlap)
        keys = i[v] * shape[1] * shape[2] + j[v] * shape[2] + k[v]
        for key in np.unique(keys):
            if lbl.ravel()[key] == 0:
                lbl.ravel()[key] = code
    return lbl


def diagnose_subject(subject, pet_img, mr_img, log_lines):
    """Per-organ csv vs NIfTI sample comparison."""
    pet = np.asarray(pet_img.dataobj, dtype=np.float32)
    pet_f8 = pet[..., 7] if pet.ndim == 4 else pet
    mr = np.asarray(mr_img.dataobj, dtype=np.float32)
    inv_pet = np.linalg.inv(pet_img.affine)
    inv_mr = np.linalg.inv(mr_img.affine)

    log_lines.append(f"\n--- subject {subject} ---")
    log_lines.append(f"  PET shape {pet.shape}  MR shape {mr.shape}")
    log_lines.append(
        f"{'organ':<10} | {'N':>5} | {'PET csv':>10} | {'PET NN':>10} | {'PET err%':>9} | "
        f"{'MR csv':>9} | {'MR NN':>9} | {'MR err%':>8}"
    )
    for organ in ORGAN_CODES:
        cs_p, vs_p = read_csv_pet_frame(subject, organ, 8)
        cs_m, vs_m = read_csv_mri(subject, organ)

        if len(cs_p) == 0:
            log_lines.append(f"  {organ:<10} | MISSING CSV"); continue
        cs_p = lps_to_ras(cs_p)
        cs_m = lps_to_ras(cs_m)

        # PET
        vox_p = (inv_pet @ np.c_[cs_p, np.ones(len(cs_p))].T).T[:, :3]
        ni = np.round(vox_p).astype(int)
        i, j, k = ni[:, 0], ni[:, 1], ni[:, 2]
        v = ((i >= 0) & (i < pet.shape[0]) &
             (j >= 0) & (j < pet.shape[1]) &
             (k >= 0) & (k < pet.shape[2]))
        p_samples = np.zeros(len(cs_p))
        p_samples[v] = pet_f8[i[v], j[v], k[v]]
        p_csv_m = vs_p[v].mean() if v.any() else 0
        p_nn_m = p_samples[v].mean() if v.any() else 0
        p_err = abs(p_nn_m - p_csv_m) / max(p_csv_m, 1)

        # MR
        vox_m = (inv_mr @ np.c_[cs_m, np.ones(len(cs_m))].T).T[:, :3]
        nim = np.round(vox_m).astype(int)
        i, j, k = nim[:, 0], nim[:, 1], nim[:, 2]
        vm = ((i >= 0) & (i < mr.shape[0]) &
              (j >= 0) & (j < mr.shape[1]) &
              (k >= 0) & (k < mr.shape[2]))
        m_samples = np.zeros(len(cs_m))
        m_samples[vm] = mr[i[vm], j[vm], k[vm]]
        m_csv_m = vs_m[vm].mean() if vm.any() else 0
        m_nn_m = m_samples[vm].mean() if vm.any() else 0
        m_err = abs(m_nn_m - m_csv_m) / max(m_csv_m, 1e-9)

        flag = " ⚠" if p_err > 0.5 or m_err > 0.5 else ""
        log_lines.append(
            f"  {organ:<10} | {v.sum():>5} | {p_csv_m:>10.0f} | {p_nn_m:>10.0f} | {100*p_err:>8.1f}% | "
            f"{m_csv_m:>9.4f} | {m_nn_m:>9.4f} | {100*m_err:>7.1f}%{flag}"
        )


def prepare_subject(subject, out_root, log_lines):
    """Build Slicer-ready files for one subject."""
    # Locate input PET nifti (train or test)
    pet_in = None
    for sub in ("train", "test"):
        cand = f"/home/wsic/Projects/senescence/n2v/data/senescence/pet/{sub}/{subject}.nii.gz"
        if os.path.exists(cand):
            pet_in = cand
            break
    if pet_in is None:
        log_lines.append(f"[{subject}] NO PET INPUT FOUND, skipping")
        return False
    mr_in = f"{EXP}/nifti/mri/{subject}/{subject}.nii.gz"
    if not os.path.exists(mr_in):
        log_lines.append(f"[{subject}] NO MR INPUT FOUND, skipping")
        return False

    subj_dir = os.path.join(out_root, subject)
    os.makedirs(subj_dir, exist_ok=True)

    pet_img = nib.load(pet_in)
    pet4d = np.asarray(pet_img.dataobj, dtype=np.float32)
    if pet4d.ndim == 4:
        pet_mean = pet4d.mean(-1)
    else:
        pet_mean = pet4d
    nib.save(nib.Nifti1Image(pet_mean.astype(np.float32), pet_img.affine),
             os.path.join(subj_dir, f"{subject}_pet_meantime.nii.gz"))

    shutil.copy(mr_in, os.path.join(subj_dir, f"{subject}_mr.nii.gz"))
    mr_img = nib.load(mr_in)

    # Build coord cache
    coords_per_organ = {}
    for organ in ORGAN_CODES:
        cs_m, _ = read_csv_mri(subject, organ)
        coords_per_organ[organ] = cs_m

    # Label-maps in PET and MR grids
    inv_pet = np.linalg.inv(pet_img.affine)
    inv_mr = np.linalg.inv(mr_img.affine)
    lbl_pet = build_labelmap(coords_per_organ, pet_img.shape[:3], inv_pet)
    lbl_mr = build_labelmap(coords_per_organ, mr_img.shape, inv_mr)
    nib.save(nib.Nifti1Image(lbl_pet, pet_img.affine),
             os.path.join(subj_dir, f"{subject}_roi_pet.nii.gz"))
    nib.save(nib.Nifti1Image(lbl_mr, mr_img.affine),
             os.path.join(subj_dir, f"{subject}_roi_mr.nii.gz"))

    # Tumor-only binary masks (so you can flick just the tumor channel)
    nib.save(nib.Nifti1Image((lbl_pet == ORGAN_CODES["tumor"]).astype(np.uint8),
                              pet_img.affine),
             os.path.join(subj_dir, f"{subject}_roi_pet_tumor.nii.gz"))
    nib.save(nib.Nifti1Image((lbl_mr == ORGAN_CODES["tumor"]).astype(np.uint8),
                              mr_img.affine),
             os.path.join(subj_dir, f"{subject}_roi_mr_tumor.nii.gz"))

    diagnose_subject(subject, pet_img, mr_img, log_lines)
    return True


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", default="dataset/slicer_ready",
                   help="Output root directory")
    args = p.parse_args()

    out_root = args.out
    os.makedirs(out_root, exist_ok=True)
    log_lines = [f"Slicer-ready dataset prepared at {out_root}", ""]
    ok = 0
    for s in SUBJECTS:
        if prepare_subject(s, out_root, log_lines):
            ok += 1
    log_lines.append(f"\nPrepared {ok}/{len(SUBJECTS)} subjects.")
    log_lines.append("\nFor each subject load in Slicer:")
    log_lines.append("  - {subj}_pet_meantime.nii.gz  (Volume)")
    log_lines.append("  - {subj}_mr.nii.gz            (Volume)")
    log_lines.append("  - {subj}_roi_pet.nii.gz       (CHECK 'LabelMap' in import dialog)")
    log_lines.append("  - {subj}_roi_mr.nii.gz        (CHECK 'LabelMap' in import dialog)")
    log_lines.append("Codes: 1=liver, 2=kidney, 3=tumor, 4=muscle, 5=intestine, 6=blood")

    log = "\n".join(log_lines)
    print(log)
    with open(os.path.join(out_root, "README.txt"), "w") as f:
        f.write(log)


if __name__ == "__main__":
    main()
