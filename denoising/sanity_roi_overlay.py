#!/usr/bin/env python3
"""Sanity-check visualization: for each subject, render axial/coronal/
sagittal slices of PET and MR with each organ's ROI overlaid in color.
Uses the LPS→RAS-corrected csv coords.

Output: results/roi_verification/<subj>_overlay.png  (one image per subject,
multi-row showing all 6 organs in both modalities)
"""
import os
import numpy as np
import nibabel as nib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

EXP = "/mount/ssd/datasets/Francisco/Mouse Experiments/2022-11-16-FrRe-Ise-22-02"

ORGAN_COLORS = {
    "liver":     (1.00, 0.20, 0.20),
    "kidney":    (0.20, 0.78, 0.20),
    "tumor":     (1.00, 0.90, 0.00),
    "muscle":    (0.20, 0.30, 1.00),
    "intestine": (0.78, 0.40, 0.78),
    "blood":     (0.20, 0.86, 0.86),
}


def read_csv(subject, organ):
    coords = []
    path = f"{EXP}/dicoms/roi_mri/{subject}/{organ}.csv"
    if not os.path.exists(path):
        return np.zeros((0, 3))
    with open(path) as f:
        for line in f:
            parts = line.strip().split(",")
            if len(parts) < 4: continue
            try: coords.append([float(p) for p in parts[:3]])
            except ValueError: continue
    out = np.asarray(coords)
    if out.size:
        out[:, 0] *= -1   # LPS → RAS
        out[:, 1] *= -1
    return out


def to_mask(coords, shape, inv_aff):
    if len(coords) == 0:
        return np.zeros(shape, bool)
    homog = np.c_[coords, np.ones(len(coords))]
    vox = np.round(inv_aff @ homog.T).astype(int).T
    i, j, k = vox[:, 0], vox[:, 1], vox[:, 2]
    v = ((i >= 0) & (i < shape[0]) &
         (j >= 0) & (j < shape[1]) &
         (k >= 0) & (k < shape[2]))
    keys = np.unique(i[v] * shape[1] * shape[2] + j[v] * shape[2] + k[v])
    mask = np.zeros(shape, bool)
    mask.ravel()[keys] = True
    return mask


def overlay_for_subject(subject, out_path):
    pet_dirs = [f"/home/wsic/Projects/senescence/n2v/data/senescence/pet/train/{subject}.nii.gz",
                f"/home/wsic/Projects/senescence/n2v/data/senescence/pet/test/{subject}.nii.gz"]
    pet_path = next((p for p in pet_dirs if os.path.exists(p)), None)
    mr_path = f"{EXP}/nifti/mri/{subject}/{subject}.nii.gz"
    if not pet_path or not os.path.exists(mr_path):
        print(f"[{subject}] missing input(s)"); return False

    pet_img = nib.load(pet_path)
    mr_img = nib.load(mr_path)
    pet = np.asarray(pet_img.dataobj, dtype=np.float32).mean(-1)
    mr = np.asarray(mr_img.dataobj, dtype=np.float32)
    inv_pet = np.linalg.inv(pet_img.affine)
    inv_mr = np.linalg.inv(mr_img.affine)

    # Display ranges (body-tuned, not bladder-dominated)
    body = pet > np.percentile(pet[pet > 0], 50)
    pvmin, pvmax = np.percentile(pet[body], (5, 95))
    mvmin, mvmax = np.percentile(mr[mr > 0], (5, 95))

    organs = list(ORGAN_COLORS.keys())

    # 6 rows × 6 cols (PET ax/cor/sag, MR ax/cor/sag)
    fig, axes = plt.subplots(len(organs), 6, figsize=(24, 4 * len(organs)))
    for oi, organ in enumerate(organs):
        coords = read_csv(subject, organ)
        mask_pet = to_mask(coords, pet.shape, inv_pet)
        mask_mr = to_mask(coords, mr.shape, inv_mr)

        # Pick slice indices = median position of ROI voxels
        if mask_pet.any():
            ys, xs, zs = np.where(mask_pet)
            pi, pj, pk = int(np.median(ys)), int(np.median(xs)), int(np.median(zs))
        else:
            pi, pj, pk = pet.shape[0]//2, pet.shape[1]//2, pet.shape[2]//2

        if mask_mr.any():
            ys, xs, zs = np.where(mask_mr)
            mi, mj, mk = int(np.median(ys)), int(np.median(xs)), int(np.median(zs))
        else:
            mi, mj, mk = mr.shape[0]//2, mr.shape[1]//2, mr.shape[2]//2

        color = ORGAN_COLORS[organ]
        for col_i, (label, vol, mask, idx, vmin_v, vmax_v) in enumerate([
            ("PET ax",   pet, mask_pet, ("axial", pi, pj, pk), pvmin, pvmax),
            ("PET cor",  pet, mask_pet, ("coronal", pi, pj, pk), pvmin, pvmax),
            ("PET sag",  pet, mask_pet, ("sagittal", pi, pj, pk), pvmin, pvmax),
            ("MR ax",    mr, mask_mr, ("axial", mi, mj, mk), mvmin, mvmax),
            ("MR cor",   mr, mask_mr, ("coronal", mi, mj, mk), mvmin, mvmax),
            ("MR sag",   mr, mask_mr, ("sagittal", mi, mj, mk), mvmin, mvmax),
        ]):
            view, i_c, j_c, k_c = idx
            if view == "axial":
                im = vol[:, :, k_c].T; msk = mask[:, :, k_c].astype(np.float32).T
            elif view == "coronal":
                im = vol[:, j_c, :].T; msk = mask[:, j_c, :].astype(np.float32).T
            else:
                im = vol[i_c, :, :].T; msk = mask[i_c, :, :].astype(np.float32).T
            ax = axes[oi, col_i]
            ax.imshow(im, cmap="gray", vmin=vmin_v, vmax=vmax_v, origin="lower")
            # Color the ROI overlay with the organ-specific color
            cmap = matplotlib.colors.ListedColormap([(0, 0, 0, 0), color + (0.85,)])
            ax.imshow(msk, cmap=cmap, vmin=0, vmax=1, origin="lower")
            ax.set_title(f"{organ}: {label}  (n={int(mask.sum())})", fontsize=9)
            ax.set_xticks([]); ax.set_yticks([])

    fig.suptitle(f"Subject {subject} — ROI sanity check (LPS-corrected coords).  "
                 "Cols 1-3 = PET, 4-6 = MR.  Slice = ROI COM in each modality.", fontsize=11)
    plt.tight_layout()
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    plt.savefig(out_path, dpi=110, bbox_inches="tight")
    plt.close(fig)
    print(f"saved {out_path}")
    return True


def main():
    subjects = [f"{i:03d}" for i in range(1, 11)]
    for s in subjects:
        overlay_for_subject(s, f"results/roi_verification/{s}_overlay_FIXED.png")


if __name__ == "__main__":
    main()
