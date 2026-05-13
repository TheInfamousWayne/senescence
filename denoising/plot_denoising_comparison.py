#!/usr/bin/env python3
"""Per-subject visual comparison of denoising methods:
Input PET vs Phase 0 (N2V2) vs Phase 2 (N2N fw=2).

Two figures per subject:
  - <subj>_compare_meantime.png : axial / coronal / sagittal of TIME-MEAN PET
  - <subj>_compare_perframe.png : same views at mid-uptake frame (frame 8)

PET activity display range = 5th–95th percentile of body voxels (no
bladder dominance). All variants use the SAME window for a fair visual.
"""
import os
import numpy as np
import nibabel as nib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.ndimage import binary_opening, binary_fill_holes, label

OUT_DIR = "results/comparison_denoising"
os.makedirs(OUT_DIR, exist_ok=True)


def find_pet(subj):
    for d in ("train", "test"):
        p = f"../n2v/data/senescence/pet/{d}/{subj}.nii.gz"
        if os.path.exists(p):
            return p
    return None


def body_mask_no_bladder(vol3d):
    body = vol3d > np.percentile(vol3d[vol3d > 0], 50)
    body = binary_opening(body, iterations=2)
    lab, n = label(body)
    if n == 0: return body
    sizes = np.bincount(lab.ravel()); sizes[0] = 0
    body = lab == int(sizes.argmax())
    body = binary_fill_holes(body)
    # Drop bottom 15% in k (bladder zone)
    keep = int(vol3d.shape[2] * 0.15)
    body[..., :keep] = False
    return body


def render_one(subj, frame_index=None):
    """Generate one comparison figure for a subject.
       frame_index=None → use time-mean. Else use that specific frame."""
    pet_path = find_pet(subj)
    if pet_path is None: return None
    pet4d = np.asarray(nib.load(pet_path).dataobj, dtype=np.float32)
    p0_path = f"results/n2v2_clinical/pet/{subj}.nii.gz"
    p2_path = f"results/phase2_batch/pet/{subj}.nii.gz"
    p4_path = f"results/phase4_mr_guided/pet/{subj}.nii.gz"
    p5_path = f"results/paper_oneshot_batch/pet/{subj}_oneshot.nii.gz"
    p5b_path = f"results/paper_oneshot_pervox/pet/{subj}_oneshot_pervox.nii.gz"
    p0 = np.asarray(nib.load(p0_path).dataobj, dtype=np.float32) if os.path.exists(p0_path) else None
    p2 = np.asarray(nib.load(p2_path).dataobj, dtype=np.float32) if os.path.exists(p2_path) else None
    p4 = np.asarray(nib.load(p4_path).dataobj, dtype=np.float32) if os.path.exists(p4_path) else None
    p5 = np.asarray(nib.load(p5_path).dataobj, dtype=np.float32) if os.path.exists(p5_path) else None
    p5b = np.asarray(nib.load(p5b_path).dataobj, dtype=np.float32) if os.path.exists(p5b_path) else None

    if frame_index is None:
        inp = pet4d.mean(-1)
        if p0 is not None: p0 = p0.mean(-1)
        if p2 is not None: p2 = p2.mean(-1)
        if p4 is not None: p4 = p4.mean(-1)
        if p5 is not None: p5 = p5.mean(-1)
        if p5b is not None: p5b = p5b.mean(-1)
        suffix = "meantime"
    else:
        inp = pet4d[..., frame_index]
        if p0 is not None: p0 = p0[..., frame_index]
        if p2 is not None: p2 = p2[..., frame_index]
        if p4 is not None: p4 = p4[..., frame_index]
        if p5 is not None: p5 = p5[..., frame_index]
        if p5b is not None: p5b = p5b[..., frame_index]
        suffix = f"frame{frame_index:02d}"

    # Body slice indices (centre on torso, exclude bladder)
    body = body_mask_no_bladder(inp)
    ys, xs, zs = np.where(body)
    if len(ys) == 0:
        return None
    i_mid = int(np.median(ys))
    j_mid = int(np.median(xs))
    k_mid = int(np.median(zs))

    # Shared display range based on input body voxels
    vmin, vmax = np.percentile(inp[body], (5, 95))

    variants = [("Input", inp)]
    if p0 is not None: variants.append(("Phase 0 (N2V2)", p0))
    if p2 is not None: variants.append(("Phase 2 (N2N fw=2)", p2))
    if p4 is not None: variants.append(("Phase 4 (MR-guided N2N)", p4))
    if p5 is not None: variants.append(("Phase 5 (DPS scalar K)", p5))
    if p5b is not None: variants.append(("Phase 5b (DPS per-voxel K)", p5b))

    fig, axes = plt.subplots(3, len(variants), figsize=(4.5 * len(variants), 12))
    for ri, (view, get) in enumerate([
        ("Axial",    lambda v: v[:, :, k_mid].T),
        ("Coronal",  lambda v: v[:, j_mid, :].T),
        ("Sagittal", lambda v: v[i_mid, :, :].T),
    ]):
        for ci, (name, vol) in enumerate(variants):
            ax = axes[ri, ci] if len(variants) > 1 else axes[ri]
            sl = get(vol)
            ax.imshow(sl, cmap="gray", vmin=vmin, vmax=vmax, origin="lower")
            if ri == 0:
                ax.set_title(name, fontsize=11)
            if ci == 0:
                ax.set_ylabel(view, fontsize=11)
            ax.set_xticks([]); ax.set_yticks([])
    label = "time-mean" if frame_index is None else f"frame {frame_index} (mid-uptake)"
    fig.suptitle(f"Subject {subj} — PET denoising comparison ({label})",
                  fontsize=12)
    plt.tight_layout()
    out = f"{OUT_DIR}/{subj}_compare_{suffix}.png"
    plt.savefig(out, dpi=120, bbox_inches="tight")
    plt.close(fig)
    print(f"saved {out}")
    return out


def main():
    for s in [f"{i:03d}" for i in range(1, 11)]:
        render_one(s, frame_index=None)        # time-mean
        render_one(s, frame_index=8)           # mid-uptake frame
    print("\nAll comparison PNGs written to", OUT_DIR)


if __name__ == "__main__":
    main()
