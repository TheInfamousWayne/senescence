#!/usr/bin/env python3
"""MR denoising comparison: Input vs Phase 0 (N2V2) vs Phase 6 (Neighbor2Neighbor).

If Phase 6 outputs are not yet present, the script just shows
Input vs Phase 0 in two columns.

Output: results/comparison_mri/<subj>_compare.png   (one per subject)
"""
import os
import numpy as np
import nibabel as nib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

EXP = "/mount/ssd/datasets/Francisco/Mouse Experiments/2022-11-16-FrRe-Ise-22-02"
OUT_DIR = "results/comparison_mri"
os.makedirs(OUT_DIR, exist_ok=True)


def render_subject(subj):
    mr_path = f"{EXP}/nifti/mri/{subj}/{subj}.nii.gz"
    p0_path = f"results/n2v2_clinical/mri/{subj}.nii.gz"
    p6_path = f"results/phase6_mri_n2n/mri/{subj}.nii.gz"

    if not os.path.exists(mr_path):
        print(f"[{subj}] missing input MR"); return None

    inp = np.asarray(nib.load(mr_path).dataobj, dtype=np.float32)
    variants = [("Input", inp)]
    if os.path.exists(p0_path):
        variants.append(("Phase 0 (N2V2)",
                         np.asarray(nib.load(p0_path).dataobj, dtype=np.float32)))
    # Phase 6 (Neighbor2Neighbor) was tested but oversmoothed beyond utility on
    # this MR resolution — dropped from the report. Re-enable by uncommenting.
    # if os.path.exists(p6_path):
    #     variants.append(("Phase 6 (N2 Neighbor2Neighbor)",
    #                      np.asarray(nib.load(p6_path).dataobj, dtype=np.float32)))

    body = inp > np.percentile(inp[inp > 0], 30)
    ys, xs, zs = np.where(body)
    if len(ys) == 0: return None
    i_mid = int(np.median(ys))
    j_mid = int(np.median(xs))
    k_mid = int(np.median(zs))

    vmin, vmax = np.percentile(inp[body], (5, 95))

    fig, axes = plt.subplots(3, len(variants), figsize=(4.5 * len(variants), 12))
    for ri, (view, get) in enumerate([
        ("Axial",    lambda v: v[:, :, k_mid].T),
        ("Coronal",  lambda v: v[:, j_mid, :].T),
        ("Sagittal", lambda v: v[i_mid, :, :].T),
    ]):
        for ci, (name, vol) in enumerate(variants):
            ax = axes[ri, ci] if len(variants) > 1 else axes[ri]
            ax.imshow(get(vol), cmap="gray", vmin=vmin, vmax=vmax, origin="lower")
            if ri == 0: ax.set_title(name, fontsize=11)
            if ci == 0: ax.set_ylabel(view, fontsize=11)
            ax.set_xticks([]); ax.set_yticks([])

    fig.suptitle(f"Subject {subj} — MR denoising comparison", fontsize=12)
    plt.tight_layout()
    out = f"{OUT_DIR}/{subj}_compare.png"
    plt.savefig(out, dpi=120, bbox_inches="tight")
    plt.close(fig)
    print(f"saved {out}  ({len(variants)} variants)")
    return out


def main():
    for s in [f"{i:03d}" for i in range(1, 11)]:
        render_subject(s)


if __name__ == "__main__":
    main()
