#!/usr/bin/env python3
"""5-way preview: input | Phase 0 | Phase 1 | Phase 1.5 (median TTA) | Phase 2 (N2N)
Three views (axial, coronal, sagittal), centred on the rodent."""

import argparse
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import nibabel as nib
import numpy as np

from preview_clinical import load_3d, axis_for_code, take_slice, orient_for_display


def com_index(vol, axis):
    proj = vol.sum(axis=tuple(i for i in range(3) if i != axis))
    if proj.sum() <= 0:
        return vol.shape[axis] // 2
    idx = int(np.round((np.arange(proj.size) * proj).sum() / proj.sum()))
    return max(0, min(vol.shape[axis] - 1, idx))


def aspect_for_view(view, axcodes, zooms):
    rc = {"axial": ("A", "L"), "coronal": ("S", "L"), "sagittal": ("S", "A")}
    rcode, ccode = rc[view]
    pair = {"L": "R", "R": "L", "A": "P", "P": "A", "S": "I", "I": "S"}
    def ax(code):
        return next(i for i in range(3) if axcodes[i] in (code, pair[code]))
    return zooms[ax(rcode)] / zooms[ax(ccode)]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--subject", required=True)
    p.add_argument("--modality", default="pet")
    p.add_argument("--input", required=True)
    p.add_argument("--phase0", required=True)
    p.add_argument("--phase1", required=True)
    p.add_argument("--phase15", required=True)
    p.add_argument("--phase2", required=True)
    p.add_argument("--out_png", required=True)
    args = p.parse_args()

    in_vol, in_aff, in_zooms = load_3d(args.input)
    p0_vol, *_  = load_3d(args.phase0)
    p1_vol, *_  = load_3d(args.phase1)
    p15_vol, *_ = load_3d(args.phase15)
    p2_vol, *_  = load_3d(args.phase2)
    axcodes = nib.aff2axcodes(in_aff)

    ax_axis,  _ = axis_for_code(axcodes, "S")
    cor_axis, _ = axis_for_code(axcodes, "A")
    sag_axis, _ = axis_for_code(axcodes, "L")
    indices = {
        "axial":    (ax_axis,  com_index(in_vol, ax_axis)),
        "coronal":  (cor_axis, com_index(in_vol, cor_axis)),
        "sagittal": (sag_axis, com_index(in_vol, sag_axis)),
    }

    nz = in_vol[in_vol > 0]
    vmin, vmax = (np.percentile(nz, (1, 99)) if nz.size else
                  (float(in_vol.min()), float(in_vol.max())))

    cols = ["Input", "Phase 0\n(N2V2)", "Phase 1\n(2.5D+SSIM)",
            "Phase 1.5\n(multi-orient + median TTA)",
            "Phase 2\n(Noise2Noise)"]
    vols = [in_vol, p0_vol, p1_vol, p15_vol, p2_vol]
    rows = ["axial", "coronal", "sagittal"]

    fig, axes = plt.subplots(3, 5, figsize=(24, 14))
    for ri, view in enumerate(rows):
        ax_idx, slice_idx = indices[view]
        asp = aspect_for_view(view, axcodes, in_zooms)
        ref_sl = orient_for_display(take_slice(in_vol, ax_idx, slice_idx),
                                    (axcodes, ax_idx), view)
        if (ref_sl > 0).any():
            mask_sl = ref_sl > np.percentile(ref_sl[ref_sl > 0], 5)
            ys, xs = np.where(mask_sl)
            pad = 8
            y0, y1 = max(0, ys.min() - pad), min(ref_sl.shape[0], ys.max() + pad)
            x0, x1 = max(0, xs.min() - pad), min(ref_sl.shape[1], xs.max() + pad)
        else:
            y0, y1 = 0, ref_sl.shape[0]
            x0, x1 = 0, ref_sl.shape[1]

        for ci, vol in enumerate(vols):
            sl = take_slice(vol, ax_idx, slice_idx)
            sl = orient_for_display(sl, (axcodes, ax_idx), view)
            sl = sl[y0:y1, x0:x1]
            ax = axes[ri, ci]
            ax.imshow(sl, cmap="gray", vmin=vmin, vmax=vmax, aspect=asp)
            if ri == 0:
                ax.set_title(cols[ci], fontsize=11)
            if ci == 0:
                ax.set_ylabel(view.capitalize(), fontsize=12)
            ax.set_xticks([]); ax.set_yticks([])

    fig.suptitle(f"{args.modality.upper()} {args.subject} — Phase 0 / 1 / 1.5 / 2 (time-mean)",
                 fontsize=14)
    plt.tight_layout()
    os.makedirs(os.path.dirname(os.path.abspath(args.out_png)), exist_ok=True)
    plt.savefig(args.out_png, dpi=130, bbox_inches="tight")
    plt.close(fig)
    print(f"saved {args.out_png}")


if __name__ == "__main__":
    main()
