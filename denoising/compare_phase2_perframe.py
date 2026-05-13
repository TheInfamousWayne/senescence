#!/usr/bin/env python3
"""Per-frame comparison: input vs Phase 0 vs Phase 2 for selected frames.

Time-mean averages out a lot of noise across 16 frames, hiding the
per-frame denoising gain. Here we show one mid frame to make Phase 2's
N2N supervision benefit visible.
"""

import argparse
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import nibabel as nib
import numpy as np

from preview_clinical import axis_for_code, take_slice, orient_for_display


def com_index(vol, axis):
    proj = vol.sum(axis=tuple(i for i in range(3) if i != axis))
    if proj.sum() <= 0:
        return vol.shape[axis] // 2
    return max(0, min(vol.shape[axis] - 1,
                      int(np.round((np.arange(proj.size) * proj).sum() / proj.sum()))))


def aspect_for_view(view, axcodes, zooms):
    rc = {"axial": ("A", "L"), "coronal": ("S", "L"), "sagittal": ("S", "A")}
    rcode, ccode = rc[view]
    pair = {"L": "R", "R": "L", "A": "P", "P": "A", "S": "I", "I": "S"}
    def ax(code):
        return next(i for i in range(3) if axcodes[i] in (code, pair[code]))
    return zooms[ax(rcode)] / zooms[ax(ccode)]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--input", required=True, help="4D PET input")
    p.add_argument("--phase0", required=True, help="4D Phase 0 output")
    p.add_argument("--phase2", required=True, help="4D Phase 2 output")
    p.add_argument("--frames", default="4,8,12", help="Comma-sep frame indices")
    p.add_argument("--out_png", required=True)
    args = p.parse_args()

    inp = nib.load(args.input)
    aff = inp.affine
    zooms = inp.header.get_zooms()[:3]
    axcodes = nib.aff2axcodes(aff)
    inp4d = np.asarray(inp.dataobj, dtype=np.float32)
    p0_4d = np.asarray(nib.load(args.phase0).dataobj, dtype=np.float32)
    p2_4d = np.asarray(nib.load(args.phase2).dataobj, dtype=np.float32)

    mt = inp4d.mean(-1)
    ax_axis,  _ = axis_for_code(axcodes, "S")
    cor_axis, _ = axis_for_code(axcodes, "A")
    sag_axis, _ = axis_for_code(axcodes, "L")
    indices = {
        "axial":    (ax_axis,  com_index(mt, ax_axis)),
        "coronal":  (cor_axis, com_index(mt, cor_axis)),
        "sagittal": (sag_axis, com_index(mt, sag_axis)),
    }

    frames = [int(f) for f in args.frames.split(",")]

    # Per-frame display range (each frame has very different intensity)
    fig, axes = plt.subplots(len(frames) * 3, 3, figsize=(14, 6 * len(frames)))
    for fi, t in enumerate(frames):
        vols = [inp4d[..., t], p0_4d[..., t], p2_4d[..., t]]
        nz = vols[0][vols[0] > 0]
        vmin, vmax = (np.percentile(nz, (1, 99)) if nz.size else
                      (float(vols[0].min()), float(vols[0].max())))
        cols = [f"Input f{t}", f"Phase 0 f{t}", f"Phase 2 f{t}"]

        for ri, view in enumerate(("axial", "coronal", "sagittal")):
            ax_idx, slice_idx = indices[view]
            asp = aspect_for_view(view, axcodes, zooms)
            ref_sl = orient_for_display(take_slice(vols[0], ax_idx, slice_idx),
                                        (axcodes, ax_idx), view)
            if (ref_sl > 0).any():
                mask_sl = ref_sl > np.percentile(ref_sl[ref_sl > 0], 5)
                ys, xs = np.where(mask_sl)
                pad = 8
                y0, y1 = max(0, ys.min() - pad), min(ref_sl.shape[0], ys.max() + pad)
                x0, x1 = max(0, xs.min() - pad), min(ref_sl.shape[1], xs.max() + pad)
            else:
                y0, y1, x0, x1 = 0, ref_sl.shape[0], 0, ref_sl.shape[1]

            row = fi * 3 + ri
            for ci, vol in enumerate(vols):
                sl = take_slice(vol, ax_idx, slice_idx)
                sl = orient_for_display(sl, (axcodes, ax_idx), view)[y0:y1, x0:x1]
                ax = axes[row, ci] if len(frames) > 1 else axes[ri, ci]
                ax.imshow(sl, cmap="gray", vmin=vmin, vmax=vmax, aspect=asp)
                if ri == 0:
                    ax.set_title(cols[ci], fontsize=11)
                if ci == 0:
                    ax.set_ylabel(f"f{t} · {view}", fontsize=10)
                ax.set_xticks([]); ax.set_yticks([])

    fig.suptitle("Per-frame PET denoising (Phase 2 N2N vs Phase 0 N2V2)", fontsize=13)
    plt.tight_layout()
    os.makedirs(os.path.dirname(os.path.abspath(args.out_png)), exist_ok=True)
    plt.savefig(args.out_png, dpi=130, bbox_inches="tight")
    plt.close(fig)
    print(f"saved {args.out_png}")


if __name__ == "__main__":
    main()
