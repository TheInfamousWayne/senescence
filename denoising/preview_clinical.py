#!/usr/bin/env python3
"""
Side-by-side coronal + sagittal preview of (input, denoised) for each clinical subject.

For 4D PET (time series), the displayed volume is the mean over time.
The orientation is read from the NIfTI affine (axis codes), so coronal and
sagittal are picked correctly regardless of axis order. Voxel zooms are used
to set the matplotlib aspect so anisotropic PET slices aren't squished.

Usage:
  python preview_clinical.py \
      --input_root ../n2v/data/senescence \
      --output_root results/n2v2_clinical \
      --modality pet \
      --out_dir results/previews
"""

import argparse
import glob
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import nibabel as nib
import numpy as np


def load_3d(path):
    """Return (data 3D float32, affine, zooms[xyz]). 4D volumes are time-meaned."""
    img = nib.load(path)
    data = np.asarray(img.dataobj, dtype=np.float32)
    if data.ndim == 4:
        data = data.mean(axis=-1)
    zooms = img.header.get_zooms()[:3]
    return data, img.affine, zooms


def axis_for_code(axcodes, target):
    """Find which axis (0/1/2) carries L/R, A/P, or S/I."""
    pair = {"L": "R", "R": "L", "A": "P", "P": "A", "S": "I", "I": "S"}
    for i, c in enumerate(axcodes):
        if c == target or c == pair.get(target):
            return i, (c == target)  # axis index, whether direction matches target
    raise ValueError(f"axis code {target} not in {axcodes}")


def take_slice(vol, axis, idx):
    """Return a 2D slice taken along `axis` at index `idx`."""
    sl = np.take(vol, idx, axis=axis)
    return sl


def orient_for_display(sl, axes_info, view):
    """
    Reorient a 2D slice so it follows display conventions:
      - axial:    rows = A→P (anterior on top),    cols = L→R
      - coronal:  rows = S→I (superior on top),    cols = L→R
      - sagittal: rows = S→I (superior on top),    cols = A→P
    `view` is one of "axial", "coronal", "sagittal".
    """
    axcodes, sliced_axis = axes_info
    remaining = [i for i in range(3) if i != sliced_axis]

    targets = {
        "axial":    ("A", "L"),  # (row code at top, col code at left)
        "coronal":  ("S", "L"),
        "sagittal": ("S", "A"),
    }
    row_code, col_code = targets[view]
    pair = {"L": "R", "R": "L", "A": "P", "P": "A", "S": "I", "I": "S"}

    # sl axis 0 currently corresponds to axcodes[remaining[0]],
    # sl axis 1 to axcodes[remaining[1]].
    code0, code1 = axcodes[remaining[0]], axcodes[remaining[1]]

    if code0 in (row_code, pair[row_code]):
        row_actual, col_actual = code0, code1
    else:
        sl = sl.T
        row_actual, col_actual = code1, code0

    if row_actual != row_code:
        sl = sl[::-1]
    if col_actual != col_code:
        sl = sl[:, ::-1]
    return sl


def aspect_for(zooms_yx):
    """matplotlib aspect = pixel_height/pixel_width (mm)."""
    h, w = zooms_yx
    if w == 0 or h == 0:
        return 1.0
    return h / w


def render_subject(in_path, out_path, png_path, robust=True):
    in_data, in_aff, in_zooms = load_3d(in_path)
    out_data, _, _ = load_3d(out_path)
    axcodes = nib.aff2axcodes(in_aff)

    ax_axis, _  = axis_for_code(axcodes, "S")  # axial slices through S-I axis
    cor_axis, _ = axis_for_code(axcodes, "A")  # coronal slices through A-P axis
    sag_axis, _ = axis_for_code(axcodes, "L")  # sagittal slices through L-R axis

    # Use intensity-weighted center-of-mass for slice picking — PET subjects
    # sit anywhere in the FOV, not always centered.
    def com_index(vol, axis):
        proj = vol.sum(axis=tuple(i for i in range(3) if i != axis))
        if proj.sum() <= 0:
            return vol.shape[axis] // 2
        idx = int(np.round((np.arange(proj.size) * proj).sum() / proj.sum()))
        return max(0, min(vol.shape[axis] - 1, idx))

    ax_idx  = com_index(in_data, ax_axis)
    cor_idx = com_index(in_data, cor_axis)
    sag_idx = com_index(in_data, sag_axis)

    in_ax  = orient_for_display(take_slice(in_data,  ax_axis,  ax_idx),  (axcodes, ax_axis),  "axial")
    out_ax = orient_for_display(take_slice(out_data, ax_axis,  ax_idx),  (axcodes, ax_axis),  "axial")
    in_cor = orient_for_display(take_slice(in_data,  cor_axis, cor_idx), (axcodes, cor_axis), "coronal")
    out_cor = orient_for_display(take_slice(out_data, cor_axis, cor_idx), (axcodes, cor_axis), "coronal")
    in_sag = orient_for_display(take_slice(in_data,  sag_axis, sag_idx), (axcodes, sag_axis), "sagittal")
    out_sag = orient_for_display(take_slice(out_data, sag_axis, sag_idx), (axcodes, sag_axis), "sagittal")

    # Common intensity scale per modality (use input robust range)
    if robust:
        nz = in_data[in_data > 0]
        if nz.size:
            vmin, vmax = np.percentile(nz, (1, 99))
        else:
            vmin, vmax = float(in_data.min()), float(in_data.max())
    else:
        vmin, vmax = float(in_data.min()), float(in_data.max())

    # Aspect = pixel_height_mm / pixel_width_mm. Row/col axes depend on view:
    #   axial:    rows A/P, cols L/R
    #   coronal:  rows S/I, cols L/R
    #   sagittal: rows S/I, cols A/P
    def code_to_axis(code):
        return next(i for i in range(3) if axcodes[i] in (code, {"L":"R","R":"L","A":"P","P":"A","S":"I","I":"S"}[code]))

    def aspect_for_view(view):
        rc = {"axial": ("A", "L"), "coronal": ("S", "L"), "sagittal": ("S", "A")}
        rcode, ccode = rc[view]
        return in_zooms[code_to_axis(rcode)] / in_zooms[code_to_axis(ccode)]

    ax_aspect  = aspect_for_view("axial")
    cor_aspect = aspect_for_view("coronal")
    sag_aspect = aspect_for_view("sagittal")

    fig, axes = plt.subplots(2, 3, figsize=(13, 8))
    cmap = "gray"
    panels = [
        (axes[0, 0], in_ax,   "Input — Axial",      ax_aspect),
        (axes[0, 1], in_cor,  "Input — Coronal",    cor_aspect),
        (axes[0, 2], in_sag,  "Input — Sagittal",   sag_aspect),
        (axes[1, 0], out_ax,  "Denoised — Axial",   ax_aspect),
        (axes[1, 1], out_cor, "Denoised — Coronal", cor_aspect),
        (axes[1, 2], out_sag, "Denoised — Sagittal", sag_aspect),
    ]
    for ax, img, title, asp in panels:
        ax.imshow(img, cmap=cmap, vmin=vmin, vmax=vmax, aspect=asp)
        ax.set_title(title, fontsize=10)
        ax.axis("off")

    fig.suptitle(os.path.basename(png_path).replace(".png", ""), fontsize=12)
    plt.tight_layout()
    os.makedirs(os.path.dirname(os.path.abspath(png_path)), exist_ok=True)
    plt.savefig(png_path, dpi=130, bbox_inches="tight")
    plt.close(fig)


def find_input(input_root, modality, subject_id):
    for split in ("train", "test", "val"):
        cand = os.path.join(input_root, modality, split, f"{subject_id}.nii.gz")
        if os.path.exists(cand):
            return cand
    return None


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input_root",  default="../n2v/data/senescence")
    parser.add_argument("--output_root", default="results/n2v2_clinical")
    parser.add_argument("--modality", choices=["pet", "mri", "both"], default="both")
    parser.add_argument("--out_dir", default="results/previews")
    args = parser.parse_args()

    modalities = ["pet", "mri"] if args.modality == "both" else [args.modality]

    for mod in modalities:
        out_dir = os.path.join(args.output_root, mod)
        files = sorted(glob.glob(os.path.join(out_dir, "*.nii.gz")))
        print(f"\n[{mod}] {len(files)} subjects")
        for out_path in files:
            subj = os.path.basename(out_path).replace(".nii.gz", "")
            in_path = find_input(args.input_root, mod, subj)
            if in_path is None:
                print(f"  {subj}: missing input, skipping")
                continue
            png_path = os.path.join(args.out_dir, mod, f"{subj}.png")
            try:
                render_subject(in_path, out_path, png_path)
                print(f"  {subj} → {png_path}")
            except Exception as e:
                print(f"  {subj}: ERROR {e}")


if __name__ == "__main__":
    main()
