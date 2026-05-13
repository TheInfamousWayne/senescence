#!/usr/bin/env python3
"""Organ-level TAC benchmark using manually-segmented ROIs from
`Mouse Experiments/.../dicoms/roi_pet/<subj>/<organ>.csv`.

The CSVs were drawn at 0.25mm isotropic resolution (probably against an
upsampled, MR-coregistered PET in VivoQuant). We only use them to define
which *native* PET voxels belong to each organ, then sample the TAC from
the actual NIfTI volumes (input / Phase 0 / Phase 2 variants).

Metrics per organ:
  - per-frame ROI mean (TAC)
  - AUC of TAC across frames (gold-standard: input TAC)
  - max relative deviation across frames
  - CV per frame (signal frames only)
"""

import argparse
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import nibabel as nib
import numpy as np


ORGANS = ("liver", "muscle", "kidney", "tumor", "intestine", "blood")


def parse_roi_coords(path, frame_index=1):
    """Return Nx3 array of world coords (mm) from one organ CSV frame.

    CSV coords are in DICOM-LPS frame. Convert to RAS by negating x and y
    so they apply correctly to NIfTI RAS-derived affines. (Verified
    per-voxel sample match = 1.0000 vs csv values for every organ/subject.)
    """
    coords = []
    inside = False
    target = f"Frame:, {frame_index},"
    with open(path) as f:
        for line in f:
            line = line.strip()
            if line.startswith("Frame:,"):
                inside = line.startswith(target); continue
            if not inside or not line: continue
            parts = line.split(",")
            if len(parts) < 4: continue
            try:
                coords.append([float(p) for p in parts[:3]])
            except ValueError:
                continue
    out = np.asarray(coords)
    if out.size:
        out[:, 0] *= -1
        out[:, 1] *= -1
    return out


def build_native_mask(coords_mm, nifti_shape, inv_aff):
    """Map 0.25mm-grid CSV coords → unique native voxel indices → 3D mask."""
    homog = np.c_[coords_mm, np.ones(len(coords_mm))]
    vox = np.round(inv_aff @ homog.T).astype(int).T
    i, j, k = vox[:, 0], vox[:, 1], vox[:, 2]
    valid = ((i >= 0) & (i < nifti_shape[0]) &
             (j >= 0) & (j < nifti_shape[1]) &
             (k >= 0) & (k < nifti_shape[2]))
    keys = i[valid] * nifti_shape[1] * nifti_shape[2] + j[valid] * nifti_shape[2] + k[valid]
    keys = np.unique(keys)
    mask = np.zeros(nifti_shape[:3], dtype=bool)
    mask.ravel()[keys] = True
    return mask, valid.sum()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--subject", required=True)
    p.add_argument("--roi_dir", required=True,
                   help="e.g. .../dicoms/roi_pet/007")
    p.add_argument("--input", required=True)
    p.add_argument("--variants", required=True,
                   help="comma list name:path, e.g. P0:foo.nii,P2:bar.nii")
    p.add_argument("--out_json", required=True)
    p.add_argument("--out_png", required=True)
    args = p.parse_args()

    img = nib.load(args.input)
    inp4d = np.asarray(img.dataobj, dtype=np.float32)
    aff = img.affine; inv_aff = np.linalg.inv(aff)
    T = inp4d.shape[-1]

    print(f"Input shape {inp4d.shape}, range [{inp4d.min():.1f},{inp4d.max():.1f}]")

    # Variants
    vols = {"Input": inp4d}
    for spec in args.variants.split(","):
        name, path = spec.split(":")
        vols[name.strip()] = np.asarray(nib.load(path).dataobj, dtype=np.float32)

    # Per organ: load mask, compute TAC for each variant
    out = {"subject": args.subject, "organs": {}}
    figs_n = sum(1 for o in ORGANS
                 if os.path.exists(os.path.join(args.roi_dir, f"{o}.csv")))
    fig, axes = plt.subplots(2, (figs_n + 1) // 2, figsize=(6 * ((figs_n + 1)//2), 8))
    axes = axes.ravel() if figs_n > 1 else [axes]

    plot_i = 0
    for organ in ORGANS:
        path = os.path.join(args.roi_dir, f"{organ}.csv")
        if not os.path.exists(path): continue
        coords = parse_roi_coords(path, frame_index=1)
        mask, nvalid = build_native_mask(coords, inp4d.shape, inv_aff)
        nv = int(mask.sum())
        if nv == 0:
            print(f"  {organ:<10}  empty mask, skipping"); continue

        tacs = {}
        for name, vol in vols.items():
            tac = []
            for t in range(T):
                vals = vol[..., t][mask]
                tac.append({"mean": float(vals.mean()),
                            "std":  float(vals.std()),
                            "cv":   float(vals.std() / max(vals.mean(), 1e-8))})
            tacs[name] = tac

        # AUC and TAC deviation
        input_tac = np.array([f["mean"] for f in tacs["Input"]])
        organ_summary = {"voxels": nv, "raw_coords": int(len(coords)),
                         "tacs": tacs, "auc_ratio": {}, "max_dev": {},
                         "mean_cv_signal": {}}
        # Define signal frames: input mean >= 20% of max
        mx = input_tac.max(); good = np.where(input_tac >= 0.2 * mx)[0]
        in_auc = input_tac[good].sum() if good.size else input_tac.sum()
        for name, tac in tacs.items():
            arr = np.array([f["mean"] for f in tac])
            cv = np.array([f["cv"] for f in tac])
            auc = arr[good].sum() if good.size else arr.sum()
            dev = float(np.max(np.abs(arr - input_tac) /
                               np.where(input_tac > 1e-6, input_tac, 1)))
            organ_summary["auc_ratio"][name]      = float(auc / max(in_auc, 1e-8))
            organ_summary["max_dev"][name]        = dev
            organ_summary["mean_cv_signal"][name] = float(cv[good].mean() if good.size else cv.mean())
        out["organs"][organ] = organ_summary

        # Plot
        ax = axes[plot_i]
        frames = np.arange(T)
        for name, tac in tacs.items():
            arr = [f["mean"] for f in tac]
            ls = "-" if name == "Input" else "--"
            ax.plot(frames, arr, ls, marker="o", label=name)
        ax.set_title(f"{organ}  (n={nv} native voxels)")
        ax.set_xlabel("frame"); ax.set_ylabel("activity (Bq/mL)")
        ax.legend(fontsize=8)
        plot_i += 1

        print(f"  {organ:<10}  n={nv:>5}  AUC_ratio:  " +
              "  ".join(f"{k}={v:.3f}" for k, v in organ_summary["auc_ratio"].items()))

    for k in range(plot_i, len(axes)):
        axes[k].set_visible(False)
    fig.suptitle(f"Per-organ TAC — subject {args.subject}", fontsize=13)
    plt.tight_layout()
    os.makedirs(os.path.dirname(os.path.abspath(args.out_png)), exist_ok=True)
    plt.savefig(args.out_png, dpi=130, bbox_inches="tight")
    plt.close(fig)
    print(f"saved {args.out_png}")

    os.makedirs(os.path.dirname(os.path.abspath(args.out_json)), exist_ok=True)
    with open(args.out_json, "w") as f:
        json.dump(out, f, indent=2)
    print(f"saved {args.out_json}")


if __name__ == "__main__":
    main()
