#!/usr/bin/env python3
"""Phase 4 quantification metrics — does the noise reduction preserve the
quantities a PET investigator actually cares about?

Without ground truth (in-vivo subjects, no plasma input), we focus on
metrics that are computable from the 4D volume alone:

1. **CV in a uniform soft-tissue ROI** (background muscle/liver). The
   denoiser should *decrease* CV. If CV drops while the ROI *mean* is
   preserved, the noise reduction is genuine — not just from blurring.
   ROI is defined automatically as the largest spatially-connected
   region whose time-mean intensity is within an "interquartile body"
   band (excludes hot spots and air).

2. **Per-frame TAC preservation in the ROI**. We plot the time-activity
   curve and report (a) max relative-mean deviation across frames and
   (b) integrated activity (AUC) ratio versus input. AUC ratio ≠ 1 → the
   denoiser changed total counts.

3. **Per-frame global body-mean and body-std**. Quick summary table.

4. **Per-frame voxel-wise correlation** with input — measures how much
   the local structure is preserved (should stay >0.9; if it drops the
   denoiser is hallucinating).

Outputs a JSON of all metrics and a PNG showing the TACs side-by-side.
"""

import argparse
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import nibabel as nib
import numpy as np
from scipy.ndimage import binary_erosion, label


def load4d(path):
    img = nib.load(path)
    return np.asarray(img.dataobj, dtype=np.float32), img.affine


def soft_tissue_roi(time_mean):
    """Largest connected region inside the body with intensity in the
    inter-quartile band of body voxels (excludes hot spots and air).
    Eroded by 1 voxel to avoid partial-volume edges."""
    body = time_mean > np.percentile(time_mean[time_mean > 0], 40)
    if not body.any():
        return body
    q25, q75 = np.percentile(time_mean[body], (25, 75))
    band = body & (time_mean >= q25) & (time_mean <= q75)
    labeled, n = label(band)
    if n == 0:
        return band
    sizes = np.bincount(labeled.ravel()); sizes[0] = 0
    largest = labeled == int(sizes.argmax())
    eroded = binary_erosion(largest, iterations=1)
    return eroded if eroded.any() else largest


def compute_metrics(vol4d, roi3d, body3d, label_name):
    T = vol4d.shape[-1]
    out = {
        "name": label_name,
        "roi_voxels": int(roi3d.sum()),
        "body_voxels": int(body3d.sum()),
        "per_frame": [],
    }
    for t in range(T):
        f = vol4d[..., t]
        roi_v = f[roi3d]
        body_v = f[body3d]
        mu = float(roi_v.mean())
        sd = float(roi_v.std())
        out["per_frame"].append({
            "frame": t,
            "roi_mean": mu,
            "roi_std": sd,
            "roi_cv": sd / mu if mu > 1e-8 else float("nan"),
            "body_mean": float(body_v.mean()),
            "body_std":  float(body_v.std()),
            "total_counts": float(f.sum()),
        })
    return out


def correlation_per_frame(a4d, b4d, mask3d):
    T = a4d.shape[-1]
    cors = []
    idx = np.where(mask3d)
    for t in range(T):
        x = a4d[..., t][idx].ravel()
        y = b4d[..., t][idx].ravel()
        x = x - x.mean(); y = y - y.mean()
        d = (np.sqrt((x * x).sum()) * np.sqrt((y * y).sum()))
        cors.append(float((x * y).sum() / d) if d > 1e-8 else float("nan"))
    return cors


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--subject", required=True)
    p.add_argument("--input", required=True)
    p.add_argument("--variants", required=True,
                   help="comma list of name:path pairs, e.g. P0:foo.nii,P2:bar.nii")
    p.add_argument("--out_json", required=True)
    p.add_argument("--out_png", required=True)
    args = p.parse_args()

    inp4d, _ = load4d(args.input)
    T = inp4d.shape[-1]
    time_mean = inp4d.mean(-1)

    body = time_mean > np.percentile(time_mean[time_mean > 0], 40)
    roi = soft_tissue_roi(time_mean)
    print(f"[ROI] soft-tissue voxels: {roi.sum():,} / body {body.sum():,}")

    variants = [("Input", inp4d)]
    for spec in args.variants.split(","):
        name, path = spec.split(":")
        v, _ = load4d(path)
        variants.append((name.strip(), v))

    all_metrics = []
    correlations = {}
    for name, vol in variants:
        m = compute_metrics(vol, roi, body, name)
        all_metrics.append(m)
        if name != "Input":
            correlations[name] = correlation_per_frame(inp4d, vol, body)

    # AUC ratio for the ROI mean over time, per variant vs input
    input_tac = np.array([f["roi_mean"] for f in all_metrics[0]["per_frame"]])
    summary = {"subject": args.subject, "metrics": all_metrics,
               "correlations": correlations,
               "auc_ratios": {}, "mean_cv": {}, "max_tac_bias": {}}
    for m in all_metrics:
        name = m["name"]
        tac = np.array([f["roi_mean"] for f in m["per_frame"]])
        cv  = np.array([f["roi_cv"]   for f in m["per_frame"]])
        summary["auc_ratios"][name]    = float(tac.sum() / max(input_tac.sum(), 1e-8))
        summary["mean_cv"][name]       = float(np.nanmean(cv))
        summary["max_tac_bias"][name]  = float(np.nanmax(np.abs(tac - input_tac) / np.where(input_tac > 1e-8, input_tac, 1)))

    print()
    print(f"{'variant':<15} | {'mean CV':>10} | {'AUC ratio':>10} | {'max |TAC bias|':>14}")
    for name in summary["mean_cv"]:
        print(f"{name:<15} | {summary['mean_cv'][name]:>10.4f} | "
              f"{summary['auc_ratios'][name]:>10.4f} | "
              f"{summary['max_tac_bias'][name]:>14.2%}")
    print()
    print("per-frame voxelwise correlation with input (mean across frames):")
    for name, cors in correlations.items():
        print(f"  {name:<12} {np.mean(cors):.4f} (min {min(cors):.4f})")

    # Plot TAC + CV
    fig, ax = plt.subplots(1, 2, figsize=(14, 5))
    frames = np.arange(T)
    for m in all_metrics:
        tac = [f["roi_mean"] for f in m["per_frame"]]
        cv  = [f["roi_cv"]   for f in m["per_frame"]]
        ls = "-" if m["name"] == "Input" else "--"
        ax[0].plot(frames, tac, ls, marker="o", label=m["name"])
        ax[1].plot(frames, cv,  ls, marker="o", label=m["name"])
    ax[0].set_xlabel("frame"); ax[0].set_ylabel("ROI mean (counts)")
    ax[0].set_title("Time-Activity Curve in soft-tissue ROI"); ax[0].legend()
    ax[1].set_xlabel("frame"); ax[1].set_ylabel("ROI CV (std/mean)")
    ax[1].set_title("ROI CV per frame (lower = better)"); ax[1].legend()
    fig.suptitle(f"Phase 4 quantification — subject {args.subject}", fontsize=13)
    plt.tight_layout()
    os.makedirs(os.path.dirname(os.path.abspath(args.out_png)), exist_ok=True)
    plt.savefig(args.out_png, dpi=130, bbox_inches="tight")
    plt.close(fig)
    print(f"saved {args.out_png}")

    os.makedirs(os.path.dirname(os.path.abspath(args.out_json)), exist_ok=True)
    with open(args.out_json, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"saved {args.out_json}")


if __name__ == "__main__":
    main()
