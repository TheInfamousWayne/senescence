#!/usr/bin/env python3
"""Run per-organ TAC evaluation across all available phases for every
subject that has both the input PET and a denoised variant.

Uses LPS-corrected ROI csv coords. Outputs an aggregate table:
  per organ, mean (denoised/input) AUC ratio over signal frames,
  averaged across subjects.

Variants:
  P0  =  results/n2v2_clinical/pet/<subj>.nii.gz       (Phase 0, N2V2)
  P1  =  results/phase1/pet/<subj>.nii.gz              (Phase 1 — only 001, 007)
  P15 =  results/phase1_5/pet/<subj>.nii.gz            (Phase 1.5)
  P2  =  results/phase2_batch/pet/<subj>.nii.gz        (Phase 2 fw=2, all 10)
  P2_fw3 = results/phase2_fw3/pet/007.nii.gz           (only 007)
  P2_fw4 = results/phase2_fw4/pet/007.nii.gz           (only 007)
"""
import argparse
import json
import os
import numpy as np
import nibabel as nib

EXP = "/mount/ssd/datasets/Francisco/Mouse Experiments/2022-11-16-FrRe-Ise-22-02"
ORGANS = ["liver", "kidney", "tumor", "muscle", "intestine", "blood"]


def read_csv(subject, organ, frame=1):
    coords = []
    inside = False
    target = f"Frame:, {frame},"
    path = f"{EXP}/dicoms/roi_pet/{subject}/{organ}.csv"
    if not os.path.exists(path):
        return np.zeros((0, 3))
    with open(path) as f:
        for line in f:
            line = line.strip()
            if line.startswith("Frame:,"):
                inside = line.startswith(target); continue
            if not inside or not line: continue
            parts = line.split(",")
            if len(parts) < 4: continue
            try: coords.append([float(p) for p in parts[:3]])
            except ValueError: continue
    out = np.asarray(coords)
    if out.size:
        out[:, 0] *= -1  # LPS → RAS
        out[:, 1] *= -1
    return out


def build_mask(coords, shape, inv_aff):
    if len(coords) == 0: return np.zeros(shape, bool)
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


def find_pet(subject):
    for d in ["test", "train"]:
        p = f"/home/wsic/Projects/senescence/n2v/data/senescence/pet/{d}/{subject}.nii.gz"
        if os.path.exists(p): return p
    return None


def auc_signal_frames(vol4d, mask, threshold=0.2):
    """Return mean activity in mask over 'signal' frames (frames where
    input mean > 20% of input peak)."""
    T = vol4d.shape[-1]
    means = np.array([vol4d[..., t][mask].mean() for t in range(T)])
    return means


def evaluate(subject, variants_paths):
    """Return dict[organ] = dict[variant_name] = AUC ratio (denoised/input)."""
    pet_path = find_pet(subject)
    if pet_path is None: return None
    input_img = nib.load(pet_path)
    aff = input_img.affine
    inv_aff = np.linalg.inv(aff)
    input_4d = np.asarray(input_img.dataobj, dtype=np.float32)
    T = input_4d.shape[-1]
    if T < 16:
        return None
    # Load variants
    variants_4d = {"Input": input_4d}
    for name, path in variants_paths.items():
        if path and os.path.exists(path):
            v = np.asarray(nib.load(path).dataobj, dtype=np.float32)
            if v.shape == input_4d.shape:
                variants_4d[name] = v

    per_organ = {}
    for organ in ORGANS:
        coords = read_csv(subject, organ, frame=1)
        mask = build_mask(coords, input_4d.shape[:3], inv_aff)
        if not mask.any():
            continue
        # Compute means per frame for each variant
        means_per_variant = {name: auc_signal_frames(v, mask)
                              for name, v in variants_4d.items()}
        input_means = means_per_variant["Input"]
        # Pick signal frames where input >= 20% of peak
        if input_means.max() > 0:
            signal = input_means >= 0.2 * input_means.max()
        else:
            signal = np.ones(T, bool)
        # AUC ratio = sum(variant) / sum(input) over signal frames
        in_auc = input_means[signal].sum()
        ratios = {}
        for name, m in means_per_variant.items():
            if name == "Input": continue
            v_auc = m[signal].sum()
            ratios[name] = float(v_auc / max(in_auc, 1e-8))
        per_organ[organ] = {
            "n_voxels": int(mask.sum()),
            "n_signal_frames": int(signal.sum()),
            "ratios": ratios,
        }
    return per_organ


def main():
    subjects = [f"{i:03d}" for i in range(1, 11)]
    all_results = {}

    for s in subjects:
        variants = {
            "P0":  f"results/n2v2_clinical/pet/{s}.nii.gz",
            "P2":  f"results/phase2_batch/pet/{s}.nii.gz",
            "P4":  f"results/phase4_mr_guided/pet/{s}.nii.gz",
        }
        if s == "007":
            variants.update({
                "P1":     "results/phase1/pet/007.nii.gz",
                "P15_med": "results/phase1_5_median/pet/007_meantime_median.nii.gz",  # only meantime
                "P2_fw3": "results/phase2_fw3/pet/007.nii.gz",
                "P2_fw4": "results/phase2_fw4/pet/007.nii.gz",
            })
        # Only include 4D paths (skip P15_med which is 3D mean only)
        usable = {k: v for k, v in variants.items() if k != "P15_med"}
        r = evaluate(s, usable)
        if r is not None:
            all_results[s] = r
            print(f"[{s}] evaluated.  organs: {list(r.keys())}")

    # Aggregate: per (organ, variant), list of ratios across subjects
    table = {organ: {} for organ in ORGANS}
    for s, per_organ in all_results.items():
        for organ, data in per_organ.items():
            for variant, ratio in data["ratios"].items():
                table[organ].setdefault(variant, []).append((s, ratio))

    # Print summary table
    print("\n" + "=" * 80)
    print("Per-organ AUC ratio (denoised/input) across subjects — LPS-corrected ROIs")
    print("=" * 80)
    variants_seen = sorted({v for o in table.values() for v in o})
    header = f"{'organ':<10} " + " ".join(f"{v:>12}" for v in variants_seen)
    print(header)
    print("-" * len(header))
    for organ in ORGANS:
        cells = []
        for v in variants_seen:
            ratios = [r for _, r in table[organ].get(v, [])]
            if ratios:
                cells.append(f"{np.mean(ratios):.3f}±{np.std(ratios):.3f} (n={len(ratios)})")
            else:
                cells.append("—")
        print(f"{organ:<10} " + " ".join(f"{c:>12}" for c in cells))

    # Save full JSON
    os.makedirs("results/phase4_eval", exist_ok=True)
    with open("results/phase4_eval/all_phases_organ_tac.json", "w") as f:
        json.dump(all_results, f, indent=2)
    print(f"\nSaved → results/phase4_eval/all_phases_organ_tac.json")

    # Save per-subject table (CSV for paper / quick scan)
    rows = ["subject,organ," + ",".join(variants_seen)]
    for s, per_organ in all_results.items():
        for organ in ORGANS:
            if organ not in per_organ: continue
            ratios = per_organ[organ]["ratios"]
            vals = [str(ratios.get(v, "")) for v in variants_seen]
            rows.append(f"{s},{organ}," + ",".join(vals))
    with open("results/phase4_eval/all_phases_organ_tac.csv", "w") as f:
        f.write("\n".join(rows))
    print(f"Saved → results/phase4_eval/all_phases_organ_tac.csv")


if __name__ == "__main__":
    main()
