#!/usr/bin/env python3
"""Aggregate per-voxel one-shot DPS (P5b) results across all 10 subjects and
compare side-by-side with scalar-prior P5.

Outputs:
  - Console summary with K_i / V_T per subject, scalar vs pervox
  - results/paper_oneshot_pervox/tumor_kinetics_pervox_summary.csv
"""
import os
import sys
import csv
import numpy as np
import nibabel as nib
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from kinetic_likelihood import patlak_slope, logan_vt                    # noqa: E402


def find_pet(subject):
    for d in ("test", "train"):
        p = f"/home/wsic/Projects/senescence/n2v/data/senescence/pet/{d}/{subject}.nii.gz"
        if os.path.exists(p): return p
    return None


def kinetic(vol4d, tumor_mask, blood_mask):
    target_tac = vol4d[tumor_mask].mean(axis=0)
    blood_tac  = vol4d[blood_mask].mean(axis=0)
    K, _, r2K = patlak_slope(torch.from_numpy(target_tac).unsqueeze(0).float(),
                              torch.from_numpy(blood_tac).unsqueeze(0).float())
    VT, _, r2V = logan_vt(torch.from_numpy(target_tac).unsqueeze(0).float(),
                           torch.from_numpy(blood_tac).unsqueeze(0).float())
    return K.item(), r2K.item(), VT.item(), r2V.item()


def main():
    subjects = [f"{i:03d}" for i in range(1, 11)]
    rows = []
    print(f"{'subj':>4} {'r²_in':>6}  "
          f"{'K_in':>9} | "
          f"{'P5_K/in':>9} {'P5b_K/in':>9} | "
          f"{'P5_VT/in':>9} {'P5b_VT/in':>9}")
    for s in subjects:
        pet = find_pet(s); masks = f"paper/masks/{s}_kinetic.npz"
        if pet is None or not os.path.exists(masks): continue
        m = np.load(masks)
        tumor, blood = m["tumor_mask"], m["blood_mask"]
        inp = np.asarray(nib.load(pet).dataobj, dtype=np.float32)
        K_in, rK_in, VT_in, _ = kinetic(inp, tumor, blood)
        p5 = f"results/paper_oneshot_batch/pet/{s}_oneshot.nii.gz"
        p5b = f"results/paper_oneshot_pervox/pet/{s}_oneshot_pervox.nii.gz"
        if not (os.path.exists(p5) and os.path.exists(p5b)):
            print(f"[{s}] missing P5 or P5b output, skip")
            continue
        v5 = np.asarray(nib.load(p5).dataobj, dtype=np.float32)
        v5b = np.asarray(nib.load(p5b).dataobj, dtype=np.float32)
        K5, _, VT5, _ = kinetic(v5,  tumor, blood)
        K5b, _, VT5b, _ = kinetic(v5b, tumor, blood)
        print(f"{s:>4} {rK_in:>6.3f}  "
              f"{K_in:>+9.5f} | "
              f"{K5/K_in:>9.3f} {K5b/K_in:>9.3f} | "
              f"{VT5/VT_in:>9.3f} {VT5b/VT_in:>9.3f}")
        rows.append((s, int(tumor.sum()), K_in, rK_in,
                      K5, K5b, VT_in, VT5, VT5b))

    # Aggregate over r²_in ≥ 0.8 subjects
    good = [r for r in rows if r[3] >= 0.8 and r[2] > 0]
    print(f"\nAggregate over {len(good)}/{len(rows)} subjects with input r²_K ≥ 0.8:")
    if good:
        k5  = np.array([r[4] / r[2] for r in good])
        k5b = np.array([r[5] / r[2] for r in good])
        vt5  = np.array([r[7] / r[6] for r in good if r[6] > 0])
        vt5b = np.array([r[8] / r[6] for r in good if r[6] > 0])
        print(f"  P5  (scalar K_obs) K_i ratio:  {k5.mean():.3f} ± {k5.std():.3f}")
        print(f"  P5b (per-voxel K)  K_i ratio:  {k5b.mean():.3f} ± {k5b.std():.3f}")
        print(f"  P5  V_T ratio:                  {vt5.mean():.3f} ± {vt5.std():.3f}")
        print(f"  P5b V_T ratio:                  {vt5b.mean():.3f} ± {vt5b.std():.3f}")

    out_csv = "results/paper_oneshot_pervox/tumor_kinetics_pervox_summary.csv"
    os.makedirs(os.path.dirname(out_csv), exist_ok=True)
    with open(out_csv, "w") as f:
        w = csv.writer(f)
        w.writerow(["subject", "tumor_vox", "K_in", "r2_K_in",
                     "K_P5_scalar", "K_P5b_pervox",
                     "VT_in", "VT_P5_scalar", "VT_P5b_pervox"])
        w.writerows(rows)
    print(f"\nSaved → {out_csv}")


if __name__ == "__main__":
    main()
