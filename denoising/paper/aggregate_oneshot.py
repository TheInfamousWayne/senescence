#!/usr/bin/env python3
"""Aggregate one-shot DPS results across all 10 subjects.

For each subject reports:
  - K_obs (input tumor K_i)
  - K_i preservation ratio (denoised / input) at λ_K=0 (bare Tweedie)
  - K_i preservation ratio at λ_K=1 (kinetic-corrected)
  - Patlak r² for each
  - Logan V_T preservation
Outputs a CSV + prints a paper-table summary.
"""
import os
import sys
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
    print(f"{'subj':>4}  {'tumor':>5}  {'K_in':>8}  {'r²_in':>6}  "
          f"{'K_λ0/in':>8}  {'r²_λ0':>6}  "
          f"{'K_λ1/in':>8}  {'r²_λ1':>6}  "
          f"{'VT_in':>7}  {'VT_λ0/in':>8}  {'VT_λ1/in':>8}")
    for s in subjects:
        pet = find_pet(s)
        masks_path = f"paper/masks/{s}_kinetic.npz"
        if pet is None or not os.path.exists(masks_path):
            continue
        masks = np.load(masks_path)
        tumor, blood = masks["tumor_mask"], masks["blood_mask"]
        inp = np.asarray(nib.load(pet).dataobj, dtype=np.float32)
        K_in, rK_in, VT_in, rV_in = kinetic(inp, tumor, blood)
        # Bare Tweedie  = λ_K = 0
        # Kinetic-corr  = λ_K = 1
        l0 = f"results/paper_oneshot_batch/pet/{s}/oneshot_lambdaK_0.0.nii.gz"
        l1 = f"results/paper_oneshot_batch/pet/{s}/oneshot_lambdaK_1.0.nii.gz"
        if not (os.path.exists(l0) and os.path.exists(l1)):
            print(f"  [{s}] missing one-shot outputs")
            continue
        v0 = np.asarray(nib.load(l0).dataobj, dtype=np.float32)
        v1 = np.asarray(nib.load(l1).dataobj, dtype=np.float32)
        K0, rK0, VT0, rV0 = kinetic(v0, tumor, blood)
        K1, rK1, VT1, rV1 = kinetic(v1, tumor, blood)
        rows.append((s, int(tumor.sum()), K_in, rK_in, K0, rK0, K1, rK1,
                      VT_in, VT0, VT1, rV0, rV1))
        print(f"{s:>4}  {int(tumor.sum()):>5d}  "
              f"{K_in:>+8.5f}  {rK_in:>6.3f}  "
              f"{K0/K_in if K_in else 0:>+8.3f}  {rK0:>6.3f}  "
              f"{K1/K_in if K_in else 0:>+8.3f}  {rK1:>6.3f}  "
              f"{VT_in:>7.3f}  {VT0/VT_in if VT_in else 0:>+8.3f}  "
              f"{VT1/VT_in if VT_in else 0:>+8.3f}")

    # Aggregate stats — restrict to subjects with reliable input Patlak fit
    good = [r for r in rows if r[3] >= 0.8 and r[2] > 0]
    print(f"\nAggregate over {len(good)}/{len(rows)} subjects with input r²_K ≥ 0.8:")
    if good:
        k0_ratios = np.array([r[4] / r[2] for r in good])
        k1_ratios = np.array([r[6] / r[2] for r in good])
        vt0_ratios = np.array([r[9] / r[8] for r in good if r[8] > 0])
        vt1_ratios = np.array([r[10] / r[8] for r in good if r[8] > 0])
        print(f"  tumor K_i  ratio  Tweedie (λ_K=0):  {k0_ratios.mean():.3f} ± {k0_ratios.std():.3f}")
        print(f"  tumor K_i  ratio  one-shot (λ_K=1): {k1_ratios.mean():.3f} ± {k1_ratios.std():.3f}")
        print(f"  tumor V_T  ratio  Tweedie (λ_K=0):  {vt0_ratios.mean():.3f} ± {vt0_ratios.std():.3f}")
        print(f"  tumor V_T  ratio  one-shot (λ_K=1): {vt1_ratios.mean():.3f} ± {vt1_ratios.std():.3f}")

    # Save CSV
    out_csv = "results/paper_oneshot_batch/tumor_kinetics_summary.csv"
    os.makedirs(os.path.dirname(out_csv), exist_ok=True)
    with open(out_csv, "w") as f:
        f.write("subject,tumor_vox,K_in,r2_K_in,K_l0,r2_l0,K_l1,r2_l1,"
                "VT_in,VT_l0,VT_l1,r2_VT_l0,r2_VT_l1\n")
        for r in rows:
            f.write(",".join(str(x) for x in r) + "\n")
    print(f"\nSaved → {out_csv}")


if __name__ == "__main__":
    main()
