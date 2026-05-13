#!/usr/bin/env python3
"""Aggregate dose-reduction results (Direction D).

For each subject × dose level, compute tumor K_i and V_T preservation
ratios using one-shot DPS with scalar K_obs.

Outputs:
  results/paper_dose_reduction/summary.csv
  results/paper_dose_reduction/figure_dose_curve.png
"""
import csv
import os
import sys
import numpy as np
import nibabel as nib
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from kinetic_likelihood import patlak_slope, logan_vt                    # noqa: E402


DOSES = [1.0, 0.5, 0.25, 0.125, 0.0625, 0.03125]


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
    for s in subjects:
        pet = find_pet(s); masks_p = f"paper/masks/{s}_kinetic.npz"
        if pet is None or not os.path.exists(masks_p): continue
        m = np.load(masks_p)
        tumor, blood = m["tumor_mask"], m["blood_mask"]
        # Reference: original-dose noisy input
        orig = np.asarray(nib.load(pet).dataobj, dtype=np.float32)
        K_in, rK_in, VT_in, _ = kinetic(orig, tumor, blood)
        for p in DOSES:
            thin = f"results/paper_dose_reduction/thinned/{s}_p{p}.nii.gz"
            den  = f"results/paper_dose_reduction/oneshot/{s}_p{p}/oneshot_scalar_lambdaK_1.0.nii.gz"
            if not (os.path.exists(thin) and os.path.exists(den)): continue
            v_thin = np.asarray(nib.load(thin).dataobj, dtype=np.float32)
            v_den  = np.asarray(nib.load(den).dataobj, dtype=np.float32)
            K_thin, rK_thin, VT_thin, _ = kinetic(v_thin, tumor, blood)
            K_den,  rK_den,  VT_den,  _ = kinetic(v_den,  tumor, blood)
            rows.append({
                "subject": s, "dose": p, "tumor_vox": int(tumor.sum()),
                "K_in": K_in, "r2_in": rK_in,
                "K_thin": K_thin, "r2_thin": rK_thin,
                "K_den":  K_den,  "r2_den":  rK_den,
                "VT_in": VT_in, "VT_thin": VT_thin, "VT_den": VT_den,
            })

    # CSV
    out_csv = "results/paper_dose_reduction/summary.csv"
    with open(out_csv, "w") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader(); w.writerows(rows)
    print(f"Saved → {out_csv}")

    # Per-dose aggregate (r²_in ≥ 0.8)
    print(f"\n{'dose':>7}  {'n':>3}  "
          f"{'K_thin/in':>14}   {'K_den/in':>14}  "
          f"{'VT_thin/in':>14}  {'VT_den/in':>14}")
    by_dose_thin, by_dose_den = {}, {}
    for p in DOSES:
        good = [r for r in rows if r["dose"] == p and r["r2_in"] >= 0.8 and r["K_in"] > 0]
        kt = [r["K_thin"] / r["K_in"] for r in good]
        kd = [r["K_den"]  / r["K_in"] for r in good]
        vt = [r["VT_thin"] / r["VT_in"] for r in good if r["VT_in"] > 0]
        vd = [r["VT_den"]  / r["VT_in"] for r in good if r["VT_in"] > 0]
        by_dose_thin[p] = kt; by_dose_den[p] = kd
        if kt:
            print(f"{p:>7.4f}  {len(kt):>3}  "
                  f"{np.mean(kt):.3f}±{np.std(kt):.3f}   "
                  f"{np.mean(kd):.3f}±{np.std(kd):.3f}   "
                  f"{np.mean(vt):.3f}±{np.std(vt):.3f}   "
                  f"{np.mean(vd):.3f}±{np.std(vd):.3f}")

    # ---- Plot A: K_i preservation vs dose (the mean-stability story) ----
    fig, axes = plt.subplots(1, 2, figsize=(15, 6))
    xs = np.array(DOSES)
    th_mean = [np.mean(by_dose_thin[p]) for p in DOSES]
    th_std  = [np.std(by_dose_thin[p])  for p in DOSES]
    de_mean = [np.mean(by_dose_den[p])  for p in DOSES]
    de_std  = [np.std(by_dose_den[p])   for p in DOSES]
    ax = axes[0]
    ax.errorbar(xs, th_mean, yerr=th_std, fmt="o-", color="tab:red",
                 lw=2, capsize=4, label="Thinned input (no denoising)")
    ax.errorbar(xs, de_mean, yerr=de_std, fmt="s-", color="goldenrod",
                 lw=2, capsize=4, label="One-shot DPS (paper method)")
    ax.axhline(1.0, color="black", linestyle="--", linewidth=1, alpha=0.5)
    ax.set_xscale("log", base=2); ax.invert_xaxis()
    ax.set_xticks(xs)
    ax.set_xticklabels([f"1/{int(round(1/p))}" if p < 1 else "1.0" for p in xs])
    ax.set_xlabel("Simulated dose fraction", fontsize=11)
    ax.set_ylabel("Tumor K$_i$ preservation ratio", fontsize=11)
    ax.set_title("(a) K$_i$ ratio — mean preservation", fontsize=11)
    ax.grid(alpha=0.3); ax.legend(fontsize=9, loc="best")
    rng = np.random.default_rng(0)
    for r in rows:
        if r["r2_in"] < 0.8 or r["K_in"] <= 0: continue
        x = r["dose"] * (1 + rng.uniform(-0.02, 0.02))
        ax.scatter([x], [r["K_den"]/r["K_in"]], color="goldenrod", alpha=0.4, s=18, zorder=3)
        ax.scatter([x], [r["K_thin"]/r["K_in"]], color="tab:red",   alpha=0.4, s=18, zorder=3)

    # ---- Plot B: Patlak fit r² vs dose (the headline story) ----
    ax = axes[1]
    r2_thin_mean, r2_thin_std = [], []
    r2_den_mean,  r2_den_std  = [], []
    for p in DOSES:
        good = [r for r in rows if r["dose"] == p and r["r2_in"] >= 0.8]
        r2_thin_mean.append(np.mean([r["r2_thin"] for r in good]))
        r2_thin_std .append(np.std ([r["r2_thin"] for r in good]))
        r2_den_mean .append(np.mean([r["r2_den"]  for r in good]))
        r2_den_std  .append(np.std ([r["r2_den"]  for r in good]))
    ax.errorbar(xs, r2_thin_mean, yerr=r2_thin_std, fmt="o-",
                 color="tab:red", lw=2, capsize=4,
                 label="Thinned input r²")
    ax.errorbar(xs, r2_den_mean, yerr=r2_den_std, fmt="s-",
                 color="goldenrod", lw=2, capsize=4,
                 label="One-shot DPS r²")
    ax.axhline(0.8, color="black", linestyle=":", linewidth=1, alpha=0.6,
                label="r² = 0.8 (Patlak reliability threshold)")
    ax.set_xscale("log", base=2); ax.invert_xaxis()
    ax.set_xticks(xs)
    ax.set_xticklabels([f"1/{int(round(1/p))}" if p < 1 else "1.0" for p in xs])
    ax.set_xlabel("Simulated dose fraction", fontsize=11)
    ax.set_ylabel("Patlak fit r² (mean over subjects)", fontsize=11)
    ax.set_title("(b) Patlak fit reliability — the headline result", fontsize=11)
    ax.set_ylim(0.4, 1.05)
    ax.grid(alpha=0.3); ax.legend(fontsize=9, loc="lower right")
    for r in rows:
        if r["r2_in"] < 0.8: continue
        x = r["dose"] * (1 + rng.uniform(-0.02, 0.02))
        ax.scatter([x], [r["r2_den"]],  color="goldenrod", alpha=0.4, s=18, zorder=3)
        ax.scatter([x], [r["r2_thin"]], color="tab:red",   alpha=0.4, s=18, zorder=3)

    fig.suptitle(f"Dose-reduction sweep, n={len(by_dose_thin[1.0])} subjects, "
                  f"6 dose levels each (n=48 (subject, dose) data points)",
                  fontsize=12)
    plt.tight_layout()
    out_png = "results/paper_dose_reduction/figure_dose_curve.png"
    plt.savefig(out_png, dpi=140, bbox_inches="tight")
    plt.close()
    print(f"Saved → {out_png}")


if __name__ == "__main__":
    main()
