#!/usr/bin/env python3
"""Build tumor + blood masks and K_obs for every subject from ROI CSVs.

Output: paper/masks/<subject>_kinetic.npz with keys
        {tumor_mask (bool, X×Y×Z), blood_mask (bool, X×Y×Z), K_obs (float), r2 (float)}
"""
import os
import sys
import numpy as np
import nibabel as nib
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from kinetic_likelihood import patlak_slope                              # noqa: E402

EXP = "/mount/ssd/datasets/Francisco/Mouse Experiments/2022-11-16-FrRe-Ise-22-02"


def read_csv_coords(subject, organ):
    coords = []
    inside = False
    path = f"{EXP}/dicoms/roi_pet/{subject}/{organ}.csv"
    if not os.path.exists(path): return np.zeros((0, 3))
    with open(path) as f:
        for line in f:
            line = line.strip()
            if line.startswith("Frame:,"):
                inside = line.startswith("Frame:, 1,"); continue
            if not inside or not line: continue
            parts = line.split(",")
            if len(parts) < 4: continue
            try: coords.append([float(p) for p in parts[:3]])
            except ValueError: continue
    out = np.asarray(coords)
    if out.size:
        out[:, 0] *= -1; out[:, 1] *= -1   # LPS → RAS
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
    mask = np.zeros(shape, bool); mask.ravel()[keys] = True
    return mask


def find_pet(subject):
    for d in ("test", "train"):
        p = f"/home/wsic/Projects/senescence/n2v/data/senescence/pet/{d}/{subject}.nii.gz"
        if os.path.exists(p): return p
    return None


def main():
    out_dir = "paper/masks"
    os.makedirs(out_dir, exist_ok=True)
    rows = []
    for s in [f"{i:03d}" for i in range(1, 11)]:
        pet_path = find_pet(s)
        if pet_path is None:
            print(f"[{s}] no PET, skip"); continue
        img = nib.load(pet_path)
        vol4d = np.asarray(img.dataobj, dtype=np.float32)
        inv_aff = np.linalg.inv(img.affine)
        tumor = build_mask(read_csv_coords(s, "tumor"), vol4d.shape[:3], inv_aff)
        blood = build_mask(read_csv_coords(s, "blood"), vol4d.shape[:3], inv_aff)
        if not tumor.any() or not blood.any():
            print(f"[{s}] empty tumor or blood mask, skip"); continue
        target_tac = vol4d[tumor].mean(axis=0)
        blood_tac  = vol4d[blood].mean(axis=0)
        slope, intercept, r2 = patlak_slope(
            torch.from_numpy(target_tac).unsqueeze(0).float(),
            torch.from_numpy(blood_tac).unsqueeze(0).float())
        K_obs = float(slope.item())
        r2_val = float(r2.item())
        # Per-voxel K_obs map: fit Patlak at each tumor voxel against the shared blood TAC
        tumor_tacs = vol4d[tumor]                          # (N, T)
        blood_b = np.broadcast_to(blood_tac, tumor_tacs.shape)
        K_vox, _, r2_vox = patlak_slope(
            torch.from_numpy(np.ascontiguousarray(tumor_tacs)).float(),
            torch.from_numpy(np.ascontiguousarray(blood_b)).float())
        K_obs_map = K_vox.numpy().astype(np.float64)
        r2_map = r2_vox.numpy().astype(np.float64)
        # Per-voxel reliability weight: clamp r² to [0, 1]; voxels with bad fit
        # contribute proportionally less. Median value reported alongside scalar K.
        w_map = np.clip(r2_map, 0.0, 1.0)
        out_path = f"{out_dir}/{s}_kinetic.npz"
        np.savez(out_path, tumor_mask=tumor, blood_mask=blood,
                  K_obs=np.float64(K_obs), r2=np.float64(r2_val),
                  K_obs_map=K_obs_map, r2_map=r2_map, w_map=w_map)
        print(f"  K_obs (mean across mask): {K_obs:+.5f}    "
              f"per-voxel: median={np.median(K_obs_map):+.5f}  "
              f"IQR=[{np.percentile(K_obs_map, 25):+.5f}, "
              f"{np.percentile(K_obs_map, 75):+.5f}]  "
              f"r²-median={np.median(r2_map):.3f}")
        rows.append((s, int(tumor.sum()), int(blood.sum()), K_obs, r2_val))
        print(f"[{s}] tumor={int(tumor.sum()):>5d}  blood={int(blood.sum()):>3d}  "
              f"K_obs={K_obs:+.5f}  r²={r2_val:.3f}   → {out_path}")
    print("\nSummary:")
    print(f"{'subj':>5}  {'tumor':>6}  {'blood':>6}  {'K_obs':>9}  {'r²':>6}")
    for s, nt, nb, k, r in rows:
        print(f"{s:>5}  {nt:>6}  {nb:>6}  {k:>+9.5f}  {r:>6.3f}")


if __name__ == "__main__":
    main()
