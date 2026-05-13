#!/usr/bin/env python3
"""Phase 3 — kinetic preservation evaluation.

For each subject and each variant (Input, P0=N2V2, P2=Phase 2 fw=2):
  1. Derive per-organ TACs from the 4D PET + ROI csvs (LPS-flipped).
  2. Compute Patlak K_i using blood-pool TAC as the input function:
        target(t) / blood(t) = K_i · ∫blood(τ)dτ / blood(t) + V_b
     Slope of late-time linear region = K_i (mL/min/mL).
  3. Logan V_T for reversible binding (slope of late-time linear region of
        ∫target(τ)dτ / target(t) vs ∫blood(τ)dτ / target(t)).
  4. SUV peak and SUV mean at peak frame.

Outputs:
  results/phase3_kinetic/<subj>_kinetic.json  — full per-organ + per-variant
  results/phase3_kinetic/summary.csv         — flat table for plotting
  results/phase3_kinetic/bland_altman.png    — K_i input-vs-denoised
"""
import argparse
import csv
import json
import os
import numpy as np
import nibabel as nib

EXP = "/mount/ssd/datasets/Francisco/Mouse Experiments/2022-11-16-FrRe-Ise-22-02"
ORGANS = ["liver", "kidney", "tumor", "muscle", "intestine", "blood"]
# Frame midpoints (min) and durations (min) — from .pet.img.hdr
FRAME_MIDS_MIN = [0.25, 0.75, 1.25, 1.75, 2.25, 2.75, 3.25, 3.75, 4.25, 4.75,
                  7.5, 15.0, 25.0, 35.0, 45.0, 55.0]
FRAME_DURS_MIN = [0.5] * 10 + [5.0] + [10.0] * 5


def read_csv_coords(subject, organ, frame=1):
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
        out[:, 0] *= -1   # LPS→RAS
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
    mask = np.zeros(shape, bool); mask.ravel()[keys] = True
    return mask


def tac_from_mask(vol4d, mask):
    """Per-frame mean activity (Bq/mL) over mask."""
    T = vol4d.shape[-1]
    if not mask.any(): return np.zeros(T)
    return np.array([vol4d[..., t][mask].mean() for t in range(T)])


def cumulative_integral(tac, mids, durs):
    """Cumulative ∫TAC(τ)dτ from 0 to each frame mid, trapezoidal."""
    mids = np.asarray(mids); durs = np.asarray(durs)
    # Frame starts (left edges)
    starts = mids - durs / 2
    # We'll integrate piecewise-constant per-frame TAC over its duration.
    # Cumulative integral at frame mid = sum over earlier frames + partial of current.
    integral = np.zeros(len(mids))
    cumul = 0.0
    for i in range(len(mids)):
        if i == 0:
            integral[i] = tac[i] * durs[i] / 2  # at mid we've integrated half this frame
        else:
            cumul += tac[i-1] * durs[i-1]
            integral[i] = cumul + tac[i] * durs[i] / 2
    return integral


def patlak_ki(target_tac, input_tac, mids, durs, start_min=15.0):
    """Compute Patlak K_i (mL/min/mL) using the late linear region (>= start_min).

    y = target / input;  x = ∫input dτ / input;  slope = K_i, intercept = V_b.
    """
    mids = np.asarray(mids)
    input_integral = cumulative_integral(input_tac, mids, durs)
    eps = 1e-9
    y = target_tac / (input_tac + eps)
    x = input_integral / (input_tac + eps)
    mask = (mids >= start_min) & np.isfinite(x) & np.isfinite(y)
    if mask.sum() < 3:
        return np.nan, np.nan, np.nan
    A = np.c_[x[mask], np.ones(mask.sum())]
    coeffs, residuals, rank, sv = np.linalg.lstsq(A, y[mask], rcond=None)
    slope, intercept = coeffs
    # r^2
    y_fit = A @ coeffs
    ss_res = ((y[mask] - y_fit) ** 2).sum()
    ss_tot = ((y[mask] - y[mask].mean()) ** 2).sum()
    r2 = 1 - ss_res / max(ss_tot, eps)
    return float(slope), float(intercept), float(r2)


def logan_vt(target_tac, input_tac, mids, durs, start_min=15.0):
    """Compute Logan V_T (mL/mL) — late-time linear slope of
       ∫target dτ / target  vs  ∫input dτ / target."""
    mids = np.asarray(mids)
    in_int  = cumulative_integral(input_tac, mids, durs)
    tgt_int = cumulative_integral(target_tac, mids, durs)
    eps = 1e-9
    y = tgt_int / (target_tac + eps)
    x = in_int  / (target_tac + eps)
    mask = (mids >= start_min) & np.isfinite(x) & np.isfinite(y)
    if mask.sum() < 3:
        return np.nan, np.nan, np.nan
    A = np.c_[x[mask], np.ones(mask.sum())]
    coeffs, *_ = np.linalg.lstsq(A, y[mask], rcond=None)
    slope, intercept = coeffs
    y_fit = A @ coeffs
    ss_res = ((y[mask] - y_fit) ** 2).sum()
    ss_tot = ((y[mask] - y[mask].mean()) ** 2).sum()
    r2 = 1 - ss_res / max(ss_tot, eps)
    return float(slope), float(intercept), float(r2)


def find_input_pet(subject):
    for d in ["test", "train"]:
        p = f"/home/wsic/Projects/senescence/n2v/data/senescence/pet/{d}/{subject}.nii.gz"
        if os.path.exists(p): return p
    return None


def evaluate_subject(subject):
    pet_path = find_input_pet(subject)
    if pet_path is None: return None
    pet_img = nib.load(pet_path)
    aff = pet_img.affine
    inv_aff = np.linalg.inv(aff)
    input_4d = np.asarray(pet_img.dataobj, dtype=np.float32)

    variants = {"Input": input_4d}
    p0_path = f"results/n2v2_clinical/pet/{subject}.nii.gz"
    p2_path = f"results/phase2_batch/pet/{subject}.nii.gz"
    if os.path.exists(p0_path):
        v = np.asarray(nib.load(p0_path).dataobj, dtype=np.float32)
        if v.shape == input_4d.shape: variants["P0"] = v
    if os.path.exists(p2_path):
        v = np.asarray(nib.load(p2_path).dataobj, dtype=np.float32)
        if v.shape == input_4d.shape: variants["P2"] = v

    # Build masks once (same coords across variants)
    masks = {}
    for organ in ORGANS:
        coords = read_csv_coords(subject, organ, frame=1)
        masks[organ] = build_mask(coords, input_4d.shape[:3], inv_aff)

    # Blood TAC per variant — this is the input function for Patlak
    out = {"subject": subject, "variants": {}}
    for vname, vol4d in variants.items():
        tacs = {organ: tac_from_mask(vol4d, masks[organ]) for organ in ORGANS}
        blood_tac = tacs["blood"]
        per_organ = {}
        for organ in ORGANS:
            if organ == "blood":
                # Patlak on blood itself isn't meaningful; report TAC only.
                per_organ[organ] = {
                    "tac": tacs[organ].tolist(),
                    "n_voxels": int(masks[organ].sum()),
                    "SUV_peak": float(tacs[organ].max()),
                    "SUV_mean_late": float(tacs[organ][-6:].mean()),
                }
                continue
            ki, vb, r2_p = patlak_ki(tacs[organ], blood_tac, FRAME_MIDS_MIN, FRAME_DURS_MIN)
            vt, b_l, r2_l = logan_vt(tacs[organ], blood_tac, FRAME_MIDS_MIN, FRAME_DURS_MIN)
            per_organ[organ] = {
                "tac": tacs[organ].tolist(),
                "n_voxels": int(masks[organ].sum()),
                "SUV_peak": float(tacs[organ].max()),
                "SUV_mean_late": float(tacs[organ][-6:].mean()),
                "Patlak_Ki": ki, "Patlak_Vb": vb, "Patlak_r2": r2_p,
                "Logan_VT": vt, "Logan_b": b_l, "Logan_r2": r2_l,
            }
        out["variants"][vname] = per_organ
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out_dir", default="results/phase3_kinetic")
    args = p.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    subjects = [f"{i:03d}" for i in range(1, 11)]
    all_data = {}
    for s in subjects:
        r = evaluate_subject(s)
        if r is not None:
            all_data[s] = r
            print(f"[{s}] OK ({len(r['variants'])} variants)")
        else:
            print(f"[{s}] SKIP (no input PET)")

    # Save full JSON
    with open(os.path.join(args.out_dir, "all_kinetic.json"), "w") as f:
        json.dump(all_data, f, indent=2)
    print(f"\nSaved → {args.out_dir}/all_kinetic.json")

    # Flat CSV: one row per (subject, variant, organ) with key metrics
    rows = [["subject", "variant", "organ", "n_voxels",
             "SUV_peak", "SUV_mean_late",
             "Patlak_Ki", "Patlak_Vb", "Patlak_r2",
             "Logan_VT", "Logan_r2"]]
    for s, sd in all_data.items():
        for vname, vd in sd["variants"].items():
            for organ, od in vd.items():
                rows.append([s, vname, organ, od["n_voxels"],
                             od["SUV_peak"], od["SUV_mean_late"],
                             od.get("Patlak_Ki", ""), od.get("Patlak_Vb", ""), od.get("Patlak_r2", ""),
                             od.get("Logan_VT", ""), od.get("Logan_r2", "")])
    csv_path = os.path.join(args.out_dir, "summary.csv")
    with open(csv_path, "w") as f:
        w = csv.writer(f); w.writerows(rows)
    print(f"Saved → {csv_path}")

    # Summary print: Ki preservation per organ
    print("\n" + "=" * 80)
    print("Patlak K_i preservation: mean ± std of (variant_Ki / input_Ki) across subjects")
    print("=" * 80)
    print(f"{'organ':<12} | {'P0 ratio':<22} | {'P2 ratio':<22}")
    for organ in ["liver", "kidney", "tumor", "muscle", "intestine"]:
        p0_ratios, p2_ratios = [], []
        for s, sd in all_data.items():
            v = sd["variants"]
            if organ not in v.get("Input", {}): continue
            ki_in = v["Input"][organ].get("Patlak_Ki")
            if not ki_in or not np.isfinite(ki_in) or abs(ki_in) < 1e-9: continue
            if "P0" in v and organ in v["P0"]:
                ki_p0 = v["P0"][organ].get("Patlak_Ki")
                if ki_p0 is not None and np.isfinite(ki_p0):
                    p0_ratios.append(ki_p0 / ki_in)
            if "P2" in v and organ in v["P2"]:
                ki_p2 = v["P2"][organ].get("Patlak_Ki")
                if ki_p2 is not None and np.isfinite(ki_p2):
                    p2_ratios.append(ki_p2 / ki_in)
        p0_s = f"{np.mean(p0_ratios):.3f}±{np.std(p0_ratios):.3f} (n={len(p0_ratios)})" if p0_ratios else "—"
        p2_s = f"{np.mean(p2_ratios):.3f}±{np.std(p2_ratios):.3f} (n={len(p2_ratios)})" if p2_ratios else "—"
        print(f"{organ:<12} | {p0_s:<22} | {p2_s:<22}")


if __name__ == "__main__":
    main()
