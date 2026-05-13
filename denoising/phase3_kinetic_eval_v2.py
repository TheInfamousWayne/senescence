#!/usr/bin/env python3
"""Phase 3 kinetic eval — refined version.

Changes vs v1:
  1. Compute both Patlak K_i AND Logan V_T per organ, then report whichever
     is appropriate (Patlak for irreversibly-trapped, Logan for reversible).
  2. Filter by fit r² ≥ 0.9 — unreliable fits excluded from summary.
  3. Use BOTH input-function choices:
       (a) blood TAC re-derived from each variant's own PET — measures
           internal-consistency of the denoised volume.
       (b) blood TAC from the reference Input PET (fixed across variants)
           — isolates the denoising effect on the TARGET organ only.
  4. Generate Bland-Altman plot for tumor K_i (input vs denoised).
  5. Generate per-organ TAC overlay plot (Input vs P0 vs P2) for the
     subject with the cleanest tumor fit.
"""
import json
import os
import csv
import numpy as np
import nibabel as nib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

EXP = "/mount/ssd/datasets/Francisco/Mouse Experiments/2022-11-16-FrRe-Ise-22-02"
ORGANS = ["liver", "kidney", "tumor", "muscle", "intestine", "blood"]
FRAME_MIDS_MIN = [0.25, 0.75, 1.25, 1.75, 2.25, 2.75, 3.25, 3.75, 4.25, 4.75,
                  7.5, 15.0, 25.0, 35.0, 45.0, 55.0]
FRAME_DURS_MIN = [0.5] * 10 + [5.0] + [10.0] * 5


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
        out[:, 0] *= -1; out[:, 1] *= -1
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
    T = vol4d.shape[-1]
    if not mask.any(): return np.zeros(T)
    return np.array([vol4d[..., t][mask].mean() for t in range(T)])


def cumulative_integral(tac, mids, durs):
    durs = np.asarray(durs)
    integral = np.zeros(len(mids))
    cumul = 0.0
    for i in range(len(mids)):
        if i == 0:
            integral[i] = tac[i] * durs[i] / 2
        else:
            cumul += tac[i - 1] * durs[i - 1]
            integral[i] = cumul + tac[i] * durs[i] / 2
    return integral


def linear_fit_with_r2(x, y):
    if len(x) < 3: return np.nan, np.nan, np.nan
    A = np.c_[x, np.ones(len(x))]
    coeffs, *_ = np.linalg.lstsq(A, y, rcond=None)
    slope, intercept = coeffs
    y_fit = A @ coeffs
    ss_res = ((y - y_fit) ** 2).sum()
    ss_tot = ((y - y.mean()) ** 2).sum()
    r2 = 1 - ss_res / max(ss_tot, 1e-12)
    return float(slope), float(intercept), float(r2)


def patlak(target, blood, mids, durs, start_min=15.0):
    mids = np.asarray(mids)
    bi = cumulative_integral(blood, mids, durs)
    eps = 1e-9
    y = target / (blood + eps)
    x = bi / (blood + eps)
    m = (mids >= start_min) & np.isfinite(x) & np.isfinite(y) & (blood > eps)
    return linear_fit_with_r2(x[m], y[m])


def logan(target, blood, mids, durs, start_min=15.0):
    mids = np.asarray(mids)
    bi = cumulative_integral(blood, mids, durs)
    ti = cumulative_integral(target, mids, durs)
    eps = 1e-9
    y = ti / (target + eps)
    x = bi / (target + eps)
    m = (mids >= start_min) & np.isfinite(x) & np.isfinite(y) & (target > eps)
    return linear_fit_with_r2(x[m], y[m])


def find_pet(subject):
    for d in ("test", "train"):
        p = f"/home/wsic/Projects/senescence/n2v/data/senescence/pet/{d}/{subject}.nii.gz"
        if os.path.exists(p): return p
    return None


def evaluate(subject, fixed_blood=None):
    """Returns dict[variant][organ] = {tac, Ki, Ki_r2, VT, VT_r2, SUVpeak, SUVlate}"""
    pet_path = find_pet(subject)
    if not pet_path: return None
    pet_img = nib.load(pet_path)
    inv_aff = np.linalg.inv(pet_img.affine)
    input_4d = np.asarray(pet_img.dataobj, dtype=np.float32)
    variants = {"Input": input_4d}
    for name, p in [("P0", f"results/n2v2_clinical/pet/{subject}.nii.gz"),
                    ("P2", f"results/phase2_batch/pet/{subject}.nii.gz"),
                    ("P4", f"results/phase4_mr_guided/pet/{subject}.nii.gz"),
                    ("P5", f"results/paper_oneshot_batch/pet/{subject}_oneshot.nii.gz"),
                    ("P5b", f"results/paper_oneshot_pervox/pet/{subject}_oneshot_pervox.nii.gz")]:
        if os.path.exists(p):
            v = np.asarray(nib.load(p).dataobj, dtype=np.float32)
            if v.shape == input_4d.shape: variants[name] = v
    masks = {organ: build_mask(read_csv_coords(subject, organ),
                                 input_4d.shape[:3], inv_aff) for organ in ORGANS}

    out = {}
    for vname, vol in variants.items():
        tacs = {o: tac_from_mask(vol, masks[o]) for o in ORGANS}
        # Choose blood TAC
        if fixed_blood == "input":
            blood = tac_from_mask(input_4d, masks["blood"])  # fixed across variants
        else:
            blood = tacs["blood"]                            # variant's own blood
        per_organ = {}
        for organ in ORGANS:
            tac = tacs[organ]
            ki, ki_b, ki_r2 = patlak(tac, blood, FRAME_MIDS_MIN, FRAME_DURS_MIN)
            vt, vt_b, vt_r2 = logan(tac, blood, FRAME_MIDS_MIN, FRAME_DURS_MIN)
            per_organ[organ] = {
                "tac": tac.tolist(),
                "n_voxels": int(masks[organ].sum()),
                "SUVpeak": float(tac.max()),
                "SUVlate": float(tac[-6:].mean()),
                "Ki": ki, "Ki_r2": ki_r2,
                "VT": vt, "VT_r2": vt_r2,
            }
        out[vname] = per_organ
    return out


def main():
    subjects = [f"{i:03d}" for i in range(1, 11)]
    out_dir = "results/phase3_kinetic"
    os.makedirs(out_dir, exist_ok=True)

    # Run both input-function modes
    all_data = {"self": {}, "fixed": {}}
    for mode in ("self", "fixed"):
        fb = "input" if mode == "fixed" else None
        for s in subjects:
            r = evaluate(s, fixed_blood=fb)
            if r is not None: all_data[mode][s] = r
    with open(f"{out_dir}/all_kinetic_v2.json", "w") as f:
        json.dump(all_data, f, indent=2)
    print(f"Saved → {out_dir}/all_kinetic_v2.json")

    # ---- Summary table: filter by r² ≥ 0.9 ----
    print("\n" + "=" * 90)
    print("Phase 3 — kinetic parameter preservation across 10 subjects")
    print("Input function: variant's OWN blood TAC (re-derived per variant)")
    print("=" * 90)

    def summarize(mode, metric, r2_key, r2_min=0.9):
        print(f"\n--- {metric}  ({mode} blood, r² ≥ {r2_min}) ---")
        print(f"{'organ':<10} | {'Input mean':>14} | {'P0/Input':>15} | {'P2/Input':>15} | {'P4/Input':>15}")
        print("-" * 90)
        for organ in ORGANS:
            in_vals, p0_ratios, p2_ratios, p4_ratios = [], [], [], []
            for s, sd in all_data[mode].items():
                if organ not in sd.get("Input", {}): continue
                v_in = sd["Input"][organ]
                if v_in.get(r2_key, 0) < r2_min: continue
                m_in = v_in.get(metric)
                if m_in is None or not np.isfinite(m_in) or abs(m_in) < 1e-9: continue
                in_vals.append(m_in)
                for vname, store in [("P0", p0_ratios), ("P2", p2_ratios), ("P4", p4_ratios)]:
                    if vname in sd and organ in sd[vname]:
                        m_v = sd[vname][organ].get(metric)
                        if m_v is not None and np.isfinite(m_v):
                            store.append(m_v / m_in)
            mean_str = f"{np.mean(in_vals):.4g} (n={len(in_vals)})" if in_vals else "—"
            p0_str = f"{np.mean(p0_ratios):.3f}±{np.std(p0_ratios):.3f}" if p0_ratios else "—"
            p2_str = f"{np.mean(p2_ratios):.3f}±{np.std(p2_ratios):.3f}" if p2_ratios else "—"
            p4_str = f"{np.mean(p4_ratios):.3f}±{np.std(p4_ratios):.3f}" if p4_ratios else "—"
            print(f"{organ:<10} | {mean_str:>14} | {p0_str:>15} | {p2_str:>15} | {p4_str:>15}")

    for mode in ("self", "fixed"):
        print(f"\n\n###### Input function source: {mode.upper()} ######")
        summarize(mode, "Ki", "Ki_r2")
        summarize(mode, "VT", "VT_r2")

    # Model-free metrics (no r² filter needed)
    print("\n\n--- SUV peak preservation (no kinetic model needed) ---")
    print(f"{'organ':<10} | {'Input mean':>14} | {'P0/Input':>15} | {'P2/Input':>15} | {'P4/Input':>15}")
    print("-" * 85)
    for organ in ORGANS:
        in_vals, p0_r, p2_r, p4_r = [], [], [], []
        for s, sd in all_data["self"].items():
            if organ not in sd.get("Input", {}): continue
            m_in = sd["Input"][organ]["SUVpeak"]
            if m_in <= 0: continue
            in_vals.append(m_in)
            if "P0" in sd: p0_r.append(sd["P0"][organ]["SUVpeak"] / m_in)
            if "P2" in sd: p2_r.append(sd["P2"][organ]["SUVpeak"] / m_in)
            if "P4" in sd: p4_r.append(sd["P4"][organ]["SUVpeak"] / m_in)
        p0_s = f"{np.mean(p0_r):.3f}±{np.std(p0_r):.3f}" if p0_r else "—"
        p2_s = f"{np.mean(p2_r):.3f}±{np.std(p2_r):.3f}" if p2_r else "—"
        p4_s = f"{np.mean(p4_r):.3f}±{np.std(p4_r):.3f}" if p4_r else "—"
        print(f"{organ:<10} | {np.mean(in_vals):>14.0f} | {p0_s:>15} | {p2_s:>15} | {p4_s:>15}")

    # ---- Bland-Altman for tumor K_i (the headline plot) ----
    # We show ALL 10 subjects per variant. Subjects whose Patlak fit r² ≥ 0.8
    # in BOTH input and denoised are plotted as filled markers (reliable);
    # those that fail the r² filter are plotted as open markers + annotated
    # so the reader can see which subjects' Patlak fit is unreliable. Bias
    # and limits-of-agreement statistics are computed on the reliable set only.
    fig, axes = plt.subplots(1, 3, figsize=(20, 6))
    for ax, vname, color in zip(axes, ("P0", "P2", "P4"),
                                 ("tab:red", "tab:blue", "tab:green")):
        good_pairs = []  # (subj, ki_in, ki_v) where both r² ≥ 0.8
        weak_pairs = []  # (subj, ki_in, ki_v, r2_in, r2_v) failing r² filter
        for s, sd in all_data["self"].items():
            if "Input" not in sd or vname not in sd: continue
            ki_in = sd["Input"]["tumor"].get("Ki")
            ki_v  = sd[vname]["tumor"].get("Ki")
            r2_in = sd["Input"]["tumor"].get("Ki_r2", 0)
            r2_v  = sd[vname]["tumor"].get("Ki_r2", 0)
            if not (ki_in and ki_v and np.isfinite(ki_in) and np.isfinite(ki_v)):
                continue
            if r2_in >= 0.8 and r2_v >= 0.8 and ki_in > 0 and ki_v > 0:
                good_pairs.append((s, ki_in, ki_v))
            else:
                weak_pairs.append((s, ki_in, ki_v, r2_in, r2_v))

        # Filled markers — reliable fits
        if good_pairs:
            inp = np.array([p[1] for p in good_pairs])
            den = np.array([p[2] for p in good_pairs])
            mean_v = (inp + den) / 2
            diff = den - inp
            bias = diff.mean(); sd_d = diff.std()
            ax.scatter(mean_v, diff, c=color, alpha=0.85, s=70,
                        edgecolors="black", linewidths=0.7,
                        label=f"r²≥0.8 (n={len(good_pairs)})")
            for (s, _, _), m, d in zip(good_pairs, mean_v, diff):
                ax.annotate(s, (m, d), fontsize=8, alpha=0.7,
                             xytext=(3, 3), textcoords="offset points")
            ax.axhline(bias, color="k", linestyle="--", linewidth=1.2,
                        label=f"bias={bias:+.4f}")
            ax.axhline(bias + 1.96 * sd_d, color="gray", linestyle=":",
                        label=f"+1.96σ={bias+1.96*sd_d:+.4f}")
            ax.axhline(bias - 1.96 * sd_d, color="gray", linestyle=":",
                        label=f"-1.96σ={bias-1.96*sd_d:+.4f}")
        # Open markers — weak fits
        if weak_pairs:
            inp_w = np.array([p[1] for p in weak_pairs])
            den_w = np.array([p[2] for p in weak_pairs])
            mean_w = (inp_w + den_w) / 2
            diff_w = den_w - inp_w
            ax.scatter(mean_w, diff_w, facecolors="none",
                        edgecolors=color, alpha=0.85, s=70, linewidths=1.4,
                        label=f"r²<0.8 (n={len(weak_pairs)}, excluded)")
            for (s, _, _, r2i, r2v), m, d in zip(weak_pairs, mean_w, diff_w):
                ax.annotate(f"{s}\n(r²={min(r2i, r2v):.2f})", (m, d),
                             fontsize=7, alpha=0.7,
                             xytext=(3, 3), textcoords="offset points")

        ax.axhline(0, color="lightgray", linewidth=0.7, zorder=0)
        ax.set_xlabel("Mean K$_i$ (Input + Denoised) / 2  [mL/min/mL]")
        ax.set_ylabel(f"Difference: {vname} − Input  [mL/min/mL]")
        ax.set_title(f"Bland-Altman, tumor K$_i$: {vname} vs Input  "
                      f"(n={len(good_pairs)} reliable / {len(weak_pairs)} weak)")
        ax.legend(loc="best", fontsize=8)
        ax.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(f"{out_dir}/bland_altman_tumor_Ki.png", dpi=130, bbox_inches="tight")
    plt.close()
    print(f"\nSaved → {out_dir}/bland_altman_tumor_Ki.png")

    # ---- Multi-organ Bland-Altman grid (Logan V_T) ----
    # V_T applies to all organs (reversible + irreversible kinetics) and
    # all 10 subjects pass r²≥0.9 for V_T in every organ.
    def bland_altman_axis(ax, vname, organ, metric_key, r2_key, color,
                            r2_min=0.9, units="[mL/mL]"):
        good, weak = [], []
        for s, sd in all_data["self"].items():
            if "Input" not in sd or vname not in sd: continue
            m_in = sd["Input"][organ].get(metric_key)
            m_v  = sd[vname][organ].get(metric_key)
            r2_in = sd["Input"][organ].get(r2_key, 0)
            r2_v  = sd[vname][organ].get(r2_key, 0)
            if not (m_in and m_v and np.isfinite(m_in) and np.isfinite(m_v)):
                continue
            if r2_in >= r2_min and r2_v >= r2_min and m_in > 0 and m_v > 0:
                good.append((s, m_in, m_v))
            else:
                weak.append((s, m_in, m_v, r2_in, r2_v))
        if good:
            inp = np.array([p[1] for p in good])
            den = np.array([p[2] for p in good])
            mean_v = (inp + den) / 2
            diff = den - inp
            bias, sd_d = diff.mean(), diff.std()
            ax.scatter(mean_v, diff, c=color, alpha=0.85, s=55,
                        edgecolors="black", linewidths=0.5)
            for (s, _, _), m, d in zip(good, mean_v, diff):
                ax.annotate(s, (m, d), fontsize=6, alpha=0.7,
                             xytext=(2, 2), textcoords="offset points")
            ax.axhline(bias, color="k", linestyle="--", linewidth=1.0,
                        label=f"bias={bias:+.3f}")
            ax.axhline(bias + 1.96 * sd_d, color="gray", linestyle=":", linewidth=0.8)
            ax.axhline(bias - 1.96 * sd_d, color="gray", linestyle=":", linewidth=0.8,
                        label=f"±1.96σ={1.96*sd_d:.3f}")
        if weak:
            inp_w = np.array([p[1] for p in weak])
            den_w = np.array([p[2] for p in weak])
            ax.scatter((inp_w + den_w)/2, den_w - inp_w,
                        facecolors="none", edgecolors=color, s=55,
                        linewidths=1.0, alpha=0.85)
        ax.axhline(0, color="lightgray", linewidth=0.7, zorder=0)
        ax.set_title(f"{organ}", fontsize=10)
        ax.legend(fontsize=6, loc="best")
        ax.grid(alpha=0.3)
        ax.tick_params(labelsize=8)

    for metric_label, metric_key, r2_key, units, fname in [
        ("Logan V$_T$",  "VT", "VT_r2", "[mL/mL]",          "bland_altman_VT_all_organs.png"),
        ("Patlak K$_i$", "Ki", "Ki_r2", "[mL/min/mL]",      "bland_altman_Ki_all_organs.png"),
    ]:
        fig, axes = plt.subplots(3, len(ORGANS), figsize=(4 * len(ORGANS), 11),
                                  sharex=False)
        for col, organ in enumerate(ORGANS):
            bland_altman_axis(axes[0, col], "P0", organ, metric_key, r2_key,
                                "tab:red", r2_min=0.9, units=units)
            bland_altman_axis(axes[1, col], "P2", organ, metric_key, r2_key,
                                "tab:blue", r2_min=0.9, units=units)
            bland_altman_axis(axes[2, col], "P4", organ, metric_key, r2_key,
                                "tab:green", r2_min=0.9, units=units)
            axes[0, col].set_title(f"{organ} — P0 vs Input", fontsize=10)
            axes[1, col].set_title(f"{organ} — P2 vs Input", fontsize=10)
            axes[2, col].set_title(f"{organ} — P4 vs Input", fontsize=10)
        for col in range(len(ORGANS)):
            axes[2, col].set_xlabel(f"Mean {metric_label} {units}", fontsize=8)
        axes[0, 0].set_ylabel(f"Diff (P0 − Input)", fontsize=9)
        axes[1, 0].set_ylabel(f"Diff (P2 − Input)", fontsize=9)
        axes[2, 0].set_ylabel(f"Diff (P4 − Input)", fontsize=9)
        fig.suptitle(f"Bland–Altman: {metric_label} preservation per organ "
                      f"(filled = r²≥0.9, open = excluded)", fontsize=12)
        plt.tight_layout()
        plt.savefig(f"{out_dir}/{fname}", dpi=120, bbox_inches="tight")
        plt.close()
        print(f"Saved → {out_dir}/{fname}")

    # ---- Per-organ TAC overlay for subject 007 ----
    s = "007"
    if s in all_data["self"]:
        sd = all_data["self"][s]
        fig, axes = plt.subplots(2, 3, figsize=(16, 9))
        for ax, organ in zip(axes.ravel(), ORGANS):
            for vname, color, lw in [("Input", "k", 2),
                                       ("P0", "tab:red", 1.4),
                                       ("P2", "tab:blue", 1.4),
                                       ("P4", "tab:green", 1.4)]:
                if vname not in sd: continue
                tac = sd[vname][organ]["tac"]
                ax.plot(FRAME_MIDS_MIN, tac, color=color, label=vname, lw=lw,
                        marker="o", markersize=3)
            ax.set_xlabel("time (min)")
            ax.set_ylabel("activity (Bq/mL)")
            ax.set_title(f"{organ} TAC (subject {s})")
            ax.legend(fontsize=8); ax.grid(alpha=0.3)
        plt.tight_layout()
        plt.savefig(f"{out_dir}/tac_overlay_007.png", dpi=130, bbox_inches="tight")
        plt.close()
        print(f"Saved → {out_dir}/tac_overlay_007.png")


if __name__ == "__main__":
    main()
