#!/usr/bin/env python3
"""Direction A — clustering-stability evaluation of tumor heterogeneity.

For each subject's tumor ROI:
  • Take the 16-dim TAC of every tumor voxel.
  • Cluster with a Gaussian mixture model, K ∈ [1, 6], BIC-selected.
  • Compute per-method:
      - K_method            : number of BIC-optimal clusters
      - ARI(raw, method)    : voxel-level cluster correspondence
      - NMI(raw, method)    : information-theoretic correspondence
      - CV_intra ratio      : mean within-cluster CV / raw within-cluster CV
                              (lower = denoising reduced within-cluster spread)
      - centroid_dist_ratio : mean pairwise centroid distance / raw distance
                              (preserved ≈ 1; collapsed → 0)

Outputs:
  results/heterogeneity/per_subject_metrics.csv
  results/heterogeneity/<subject>_cluster_maps.png
"""
import argparse
import csv
import os
import sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
import nibabel as nib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.mixture import GaussianMixture
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score
from scipy.spatial.distance import pdist


def find_pet(subject):
    for d in ("test", "train"):
        p = f"/home/wsic/Projects/senescence/n2v/data/senescence/pet/{d}/{subject}.nii.gz"
        if os.path.exists(p): return p
    return None


METHOD_PATHS = {
    "Raw":         None,  # use input PET itself
    "P0":          "results/n2v2_clinical/pet/{s}.nii.gz",
    "P2":          "results/phase2_batch/pet/{s}.nii.gz",
    "P4":          "results/phase4_mr_guided/pet/{s}.nii.gz",
    "P5_DPS":      "results/paper_oneshot_batch/pet/{s}_oneshot.nii.gz",
    "P5b_pervox":  "results/paper_oneshot_pervox/pet/{s}_oneshot_pervox.nii.gz",
}


def load_method(name, subject, input_4d):
    if name == "Raw":
        return input_4d
    p = METHOD_PATHS[name].format(s=subject)
    if not os.path.exists(p):
        return None
    v = np.asarray(nib.load(p).dataobj, dtype=np.float32)
    return v if v.shape == input_4d.shape else None


def cluster_tumor(tacs_NxT, k_max=6, random_state=0):
    """Standardise → fit GMM at K=1..k_max → return BIC-best (K, labels, centroids).
    tacs_NxT: (n_voxels, 16). Centroids returned in standardised space."""
    scaler = StandardScaler().fit(tacs_NxT)
    X = scaler.transform(tacs_NxT)
    best = None
    for k in range(1, k_max + 1):
        if k > X.shape[0]: break
        gm = GaussianMixture(n_components=k, covariance_type="diag",
                              random_state=random_state, max_iter=200,
                              reg_covar=1e-4)
        gm.fit(X)
        bic = gm.bic(X)
        if best is None or bic < best[0]:
            best = (bic, k, gm)
    bic, K, gm = best
    labels = gm.predict(X)
    centroids = gm.means_
    return K, labels, centroids, scaler


def intra_cluster_cv(tacs_NxT, labels):
    """Mean over clusters of (std / |mean|) within each cluster, in raw TAC space.
    Computed per-frame then averaged, to avoid dominance by any one frame."""
    K = labels.max() + 1
    cvs = []
    for k in range(K):
        sub = tacs_NxT[labels == k]
        if sub.shape[0] < 2: continue
        mu = sub.mean(axis=0); sd = sub.std(axis=0)
        cv = sd / np.maximum(np.abs(mu), 1e-6)
        cvs.append(cv.mean())
    return float(np.mean(cvs)) if cvs else float("nan")


def centroid_dist(centroids):
    """Mean pairwise Euclidean distance between cluster centroids (standardised)."""
    if centroids.shape[0] < 2: return 0.0
    return float(pdist(centroids).mean())


def evaluate_subject(subject, masks_npz, k_max=6):
    pet_path = find_pet(subject)
    if pet_path is None: return None
    input_4d = np.asarray(nib.load(pet_path).dataobj, dtype=np.float32)

    masks = np.load(masks_npz)
    tumor = masks["tumor_mask"]
    n_vox = int(tumor.sum())
    if n_vox < 30:
        print(f"[{subject}] tumor only {n_vox} voxels — skipping")
        return None

    # Raw clustering as the reference labelling
    raw_tacs = input_4d[tumor]            # (n_vox, 16)
    K_raw, lbl_raw, cent_raw, _ = cluster_tumor(raw_tacs, k_max=k_max)
    cv_raw = intra_cluster_cv(raw_tacs, lbl_raw)
    cd_raw = centroid_dist(cent_raw)

    rows = []
    label_maps = {}
    for name in METHOD_PATHS:
        vol = load_method(name, subject, input_4d)
        if vol is None:
            rows.append((name, np.nan, np.nan, np.nan, np.nan, np.nan, np.nan))
            label_maps[name] = None
            continue
        tacs = vol[tumor]
        K, lbl, cent, _ = cluster_tumor(tacs, k_max=k_max)
        ari = adjusted_rand_score(lbl_raw, lbl)
        nmi = normalized_mutual_info_score(lbl_raw, lbl)
        cv  = intra_cluster_cv(tacs, lbl)
        cv_ratio = cv / cv_raw if cv_raw > 0 else np.nan
        cd  = centroid_dist(cent)
        cd_ratio = cd / cd_raw if cd_raw > 0 else np.nan
        rows.append((name, K, ari, nmi, cv, cv_ratio, cd_ratio))
        label_maps[name] = (lbl, K)

    return {
        "subject": subject,
        "tumor_voxels": n_vox,
        "K_raw": K_raw,
        "cv_raw": cv_raw,
        "cd_raw": cd_raw,
        "rows": rows,
        "label_maps": label_maps,
        "tumor_mask": tumor,
        "input_4d": input_4d,
    }


def plot_cluster_maps(result, out_path):
    """For each method, show a central axial slice with tumor voxels coloured
    by cluster id. Side-by-side comparison."""
    tumor = result["tumor_mask"]
    inp = result["input_4d"].mean(-1)
    methods = list(result["label_maps"].keys())
    # Find a slice that contains the most tumor voxels
    z_counts = tumor.sum(axis=(0, 1))
    z_best = int(np.argmax(z_counts))
    fig, axes = plt.subplots(1, len(methods), figsize=(3 * len(methods), 3.5))
    if len(methods) == 1: axes = [axes]
    vmin, vmax = np.percentile(inp[inp > 0], (5, 95))
    for ax, name in zip(axes, methods):
        ax.imshow(inp[:, :, z_best].T, cmap="gray", vmin=vmin, vmax=vmax,
                   origin="lower")
        info = result["label_maps"].get(name)
        if info is not None:
            lbl, K = info
            # Build a per-voxel label map for this slice
            map3d = np.full(tumor.shape, -1, dtype=int)
            map3d[tumor] = lbl
            sl = map3d[:, :, z_best]
            mask = sl >= 0
            # Overlay coloured clusters
            cmap = plt.get_cmap("tab10")
            for k in range(K):
                m = (sl == k)
                if m.any():
                    ax.contour(m.T, levels=[0.5], colors=[cmap(k)], linewidths=1.5)
            ax.set_title(f"{name}  (K={K})", fontsize=10)
        else:
            ax.set_title(f"{name}  (n/a)", fontsize=10)
        ax.set_xticks([]); ax.set_yticks([])
    fig.suptitle(f"Subject {result['subject']} — tumor cluster maps  "
                  f"(z={z_best}, n_tumor={result['tumor_voxels']})",
                  fontsize=11)
    plt.tight_layout()
    plt.savefig(out_path, dpi=130, bbox_inches="tight")
    plt.close(fig)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--subjects", default="all",
                    help="Comma-separated subject IDs, or 'all'.")
    p.add_argument("--out_dir", default="results/heterogeneity")
    p.add_argument("--k_max", type=int, default=6)
    p.add_argument("--no_plots", action="store_true")
    args = p.parse_args()

    if args.subjects == "all":
        subjects = [f"{i:03d}" for i in range(1, 11)]
    else:
        subjects = [s.strip() for s in args.subjects.split(",")]
    os.makedirs(args.out_dir, exist_ok=True)

    all_rows = []
    for s in subjects:
        masks_npz = f"paper/masks/{s}_kinetic.npz"
        if not os.path.exists(masks_npz):
            print(f"[{s}] no masks, skip"); continue
        print(f"\n=== {s} ===")
        r = evaluate_subject(s, masks_npz, k_max=args.k_max)
        if r is None: continue
        print(f"  Raw clustering: K={r['K_raw']}  CV_intra={r['cv_raw']:.3f}  "
              f"centroid_dist={r['cd_raw']:.3f}")
        print(f"  {'method':<8} {'K':>2} {'ARI':>6} {'NMI':>6} "
              f"{'CV_intra':>9} {'CV_ratio':>9} {'cd_ratio':>9}")
        for name, K, ari, nmi, cv, cv_r, cd_r in r["rows"]:
            all_rows.append([s, r["tumor_voxels"], r["K_raw"], name,
                              K, ari, nmi, cv, cv_r, cd_r])
            print(f"  {name:<8} {K!s:>2} {ari:>6.3f} {nmi:>6.3f} "
                  f"{cv:>9.3f} {cv_r:>9.3f} {cd_r:>9.3f}")
        if not args.no_plots:
            plot_cluster_maps(r, f"{args.out_dir}/{s}_cluster_maps.png")

    # CSV
    csv_path = f"{args.out_dir}/per_subject_metrics.csv"
    with open(csv_path, "w") as f:
        w = csv.writer(f)
        w.writerow(["subject", "tumor_voxels", "K_raw", "method",
                     "K_method", "ARI_vs_raw", "NMI_vs_raw",
                     "CV_intra_method", "CV_ratio", "centroid_dist_ratio"])
        w.writerows(all_rows)
    print(f"\nSaved → {csv_path}")

    # Aggregate per method
    print("\n" + "=" * 78)
    print("Aggregate over subjects: mean ± SD per method")
    print("=" * 78)
    methods = list(METHOD_PATHS.keys())
    print(f"{'method':<8} {'⟨K⟩':>8} {'⟨ARI⟩':>9} {'⟨NMI⟩':>9} "
          f"{'⟨CV_ratio⟩':>12} {'⟨cd_ratio⟩':>12}")
    for m in methods:
        K_vals = [r[4] for r in all_rows if r[3] == m and not np.isnan(r[4])]
        ari_vals = [r[5] for r in all_rows if r[3] == m and not np.isnan(r[5])]
        nmi_vals = [r[6] for r in all_rows if r[3] == m and not np.isnan(r[6])]
        cvr_vals = [r[8] for r in all_rows if r[3] == m and not np.isnan(r[8])]
        cdr_vals = [r[9] for r in all_rows if r[3] == m and not np.isnan(r[9])]
        def fmt(vs):
            return f"{np.mean(vs):.3f}±{np.std(vs):.3f}" if vs else "—"
        print(f"{m:<8} {fmt(K_vals):>8} {fmt(ari_vals):>9} {fmt(nmi_vals):>9} "
              f"{fmt(cvr_vals):>12} {fmt(cdr_vals):>12}")


if __name__ == "__main__":
    main()
