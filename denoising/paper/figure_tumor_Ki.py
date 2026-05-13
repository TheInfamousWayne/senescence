#!/usr/bin/env python3
"""Bar+error figure: tumor Patlak K_i preservation across 5 denoising methods.

Numbers come from the existing aggregated tables:
  P0, P2, P4   →  results/phase3_kinetic/all_kinetic_v2.json (self-blood, r²≥0.9)
  Tweedie, DPS →  results/paper_oneshot_batch/tumor_kinetics_summary.csv
"""
import os
import csv
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def load_oneshot_summary(path):
    """Return per-subject (K_in, K_l0, K_l1, r2_K_in) tuples."""
    rows = []
    with open(path) as f:
        r = csv.DictReader(f)
        for row in r:
            rows.append((float(row["K_in"]),
                          float(row["K_l0"]),
                          float(row["K_l1"]),
                          float(row["r2_K_in"])))
    return rows


def load_phase3_ratios(jpath, variant, organ="tumor",
                        r2_min=0.8, metric="Ki", r2_key="Ki_r2"):
    """Return list of (denoised/input) ratios across subjects."""
    with open(jpath) as f:
        d = json.load(f)
    out = []
    for s, sd in d["self"].items():
        if "Input" not in sd or variant not in sd: continue
        if organ not in sd["Input"] or organ not in sd[variant]: continue
        m_in = sd["Input"][organ].get(metric)
        r2_in = sd["Input"][organ].get(r2_key, 0)
        m_v = sd[variant][organ].get(metric)
        if (m_in and m_v and np.isfinite(m_in) and np.isfinite(m_v) and
            r2_in >= r2_min and m_in > 0):
            out.append(m_v / m_in)
    return out


def main():
    out_dir = "results/paper_oneshot_batch"
    os.makedirs(out_dir, exist_ok=True)

    # Existing baselines (from Phase 3 v2 JSON, r²≥0.8 filter)
    p3 = "results/phase3_kinetic/all_kinetic_v2.json"
    p0 = load_phase3_ratios(p3, "P0", r2_min=0.8)
    p2 = load_phase3_ratios(p3, "P2", r2_min=0.8)
    p4 = load_phase3_ratios(p3, "P4", r2_min=0.8)

    # Paper-track results
    oneshot = load_oneshot_summary(f"{out_dir}/tumor_kinetics_summary.csv")
    # Filter same way: input Patlak r² ≥ 0.8 AND K_in > 0
    good = [(K_in, K0, K1) for (K_in, K0, K1, r2) in oneshot
             if r2 >= 0.8 and K_in > 0]
    tweedie = [K0 / K_in for (K_in, K0, _) in good]
    dps     = [K1 / K_in for (K_in, _, K1) in good]

    # P5b — per-voxel K_obs prior
    p5b_csv = "results/paper_oneshot_pervox/tumor_kinetics_pervox_summary.csv"
    p5b = []
    if os.path.exists(p5b_csv):
        with open(p5b_csv) as f:
            r = csv.DictReader(f)
            for row in r:
                K_in = float(row["K_in"]); r2 = float(row["r2_K_in"])
                K_b  = float(row["K_P5b_pervox"])
                if r2 >= 0.8 and K_in > 0:
                    p5b.append(K_b / K_in)

    methods = [
        ("Phase 0\n(N2V2)",              p0,      "tab:red"),
        ("Phase 2\n(N2N fw=2)",          p2,      "tab:blue"),
        ("Phase 4\n(MR-guided N2N)",     p4,      "tab:green"),
        ("Bare Tweedie\n(score, λ_K=0)", tweedie, "tab:purple"),
        ("One-shot DPS\n(scalar K, λ=1)",dps,     "goldenrod"),
        ("One-shot DPS\n(per-vox K, λ=1)", p5b,   "tab:orange"),
    ]

    means = [np.mean(r) for _, r, _ in methods]
    sds   = [np.std(r)  for _, r, _ in methods]
    ns    = [len(r)     for _, r, _ in methods]
    cols  = [c          for _, _, c in methods]
    labels = [n         for n, _, _ in methods]

    fig, ax = plt.subplots(figsize=(13, 6.5))
    x = np.arange(len(methods))
    bars = ax.bar(x, means, yerr=sds, color=cols, alpha=0.85,
                   edgecolor="black", linewidth=0.8,
                   capsize=8, error_kw=dict(lw=1.4, ecolor="black"))
    # Scatter raw points
    rng = np.random.default_rng(0)
    for i, (_, r, _) in enumerate(methods):
        jitter = rng.uniform(-0.15, 0.15, size=len(r))
        ax.scatter(np.full(len(r), i) + jitter, r,
                    color="black", alpha=0.5, s=18, zorder=3)
    ax.axhline(1.0, color="black", linestyle="--", linewidth=1, alpha=0.5)
    ax.set_xticks(x); ax.set_xticklabels(labels, fontsize=10)
    ax.set_ylabel("Tumor K$_i$ preservation ratio (denoised / input)",
                   fontsize=11)
    ax.set_title("Tumor Patlak K$_i$ preservation across methods   "
                  "(input r²$_K$ ≥ 0.8)", fontsize=12)
    ax.set_ylim(0.4, 1.7)
    ax.grid(axis="y", alpha=0.3)
    for i, (m, sd, n) in enumerate(zip(means, sds, ns)):
        ax.text(i, m + sd + 0.04, f"{m:.3f}\n±{sd:.3f}\n(n={n})",
                ha="center", fontsize=9.5)

    plt.tight_layout()
    out_path = f"{out_dir}/figure_tumor_Ki_5methods.png"
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved → {out_path}")

    print(f"\n{'method':<28}  {'n':>3}  {'mean ± sd':>14}")
    for (label, _, _), m, sd, n in zip(methods, means, sds, ns):
        flat = label.replace("\n", " ")
        print(f"{flat:<28}  {n:>3}  {m:>6.3f} ± {sd:.3f}")


if __name__ == "__main__":
    main()
