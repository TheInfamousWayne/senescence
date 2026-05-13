#!/usr/bin/env python3
"""
Compare denoising methods using CRC/CV metrics from metrics.py CSV output.

Generates:
  1. Printed table: CRC per sphere size × method, CV × method
  2. Bar plot:  CRC comparison across sphere sizes for each method
  3. Scatter plot: CRC vs CV tradeoff

Usage:
  python compare_methods.py --csv results/metrics.csv --output_dir results/comparison
"""

import argparse
import csv
import os
import re

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def read_csv(csv_path):
    """Read metrics CSV. Returns list of dicts (one per row)."""
    rows = []
    with open(csv_path, newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            rows.append(row)
    return rows


def parse_sphere_cols(header):
    """Extract sphere diameters from CSV header columns named den_crc_X.XXmm."""
    diams = []
    for col in header:
        m = re.match(r"den_crc_([\d.]+)mm", col)
        if m:
            diams.append(float(m.group(1)))
    return sorted(set(diams))


def main():
    parser = argparse.ArgumentParser(description="Compare denoising methods from metrics CSV.")
    parser.add_argument("--csv", required=True, help="Path to metrics CSV from metrics.py")
    parser.add_argument("--output_dir", default="results/comparison",
                        help="Directory for output plots")
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)

    rows = read_csv(args.csv)
    if not rows:
        print("No data in CSV.")
        return

    # Detect sphere diameters from header
    header = list(rows[0].keys())
    diams = parse_sphere_cols(header)
    print(f"Sphere diameters found: {diams} mm")

    # Collect per-method data
    methods = [r["label"] for r in rows]

    # -----------------------------------------------------------------------
    # 1. Print table
    # -----------------------------------------------------------------------
    col_w = 12
    header_row = f"{'Method':<20}" + "".join(f"{'CRC '+str(d)+'mm':>{col_w}}" for d in diams) + f"{'Den CV':>{col_w}}"
    print("\n" + header_row)
    print("-" * len(header_row))

    method_crcs = {}  # method → list of CRC per diam
    method_cvs  = {}  # method → den_cv

    for row in rows:
        label = row["label"]
        crcs = []
        for d in diams:
            key = f"den_crc_{d:.2f}mm"
            crcs.append(float(row.get(key, "nan")))
        cv = float(row.get("den_cv", "nan"))
        method_crcs[label] = crcs
        method_cvs[label]  = cv
        crc_str = "".join(f"{c:>{col_w}.3f}" for c in crcs)
        print(f"{label:<20}{crc_str}{cv:>{col_w}.4f}")

    # Also print original for first row
    print("\n  (Original CRCs from first row for reference)")
    orig_crcs = [float(rows[0].get(f"orig_crc_{d:.2f}mm", "nan")) for d in diams]
    orig_cv   = float(rows[0].get("orig_cv", "nan"))
    crc_str = "".join(f"{c:>{col_w}.3f}" for c in orig_crcs)
    print(f"{'[original]':<20}{crc_str}{orig_cv:>{col_w}.4f}")

    # -----------------------------------------------------------------------
    # 2. Bar plot: CRC per sphere size per method
    # -----------------------------------------------------------------------
    n_diams   = len(diams)
    n_methods = len(methods)
    x = np.arange(n_diams)
    bar_w = 0.7 / max(n_methods, 1)

    fig, ax = plt.subplots(figsize=(max(8, n_diams * 2), 5))
    offsets = np.linspace(-(n_methods-1)/2, (n_methods-1)/2, n_methods) * bar_w

    for i, method in enumerate(methods):
        crcs = method_crcs[method]
        ax.bar(x + offsets[i], crcs, width=bar_w * 0.9, label=method)

    # Reference line at CRC = 1.0
    ax.axhline(1.0, color="black", linestyle="--", linewidth=1, label="Ideal CRC=1")
    ax.set_xticks(x)
    ax.set_xticklabels([f"{d:.2f} mm" for d in diams])
    ax.set_xlabel("Sphere diameter (mm)")
    ax.set_ylabel("CRC (denoised)")
    ax.set_title("CRC Comparison Across Methods")
    ax.legend()
    ax.set_ylim(0, max(1.3, ax.get_ylim()[1]))
    plt.tight_layout()
    bar_path = os.path.join(args.output_dir, "crc_comparison.png")
    plt.savefig(bar_path, dpi=150)
    plt.close()
    print(f"\nBar plot saved to {bar_path}")

    # -----------------------------------------------------------------------
    # 3. Scatter plot: Mean CRC vs CV
    # -----------------------------------------------------------------------
    fig, ax = plt.subplots(figsize=(6, 5))
    for method in methods:
        mean_crc = np.nanmean(method_crcs[method])
        cv = method_cvs[method]
        ax.scatter(cv, mean_crc, s=100, zorder=5)
        ax.annotate(method, (cv, mean_crc), textcoords="offset points", xytext=(6, 3))

    ax.set_xlabel("Coefficient of Variation (CV) — lower is better")
    ax.set_ylabel("Mean CRC — closer to 1.0 is better")
    ax.set_title("CRC vs CV Tradeoff")
    ax.axhline(1.0, color="black", linestyle="--", linewidth=0.8)
    plt.tight_layout()
    scatter_path = os.path.join(args.output_dir, "crc_cv_scatter.png")
    plt.savefig(scatter_path, dpi=150)
    plt.close()
    print(f"Scatter plot saved to {scatter_path}")


if __name__ == "__main__":
    main()
