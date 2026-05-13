#!/usr/bin/env python3
"""Generate per-subject 6-organ TAC overlay plots (Input vs P0 vs P2)
for every subject in results/phase3_kinetic/all_kinetic_v2.json.

Output: results/phase3_kinetic/tac_overlay_<subj>.png  (10 files)
        results/phase3_kinetic/tac_grid_all.png        (combined grid)
"""
import json
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

FRAME_MIDS_MIN = [0.25, 0.75, 1.25, 1.75, 2.25, 2.75, 3.25, 3.75, 4.25, 4.75,
                  7.5, 15.0, 25.0, 35.0, 45.0, 55.0]
ORGANS = ["liver", "kidney", "tumor", "muscle", "intestine", "blood"]

with open("results/phase3_kinetic/all_kinetic_v2.json") as f:
    data = json.load(f)

# Use the "self" blood-TAC variant (each variant uses its own blood)
all_d = data["self"]
subjects = sorted(all_d.keys())
print(f"Subjects: {subjects}")

# Per-subject 6-organ plot
for subj in subjects:
    sd = all_d[subj]
    fig, axes = plt.subplots(2, 3, figsize=(16, 9))
    for ax, organ in zip(axes.ravel(), ORGANS):
        for vname, color, lw, ls in [
            ("Input",       "black",     2.0, "-"),
            ("P0",          "tab:red",   1.4, "--"),
            ("P2",          "tab:blue",  1.4, "--"),
            ("P4",          "tab:green", 1.4, "--"),
            ("P5",          "goldenrod", 1.6, "--"),
            ("P5b",         "tab:orange",1.6, ":"),
        ]:
            if vname not in sd or organ not in sd[vname]:
                continue
            tac = sd[vname][organ]["tac"]
            ax.plot(FRAME_MIDS_MIN, tac, color=color, label=vname, lw=lw,
                    linestyle=ls, marker="o", markersize=3)
        ax.set_xlabel("time (min)")
        ax.set_ylabel("activity (Bq/mL)")
        ax.set_title(f"{organ}", fontsize=11)
        ax.legend(fontsize=8); ax.grid(alpha=0.3)
    fig.suptitle(f"Subject {subj} — TAC: Input (black) / P0 N2V2 (red) / P2 N2N (blue) / "
                  f"P4 MR-guided (green) / P5 DPS scalar K (gold) / P5b DPS per-voxel K (orange)",
                  fontsize=10)
    plt.tight_layout()
    out = f"results/phase3_kinetic/tac_overlay_{subj}.png"
    plt.savefig(out, dpi=110, bbox_inches="tight")
    plt.close(fig)
    print(f"saved {out}")

# Combined grid: 10 subjects (rows) × 6 organs (cols)
fig, axes = plt.subplots(len(subjects), len(ORGANS),
                          figsize=(4 * len(ORGANS), 3.0 * len(subjects)))
for si, subj in enumerate(subjects):
    sd = all_d[subj]
    for oi, organ in enumerate(ORGANS):
        ax = axes[si, oi]
        for vname, color, lw, ls in [
            ("Input",       "black",      2.0, "-"),
            ("P0",          "tab:red",    1.2, "--"),
            ("P2",          "tab:blue",   1.2, "--"),
            ("P4",          "tab:green",  1.2, "--"),
            ("P5",          "goldenrod",  1.4, "--"),
            ("P5b",         "tab:orange", 1.4, ":"),
        ]:
            if vname not in sd or organ not in sd[vname]:
                continue
            tac = sd[vname][organ]["tac"]
            ax.plot(FRAME_MIDS_MIN, tac, color=color, label=vname, lw=lw,
                    linestyle=ls, marker="o", markersize=2)
        if si == 0:
            ax.set_title(organ, fontsize=11, fontweight="bold")
        if oi == 0:
            ax.set_ylabel(f"{subj}\nBq/mL", fontsize=9)
        if si == len(subjects) - 1:
            ax.set_xlabel("time (min)")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=6, loc="best", framealpha=0.85)
plt.tight_layout()
out_grid = "results/phase3_kinetic/tac_grid_all.png"
plt.savefig(out_grid, dpi=100, bbox_inches="tight")
plt.close(fig)
print(f"saved {out_grid}")
