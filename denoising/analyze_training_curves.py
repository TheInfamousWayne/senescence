#!/usr/bin/env python3
"""Parse per-subject training-loss curves out of the batch logs and assess
whether training has saturated.

Each batch log (one per phase) contains 10 subjects in sequence. We split
the log on the per-subject "phase X [<subj>]" header and extract every
"Epoch [k/50]  loss=…" line.

Saturation diagnostics per (phase, subject):
  - Δ_late = mean(loss over last 5 epochs)
  - Δ_early = mean(loss over first 5 epochs)
  - ratio = Δ_late / Δ_early  (smaller = more reduction)
  - last-5 slope (linear fit) — if |slope| / Δ_late > 0.01, training is
    still actively decreasing → consider more epochs.

Outputs:
  results/training_curves/<phase>_loss.png            — one curve per subject
  results/training_curves/saturation_summary.csv      — per (phase, subject) table
"""
import os
import re
import csv
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

LOGS = {
    "Phase 2 (N2N PET, fw=2)":  "/tmp/p2_batch.log",
    "Phase 4 (MR-guided N2N)":  "/tmp/p4_batch.log",
    "Phase 6 (N2 Neighbor MR)": "/tmp/p6_batch.log",
}
OUT_DIR = "results/training_curves"
os.makedirs(OUT_DIR, exist_ok=True)

# Two header formats appear in batch logs:
#   "phase 2 [007]"        (phase4 / phase6 batches — see batch_phase4.sh)
#   "[15:28:10] [007] training + inference …" (phase2 batch — see batch_phase2.sh)
HEADER_RE = re.compile(r"(?:phase\s*\d+\s*|\]\s*)\[(\d{3})\]", re.IGNORECASE)
EPOCH_RE  = re.compile(r"Epoch\s*\[(\d+)\s*/\s*(\d+)\]\s+loss=([0-9.eE+-]+)")


def parse_log(path):
    """Return {subject: [(epoch, loss), ...]}"""
    if not os.path.exists(path):
        return {}
    per_subj = {}
    current = None
    with open(path) as f:
        for line in f:
            m = HEADER_RE.search(line)
            if m:
                current = m.group(1)
                per_subj.setdefault(current, [])
                continue
            m = EPOCH_RE.search(line)
            if m and current is not None:
                ep, total, ls = int(m.group(1)), int(m.group(2)), float(m.group(3))
                per_subj[current].append((ep, total, ls))
    return per_subj


def saturation_metrics(losses):
    """Given [(epoch, total, loss), ...] for one run, return:
       n_epochs_seen, final_loss, ratio_late/early, last5_slope, frac_remaining_drop"""
    if len(losses) < 6:
        return dict(n=len(losses), final=np.nan, ratio=np.nan,
                    slope=np.nan, frac=np.nan, total=losses[0][1] if losses else None)
    eps = np.array([l[0] for l in losses])
    ls  = np.array([l[2] for l in losses])
    total = losses[0][1]
    early = ls[:5].mean()
    late  = ls[-5:].mean()
    ratio = late / max(early, 1e-12)
    # Last-5 slope (per epoch)
    A = np.c_[eps[-5:], np.ones(5)]
    slope, intercept = np.linalg.lstsq(A, ls[-5:], rcond=None)[0]
    # Project: at slope rate, what fraction of remaining drop in next 25 epochs?
    proj = ls[-1] + slope * 25
    proj = max(proj, 0)
    frac_remaining = (ls[-1] - proj) / max(ls[-1], 1e-12)
    return dict(n=len(losses), final=float(ls[-1]), ratio=float(ratio),
                slope=float(slope), frac=float(frac_remaining), total=int(total))


# Parse and plot per phase
all_metrics = []
for phase_name, log_path in LOGS.items():
    per_subj = parse_log(log_path)
    if not per_subj:
        print(f"[{phase_name}] no log/data, skipping")
        continue

    fig, ax = plt.subplots(figsize=(10, 6))
    cmap = plt.cm.tab10
    for i, (subj, runs) in enumerate(sorted(per_subj.items())):
        eps = [r[0] for r in runs]
        ls  = [r[2] for r in runs]
        if eps:
            ax.plot(eps, ls, color=cmap(i % 10), marker="o", markersize=3,
                    linewidth=1.4, label=f"{subj}")
        m = saturation_metrics(runs)
        m["phase"] = phase_name
        m["subject"] = subj
        all_metrics.append(m)
    ax.set_xlabel("epoch")
    ax.set_ylabel("training loss")
    ax.set_yscale("log")
    ax.set_title(f"Training loss — {phase_name}")
    ax.grid(alpha=0.3, which="both")
    ax.legend(title="subject", fontsize=8, ncol=2, loc="upper right")
    plt.tight_layout()
    slug = phase_name.lower().replace(" ", "_").replace("(", "").replace(")", "")
    out = f"{OUT_DIR}/{slug}_loss.png"
    plt.savefig(out, dpi=120, bbox_inches="tight")
    plt.close(fig)
    print(f"saved {out}  ({len(per_subj)} subjects)")

# Saturation summary CSV
rows = [["phase", "subject", "epochs", "total_epochs", "final_loss",
         "ratio_late/early", "last5_slope", "projected_remaining_frac"]]
for m in all_metrics:
    rows.append([m["phase"], m["subject"], m["n"], m.get("total"), m["final"],
                 m["ratio"], m["slope"], m["frac"]])
with open(f"{OUT_DIR}/saturation_summary.csv", "w") as f:
    w = csv.writer(f); w.writerows(rows)
print(f"saved {OUT_DIR}/saturation_summary.csv")

# Print per-phase summary
print("\nSaturation summary (per phase, averaged across subjects):")
print(f"{'phase':<28} | {'n_subj':>6} | {'avg final':>10} | "
      f"{'avg late/early':>15} | {'avg slope':>10} | {'projected drop':>16}")
print("-" * 100)
by_phase = {}
for m in all_metrics:
    by_phase.setdefault(m["phase"], []).append(m)
for ph, ms in by_phase.items():
    if not ms: continue
    finals = [m["final"] for m in ms if np.isfinite(m["final"])]
    ratios = [m["ratio"] for m in ms if np.isfinite(m["ratio"])]
    slopes = [m["slope"] for m in ms if np.isfinite(m["slope"])]
    fracs  = [m["frac"]  for m in ms if np.isfinite(m["frac"])]
    print(f"{ph:<28} | {len(ms):>6} | {np.mean(finals):>10.5f} | "
          f"{np.mean(ratios):>15.4f} | {np.mean(slopes):>+10.6f} | "
          f"{np.mean(fracs):>15.2%}")
print()
print("ratio_late/early ≪ 1 → loss has dropped a lot; near 1 → barely moved.")
print("|slope| × 25 epochs ÷ final ≈ projected_remaining_frac → if > 5%, "
      "more training might help.")
