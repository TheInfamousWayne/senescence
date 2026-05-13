# Senescence

Biomedical image denoising research platform for a preclinical PET tracer of
cellular senescence (10 mice, dynamic 4D PET + static 3D MRI + 6 organ ROIs +
kinetic CSVs).

## Repository layout

```
senescence/
├── CLAUDE.md                # Project-level instructions
├── denoising/               # Primary working dir
│   ├── README.md            # Detailed methods walkthrough
│   ├── PAPER_PLAN.md        # Top-venue paper plan + heterogeneity extension
│   ├── PLAN.md              # Original denoising plan (Phases 0–6)
│   ├── paper/               # Paper-track method: score net + kinetic posterior
│   ├── results/report/      # Built PDF report (auto-generated)
│   ├── n2v_phase*.py        # Phase 0–6 self-supervised denoisers
│   ├── build_report.py      # Rebuilds the PDF report from results/
│   ├── eval_phases_all.py   # Organ-TAC AUC eval across phases
│   ├── phase3_kinetic_eval_v2.py  # Patlak K_i / Logan V_T eval
│   ├── plot_*.py            # Visualisation / comparison scripts
│   └── batch_*.sh           # Subject-batch drivers
├── phantom_dataset/         # QIN PET phantom data (validation)
├── pytorch-noise2void/      # (gitignored) PyTorch N2V vendored
└── n2v/                     # (gitignored) TensorFlow N2V vendored, data + models
```

## Methods implemented

- **Phase 0** — Noise2Void V2 (N2V2) baseline
- **Phase 1 / 1.5** — 2.5D U-Net + Hann-windowed tiling + multi-orient + median TTA
- **Phase 2** — Noise2Noise across PET time frames (current best PET-only baseline)
- **Phase 4** — MR-guided Noise2Noise (PET + MR input channels)
- **Phase 5** — One-shot DPS: noise-conditional score prior + kinetic posterior
  gradient ascent (the paper-track method). Scalar K_obs prior.
- **Phase 5b** — Same as Phase 5 with per-voxel K_obs map (Direction-B ablation).
- **Phase 6** — Neighbor2Neighbor for static MR (in the codebase; excluded from
  the headline report due to oversmoothing).

## Headline result

Across the 8 subjects with reliable input Patlak fit (r² ≥ 0.8):

| Method                          | Tumor K_i / input  | Tumor V_T / input |
|--------------------------------- |------------------- |------------------- |
| Phase 0 (N2V2)                  | 0.86 ± 0.28       | 0.84 ± 0.09       |
| Phase 2 (N2N fw=2)              | 0.95 ± 0.13       | 0.98 ± 0.05       |
| Phase 4 (MR-guided N2N)         | 0.92 ± 0.11       | 0.94 ± 0.09       |
| **Phase 5 (one-shot DPS)**      | **1.006 ± 0.052** | 0.92 ± 0.13       |

Plus a dose-reduction sweep (n=48 (subject, dose) points): denoiser holds
Patlak fit r² ≈ 0.98 across the full 32× dose reduction, while raw thinned
input collapses to r² = 0.84 ± 0.28 at 3 % dose.

Full report: [`denoising/results/report/senescence_denoising_report.pdf`](denoising/results/report/senescence_denoising_report.pdf).

## Environment

- TensorFlow 2.10 / 2.13 for Phases 0, 1, 1.5
- PyTorch 2.x for Phases 2, 4, 5, 5b, 6 (score model + DPS)
- nibabel, scipy, sklearn, scikit-image, reportlab

See `denoising/environment.yml` and `denoising/requirements.txt`.

## Citation

Paper in preparation — see `denoising/paper/theory.md` and
`denoising/PAPER_PLAN.md`.
