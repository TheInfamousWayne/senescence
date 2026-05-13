# Denoising pipeline — setup and execution

Operational guide for running the self-supervised denoising pipeline on
the senescence PET tracer dataset.

For methods, results, and scientific discussion → see
`results/report/senescence_denoising_report.pdf`.
For the research roadmap → see `PLAN.md`.

> Legacy phantom-tool docs: `README_phantom_tool.md`.

## Environment

### Conda (recommended)

```bash
conda env create -f environment.yml
conda activate senescence-denoising
```

### Pip / venv

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
# For GPU torch replace torch==2.0.1 with the matching CUDA wheel from
# https://pytorch.org/get-started/locally/
```

### Existing `n2v_new` env on this machine

```bash
conda activate n2v_new
# or:  conda run --no-capture-output -n n2v_new python <script>.py
```

Do **not** install into the system Python. Always use a project-local env.

## Data paths

| Asset | Path |
|---|---|
| Dynamic 4D PET NIfTI | `n2v/data/senescence/pet/{train,test}/<subj>.nii.gz` |
| Static 3D MR NIfTI | `/mount/ssd/datasets/Francisco/Mouse Experiments/2022-11-16-FrRe-Ise-22-02/nifti/mri/<subj>/<subj>.nii.gz` |
| ROI CSVs (PET / MR) | `.../dicoms/roi_{pet,mri}/<subj>/<organ>.csv` |
| Kinetic CSV | `.../dicoms/roi_graphs/<subj>/kinetic_analysis.csv` |
| Slicer-ready dataset (built by us) | `dataset/slicer_ready/<subj>/` |

## Run rules (read first)

1. **CSV → NIfTI coords:** the ROI CSVs are in DICOM-LPS, our NIfTIs are
   RAS. Negate x and y on the CSV before applying any NIfTI inverse
   affine — `coords[:, 0:2] *= -1`. All bundled scripts already do this.

2. **PET ↔ MR coregistration:** the NIfTIs are already aligned (VivoQuant
   handles it pre-export). Use the identity world map; do **not** apply
   `Transformation/*.trf` again.

3. **Long jobs through `screen`:**
   ```bash
   screen -dmS <name> bash -lc '<command> 2>&1 | tee /tmp/<name>.log'
   ```

## Pipeline

### 1. Build the dataset (one-time, fast)

```bash
python prepare_slicer_dataset.py     # labelmaps + time-mean PET
python resample_mr_to_pet.py         # MR onto PET grid (identity)
python make_seg_nrrd_slicerio.py     # Slicer .seg.nrrd with organ names
python sanity_roi_overlay.py         # per-subject overlay PNGs
```

Outputs in `dataset/slicer_ready/<subj>/`. To inspect in **3D Slicer 5.10+**:
drag-drop `<subj>_pet_meantime.nii.gz` plus `<subj>_roi_pet.seg.nrrd` onto
the main window.

### 2. Denoising (long, GPU)

```bash
screen -dmS p2 bash -lc './batch_phase2.sh 2>&1 | tee /tmp/p2.log'   # GPU: N2N on PET frames
screen -dmS p4 bash -lc './batch_phase4.sh 2>&1 | tee /tmp/p4.log'   # MR-guided N2N
screen -dmS p6 bash -lc './batch_phase6.sh 2>&1 | tee /tmp/p6.log'   # Neighbor2Neighbor for MR
```

ETA: ~20 min/subject on a 4090 for PET (4D, 16 frames + TTA), ~5 min for
MR (3D + TTA). Outputs in `results/phase{2,4,6}*/.../<subj>.nii.gz`.

### 3. Evaluation

```bash
python eval_phases_all.py            # multi-phase AUC table
python phase3_kinetic_eval_v2.py     # Patlak K_i, Logan V_T, SUV
python plot_tacs_all.py              # per-subject TAC overlays
python build_report.py               # rebuild the PDF
```

## Scripts at a glance

| File | Purpose |
|---|---|
| `prepare_slicer_dataset.py` | Build ROI labelmaps from CSVs (LPS→RAS) |
| `resample_mr_to_pet.py` | Identity-resample MR onto PET grid |
| `make_seg_nrrd_slicerio.py` | Labelmaps → Slicer `.seg.nrrd` |
| `sanity_roi_overlay.py` | Per-subject overlay PNGs (verification) |
| `n2v_denoise.py` | Phase 0 — N2V2 baseline |
| `n2v_phase1.py` | Phase 1 backbone (2.5D + Hann + L1+SSIM) |
| `n2v_phase1_5.py` | Phase 1.5 (multi-orient + median TTA) |
| `n2v_phase2_n2n.py` | Phase 2 — N2N across PET time frames |
| `n2v_phase4_mr_guided.py` | Phase 4 — MR-guided N2N |
| `n2v_phase6_mri_n2n.py` | Phase 6 — Neighbor2Neighbor for MR |
| `eval_organ_tac.py` | Per-organ TAC AUC (one subject) |
| `eval_phases_all.py` | Multi-subject multi-phase AUC table |
| `phase3_kinetic_eval_v2.py` | Patlak K_i / Logan V_T / SUV |
| `plot_tacs_all.py` | Per-subject TAC overlay PNGs |
| `build_report.py` | Rebuild the PDF report |
| `batch_phase{2,4,6}.sh` | Per-phase batch shells |

## Directory layout

```
denoising/
├── README.md                          # this file
├── PLAN.md                            # research roadmap
├── environment.yml / requirements.txt
├── dataset/slicer_ready/<NNN>/        # Slicer-loadable bundles per subject
├── results/
│   ├── n2v2_clinical/pet/             # Phase 0 outputs
│   ├── phase{1,1_5_median}/           # Phase 1, 1.5 outputs
│   ├── phase2_batch/pet/              # Phase 2 (current PET winner)
│   ├── phase4_mr_guided/pet/          # Phase 4
│   ├── phase6_mri_n2n/mri/            # Phase 6
│   ├── phase3_kinetic/                # kinetic eval + TAC overlays
│   ├── phase4_eval/                   # multi-phase AUC tables
│   ├── roi_verification/              # ROI overlay PNGs
│   └── report/                        # PDF report
└── *.py / *.sh
```
