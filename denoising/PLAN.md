# Denoising research plan — PET/MRI senescence tracer study

Last updated: 2026-05-12.

## Context

- Novel preclinical PET tracer for senescence imaging.
- 10 mouse subjects: dynamic 4D PET (16 frames, 30s × 10 + 5min + 600s × 5) + static 3D MR + 6 organ ROIs (liver, kidney, tumor, muscle, intestine, blood) + per-organ kinetic CSVs (incl. blood-pool input function).
- PET 256×256×159×16 (0.39×0.40×0.82 mm). MR 128×92×256 isotropic 0.25 mm.
- PET and MR are pre-coregistered by VivoQuant (NIfTIs share a world frame). ROI csvs are in DICOM-LPS; flip x,y before applying to NIfTI affines.
- Primary goal: denoise PET (and later MR) while preserving the quantitative biomarkers the tracer paper needs.

## Where we are (2026-05-12)

- **Phase 1** (2.5D + Hann tiles + GroupNorm + L1+SSIM) done.
- **Phase 1.5** (multi-orientation training + edge-aware TV + air-L2 + median TTA) done — kills criss-cross artifact via median across axes.
- **Phase 2** (Noise2Noise across time frames, fw=2) done on all 10 subjects. Validated:
  - per-organ AUC ratio across 10 subjects: **liver 0.98, kidney 0.99, tumor 0.96, muscle 1.01, intestine 0.98, blood 0.97** (Phase 0 N2V2 was 0.91–0.95 — Phase 2 wins on every organ).
  - air noise ≤ input (Phase 0 inflated air 4×).
  - voxel-wise correlation 0.95+; CV reduced ~35% in body.
- **fw sweep** on 007: fw=2 is optimal. fw=3, fw=4 lose 15–20% on tumor/muscle.
- **Coregistration**: PET and MR already aligned in NIfTI (Slicer overlay confirms); `.trf` from VivoQuant is a historical record, not a transform to re-apply.
- **ROI alignment**: `roi_pet/*.csv` and `roi_mri/*.csv` are in DICOM-LPS. After x,y sign flip, per-voxel value match = 1.0000 vs csv for every organ in every subject.

## Phase 3 — quantification preservation (kinetic parameters) — IN PROGRESS

**Why this is the must-have**: AUC-ratio in an ROI ("we kept 98% of activity") isn't what PET reviewers ask for. They ask for Patlak K_i, Logan V_T, SUV_peak — the actual biomarkers the tracer paper reports.

**Plan**:
1. Read per-organ TACs from `dicoms/roi_graphs/<subj>/kinetic_analysis.csv` (already contains blood-pool input function).
2. For each subject and each variant (Input, P0, P2 fw=2):
   - Extract per-frame organ TAC (re-derive from our NIfTI + ROI, so input vs denoised are sampled identically).
   - Compute **Patlak K_i** for tumor and reference tissues (blood as input function).
   - Compute **Logan V_T** for reversible binding regions.
   - Report **SUV peak**, **SUV mean (at peak frame)**.
3. Bland-Altman and ICC across the 10 subjects: P2 K_i vs Input K_i.
4. Pass criterion: K_i agreement within 5%, no systematic bias, ICC > 0.9.

## Phase 4 — MR-guided PET denoising

**Why**: PET/MR are now voxel-aligned, so MR can serve as a structural prior. Should reduce edge bleed (Phase 2's main remaining weakness) and improve K_i fidelity on small organs (tumor, blood pool).

**Plan**:
1. Modify `n2v_phase2_n2n.py` to accept 4-channel 2.5D input: 3 adjacent PET slices + 1 MR slice (resampled to PET grid via identity world map).
2. Add an anatomical edge-similarity term: penalize PET gradient where MR gradient is small, allow PET edges where MR has them.
3. Train Phase 4 on the same N2N supervision (frame_a → frame_b).
4. Evaluate against Phase 3 metrics. Expected gain: 1–2% AUC, sharper organ boundaries.
5. Literature: Schaefferkoetter 2017 (MR-guided low-dose PET), Cui 2022 (anatomically aware PET).

## Phase 5 — SOTA comparison (publishable methods paper requires this)

Three baseline classes:
- **Self-supervised**: Neighbor2Neighbor (Huang 2021), Blind2Unblind (Wang 2022), Recorrupted2Recorrupted (Pang 2021).
- **Diffusion**: DDM2 (Xiang 2023, originally for MR — adaptable), CoreDiff (Lin 2024, designed for low-count PET), DiffBIR fine-tuned on PET (submodels already present).
- **Classical**: 4D Gaussian, non-local means, HYPR-LR for dynamic PET.

Each evaluated against Phase 3 metrics on the same 10 subjects.

## Phase 6 — MR denoising (parallel track)

Static MR cannot use N2N. Two candidates:
- **Neighbor2Neighbor**: subsample MR into two interleaved noisy realizations, train as N2N.
- **Recorrupted-to-Recorrupted**: add synthetic noise to a single MR, train to invert.

Evaluate on per-organ intensity preservation and visual sharpness.

## Beyond denoising — what this dataset can show

Ranked by impact / feasibility:

1. **Tracer characterization paper** (primary scientific output). Per-organ TACs, Patlak K_i tumor vs reference, demonstrates tracer specificity.
2. **Tracer uptake vs histology**: correlate tracer K_i with p16 / p21 / SA-β-gal staining (if Pathology folder has these). Confirms the senescence claim.
3. **Parametric Patlak imaging**: whole-body K_i map post-denoising. Striking visual figure for the paper.
4. **Radiomics on denoised PET**: texture features in tumor vs reference. Feasibility study with n=10; needs larger cohort to publish standalone.
5. **MR-PET feature fusion** for tumor segmentation. Builds on Phase 4.
6. **Longitudinal monitoring** if pre/post-treatment data exists.

## Execution order

1. **Phase 3 (kinetic preservation)** — 3–5 days. Highest priority. Converts "we preserve activity" into "we preserve quantitative biomarkers". *Currently active.*
2. **Tracer characterization paper draft** — uses Phase 3 outputs. Runs in parallel.
3. **Phase 4 (MR-guided PET)** — 1 week. Strong novelty for methods paper.
4. **Phase 5 (SOTA comparison)** — 1–2 weeks.
5. **Phase 6 (MR denoising)** — 3 days, parallel.
6. **Radiomics + multimodal fusion** — exploratory, post-papers.

## Self-critique

- Patlak assumes irreversible binding. For senescence tracers this may or may not hold — must check linear fit residuals; if non-linear, use Logan or 2TCM.
- Image-derived input function from blood-pool ROI is noisy (~5 voxels). The kinetic_analysis.csv already has this; trust its blood TAC for now, re-derive from our denoised PET as a check.
- Bland-Altman with n=10 has wide CIs. State results as "feasibility / pilot" rather than "validated".
- MR guidance can hallucinate edges in regions where PET truly has no signal but MR has structure. Phase 4 needs MI-weighted prior strength.
- 10 subjects may be enough for a methods paper but small for the tracer paper. Plan ahead for a cohort extension.
