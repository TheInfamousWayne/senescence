#!/bin/bash
# Phase 6: Neighbor2Neighbor MR denoising on all 10 subjects, GPU 1.
set -e
cd /home/wsic/Projects/senescence/denoising
mkdir -p results/phase6_mri_n2n/mri

for SUBJ in 001 002 003 004 005 006 007 008 009 010; do
  INPUT="/mount/ssd/datasets/Francisco/Mouse Experiments/2022-11-16-FrRe-Ise-22-02/nifti/mri/${SUBJ}/${SUBJ}.nii.gz"
  if [ ! -f "$INPUT" ]; then echo "[$SUBJ] no MR"; continue; fi
  OUT="results/phase6_mri_n2n/mri/${SUBJ}.nii.gz"
  if [ -f "$OUT" ]; then echo "[$SUBJ] done"; continue; fi
  echo "============================================================"
  echo "[$(date +%H:%M:%S)] phase 6 [$SUBJ]"
  echo "============================================================"
  python -u n2v_phase6_mri_n2n.py \
    --input "$INPUT" --output "$OUT" \
    --epochs 150 --device cuda:1 \
    --save_checkpoint "results/phase6_mri_n2n/mri/${SUBJ}.pt"
done
echo "[$(date +%H:%M:%S)] PHASE 6 BATCH DONE"
