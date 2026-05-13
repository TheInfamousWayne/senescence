#!/bin/bash
# Phase 2 fw=2 N2N on all 10 PET subjects sequentially on GPU 1.
# Each takes ~20 min. Total ETA ~3.5 hours.
set -e
cd /home/wsic/Projects/senescence/denoising
mkdir -p results/phase2_batch/pet

for SUBJ in 001 002 003 004 005 006 007 008 009 010; do
  # Find input (could be in train/ or test/)
  if [ -f "../n2v/data/senescence/pet/train/${SUBJ}.nii.gz" ]; then
    INPUT="../n2v/data/senescence/pet/train/${SUBJ}.nii.gz"
  elif [ -f "../n2v/data/senescence/pet/test/${SUBJ}.nii.gz" ]; then
    INPUT="../n2v/data/senescence/pet/test/${SUBJ}.nii.gz"
  else
    echo "[$SUBJ] no input found, skipping"; continue
  fi
  OUT="results/phase2_batch/pet/${SUBJ}.nii.gz"
  if [ -f "$OUT" ]; then echo "[$SUBJ] already done, skipping"; continue; fi
  echo "============================================================"
  echo "[$(date +%H:%M:%S)] [$SUBJ] training + inference  ->  $OUT"
  echo "============================================================"
  python -u n2v_phase2_n2n.py \
    --input "$INPUT" \
    --output "$OUT" \
    --frame_window 2 \
    --epochs 50 \
    --device cuda:1 \
    --save_checkpoint "results/phase2_batch/pet/${SUBJ}.pt"
done
echo "[$(date +%H:%M:%S)] BATCH COMPLETE"
