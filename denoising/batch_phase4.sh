#!/bin/bash
# Phase 4: MR-guided N2N PET denoising on all 10 subjects, GPU 0.
set -e
cd /home/wsic/Projects/senescence/denoising
mkdir -p results/phase4_mr_guided/pet

for SUBJ in 001 002 003 004 005 006 007 008 009 010; do
  if [ -f "../n2v/data/senescence/pet/train/${SUBJ}.nii.gz" ]; then
    INPUT="../n2v/data/senescence/pet/train/${SUBJ}.nii.gz"
  elif [ -f "../n2v/data/senescence/pet/test/${SUBJ}.nii.gz" ]; then
    INPUT="../n2v/data/senescence/pet/test/${SUBJ}.nii.gz"
  else
    echo "[$SUBJ] no input"; continue
  fi
  MR_IN_PET="dataset/slicer_ready/${SUBJ}/${SUBJ}_mr_in_pet.nii.gz"
  OUT="results/phase4_mr_guided/pet/${SUBJ}.nii.gz"
  if [ -f "$OUT" ]; then echo "[$SUBJ] done"; continue; fi
  echo "============================================================"
  echo "[$(date +%H:%M:%S)] phase 4 [$SUBJ]"
  echo "============================================================"
  python -u n2v_phase4_mr_guided.py \
    --input "$INPUT" --mr_in_pet "$MR_IN_PET" --output "$OUT" \
    --frame_window 2 --epochs 50 --device cuda:0 \
    --save_checkpoint "results/phase4_mr_guided/pet/${SUBJ}.pt"
done
echo "[$(date +%H:%M:%S)] PHASE 4 BATCH DONE"
