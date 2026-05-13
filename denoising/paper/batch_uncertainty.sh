#!/bin/bash
# Direction C — MC-Tweedie uncertainty batch across all 10 subjects.
# Reuses the v4 score-net checkpoints. N=30 MC samples per subject.
# Estimated time: ~12 min/subject × 10 = ~2 hours on one GPU.
set -e
cd /home/wsic/Projects/senescence/denoising
source /anaconda3/etc/profile.d/conda.sh
conda activate n2v_new

GPU=${1:-0}
OUT_DIR="results/paper_uncertainty/pet"
mkdir -p "$OUT_DIR"

for S in 001 002 003 004 005 006 007 008 009 010; do
  INPUT="../n2v/data/senescence/pet/test/${S}.nii.gz"
  [ -f "$INPUT" ] || INPUT="../n2v/data/senescence/pet/train/${S}.nii.gz"
  [ -f "$INPUT" ] || { echo "[$S] no PET, skip"; continue; }
  CKPT="results/paper_p1a_v4/pet/${S}.pt"
  MASKS="paper/masks/${S}_kinetic.npz"
  [ -f "$CKPT" ] && [ -f "$MASKS" ] || { echo "[$S] no ckpt/masks, skip"; continue; }

  OUT_PNG="$OUT_DIR/${S}_tumor_uncertainty.png"
  if [ -f "$OUT_PNG" ]; then echo "[$S] done, skip"; continue; fi

  echo "============================================================"
  echo "[$(date +%H:%M:%S)] subject $S MC uncertainty on GPU $GPU"
  echo "============================================================"

  python -u paper/test_uncertainty.py \
    --input "$INPUT" --checkpoint "$CKPT" --masks_npz "$MASKS" \
    --out_dir "$OUT_DIR" --device "cuda:$GPU" \
    --sigma 0.003 --n_samples 30 --subject "$S"
done

echo "[$(date +%H:%M:%S)] UNCERTAINTY BATCH DONE"
