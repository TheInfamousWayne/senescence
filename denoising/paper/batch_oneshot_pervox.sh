#!/bin/bash
# Direction B batch: per-voxel kinetic prior one-shot DPS on all 10 subjects.
# Requires v4 checkpoints (already trained in results/paper_p1a_v4/pet/) and
# masks with K_obs_map (rebuilt by paper/build_masks_all.py).
set -e
cd /home/wsic/Projects/senescence/denoising
source /anaconda3/etc/profile.d/conda.sh
conda activate n2v_new

GPU=${1:-0}
mkdir -p results/paper_oneshot_pervox/pet

for S in 001 002 003 004 005 006 007 008 009 010; do
  INPUT="../n2v/data/senescence/pet/test/${S}.nii.gz"
  [ -f "$INPUT" ] || INPUT="../n2v/data/senescence/pet/train/${S}.nii.gz"
  [ -f "$INPUT" ] || { echo "[$S] no PET, skip"; continue; }

  CKPT="results/paper_p1a_v4/pet/${S}.pt"
  MASKS="paper/masks/${S}_kinetic.npz"
  [ -f "$CKPT" ]  || { echo "[$S] no checkpoint, skip"; continue; }
  [ -f "$MASKS" ] || { echo "[$S] no masks, skip"; continue; }

  OUT_DIR="results/paper_oneshot_pervox/pet"
  OUT_FILE="${OUT_DIR}/${S}_oneshot_pervox.nii.gz"
  if [ -f "$OUT_FILE" ]; then echo "[$S] pervox output exists, skip"; continue; fi

  echo "============================================================"
  echo "[$(date +%H:%M:%S)] subject $S pervox prior on GPU $GPU"
  echo "============================================================"

  python -u paper/test_oneshot_dps.py \
    --input "$INPUT" --checkpoint "$CKPT" --masks_npz "$MASKS" \
    --out_dir "${OUT_DIR}/${S}" --device "cuda:$GPU" \
    --sigma_init 0.003 --n_inner_steps 30 --step_size 0.005 \
    --lambdas "0.0,1.0" --per_voxel_prior

  cp "${OUT_DIR}/${S}/oneshot_pervox_lambdaK_1.0.nii.gz" "$OUT_FILE"
done

echo "[$(date +%H:%M:%S)] PERVOX BATCH DONE"
