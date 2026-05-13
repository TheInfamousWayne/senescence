#!/bin/bash
# Paper batch: per-subject v4 score-net training + one-shot DPS.
# Args: $1 = GPU index, $2..$N = subject IDs.
set -e
cd /home/wsic/Projects/senescence/denoising
source /anaconda3/etc/profile.d/conda.sh
conda activate n2v_new

GPU=$1; shift
SUBJECTS="$@"

mkdir -p results/paper_p1a_v4/pet results/paper_oneshot_batch/pet

for S in $SUBJECTS; do
  INPUT="../n2v/data/senescence/pet/test/${S}.nii.gz"
  [ -f "$INPUT" ] || INPUT="../n2v/data/senescence/pet/train/${S}.nii.gz"
  if [ ! -f "$INPUT" ]; then echo "[$S] no PET, skip"; continue; fi

  CKPT="results/paper_p1a_v4/pet/${S}.pt"
  TWEEDIE="results/paper_p1a_v4/pet/${S}.nii.gz"
  MASKS="paper/masks/${S}_kinetic.npz"
  if [ ! -f "$MASKS" ]; then echo "[$S] no masks, skip"; continue; fi
  OUT_DIR="results/paper_oneshot_batch/pet"
  ONESHOT="${OUT_DIR}/${S}_oneshot.nii.gz"

  echo "============================================================"
  echo "[$(date +%H:%M:%S)] subject $S on GPU $GPU"
  echo "============================================================"

  if [ ! -f "$CKPT" ]; then
    echo "[$S] training v4 score-net ..."
    python -u paper/train_score_v4.py \
      --input "$INPUT" --output "$TWEEDIE" \
      --save_checkpoint "$CKPT" --device "cuda:$GPU" \
      --epochs 60 --sigma_min 0.003 --sigma_max 0.02
  else
    echo "[$S] checkpoint exists, skipping training."
  fi

  if [ ! -f "$ONESHOT" ]; then
    echo "[$S] one-shot DPS ..."
    python -u paper/test_oneshot_dps.py \
      --input "$INPUT" --checkpoint "$CKPT" --masks_npz "$MASKS" \
      --out_dir "${OUT_DIR}/${S}" --device "cuda:$GPU" \
      --sigma_init 0.003 --n_inner_steps 30 --step_size 0.005 \
      --lambdas "0.0,1.0"
    cp "${OUT_DIR}/${S}/oneshot_lambdaK_1.0.nii.gz" "$ONESHOT"
  else
    echo "[$S] one-shot output exists, skipping."
  fi
done

echo "[$(date +%H:%M:%S)] GPU $GPU batch done"
