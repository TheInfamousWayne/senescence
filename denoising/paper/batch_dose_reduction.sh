#!/bin/bash
# Direction D — Poisson-thinning dose-reduction batch.
#
# Strategy: do NOT retrain a score net per dose. Reuse the original v4
# checkpoints and scale the Tweedie σ proportionally to expected noise
# inflation (σ ∝ 1/sqrt(p), capped at training σ_max=0.02).
#
# For each subject × p ∈ {0.5, 0.25, 0.125, 0.0625, 0.03125}:
#   1. Generate a thinned PET via poisson_thin.py
#   2. Run one-shot DPS (scalar K_obs from the ORIGINAL PET, since the noisy
#      thinned PET's K_obs would be much worse). λ_K=1.0.
#   3. Save denoised + record K_i preservation.
#
# Total time: ~3 min/subject/dose × 10 × 5 = ~2.5 h on a single GPU.
set -e
cd /home/wsic/Projects/senescence/denoising
source /anaconda3/etc/profile.d/conda.sh
conda activate n2v_new

GPU=${1:-0}
OUT_ROOT="results/paper_dose_reduction"
mkdir -p "$OUT_ROOT/thinned" "$OUT_ROOT/oneshot"

# Doses: full, 1/2, 1/4, 1/8, 1/16, 1/32
declare -A SIGMA_AT_P=( [1.0]=0.003 [0.5]=0.0042 [0.25]=0.006 [0.125]=0.0085 [0.0625]=0.012 [0.03125]=0.017 )

for S in 001 002 003 004 005 006 007 008 009 010; do
  INPUT="../n2v/data/senescence/pet/test/${S}.nii.gz"
  [ -f "$INPUT" ] || INPUT="../n2v/data/senescence/pet/train/${S}.nii.gz"
  [ -f "$INPUT" ] || { echo "[$S] no PET, skip"; continue; }
  CKPT="results/paper_p1a_v4/pet/${S}.pt"
  MASKS="paper/masks/${S}_kinetic.npz"
  [ -f "$CKPT" ] && [ -f "$MASKS" ] || { echo "[$S] no ckpt/masks, skip"; continue; }

  for P in 1.0 0.5 0.25 0.125 0.0625 0.03125; do
    THIN="$OUT_ROOT/thinned/${S}_p${P}.nii.gz"
    OUT_DIR="$OUT_ROOT/oneshot/${S}_p${P}"
    DEN="$OUT_DIR/oneshot_scalar_lambdaK_1.0.nii.gz"
    if [ -f "$DEN" ]; then echo "[$S p=$P] done, skip"; continue; fi

    echo "============================================================"
    echo "[$(date +%H:%M:%S)] subject $S dose p=$P on GPU $GPU"
    echo "============================================================"

    if [ ! -f "$THIN" ]; then
      python paper/poisson_thin.py --input "$INPUT" --output "$THIN" \
        --p "$P" --scale 0.001 --seed 0
    fi

    SIG=${SIGMA_AT_P[$P]:-0.003}
    python -u paper/test_oneshot_dps.py \
      --input "$THIN" --checkpoint "$CKPT" --masks_npz "$MASKS" \
      --out_dir "$OUT_DIR" --device "cuda:$GPU" \
      --sigma_init "$SIG" --n_inner_steps 30 --step_size 0.005 \
      --lambdas "0.0,1.0"
  done
done

echo "[$(date +%H:%M:%S)] DOSE REDUCTION BATCH DONE"
