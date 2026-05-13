#!/bin/bash
# fw sweep on subject 007: test frame_window=3 and 4 vs the existing fw=2.
# Sequential on GPU 0. ETA ~20 min each.
set -e
cd /home/wsic/Projects/senescence/denoising

for FW in 3 4; do
  OUT="results/phase2_fw${FW}/pet/007.nii.gz"
  mkdir -p "$(dirname "$OUT")"
  if [ -f "$OUT" ]; then
    echo "[fw=$FW] already done, skipping"; continue
  fi
  echo "============================================================"
  echo "[$(date +%H:%M:%S)] fw=$FW  ->  $OUT"
  echo "============================================================"
  python -u n2v_phase2_n2n.py \
    --input ../n2v/data/senescence/pet/test/007.nii.gz \
    --output "$OUT" \
    --frame_window "$FW" \
    --epochs 50 \
    --device cuda:0 \
    --save_checkpoint "results/phase2_fw${FW}/pet/007.pt"
done
echo "[$(date +%H:%M:%S)] FW SWEEP COMPLETE"
