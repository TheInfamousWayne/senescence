#!/bin/bash
set -e
PYTHON=/home/wsic/.conda/envs/n2v_new/bin/python
PET_DIR=/home/wsic/Projects/senescence/n2v/data/senescence/pet
MRI_DIR=/home/wsic/Projects/senescence/n2v/data/senescence/mri
OUT_BASE=/home/wsic/Projects/senescence/denoising/results/n2v2_clinical
LOG=/tmp/n2v2_clinical.log

mkdir -p "$OUT_BASE/pet" "$OUT_BASE/mri"

echo "=== N2V2 Clinical Denoising ===" | tee "$LOG"
echo "Started: $(date)" | tee -a "$LOG"

for SPLIT in train test; do
    for NII in "$PET_DIR/$SPLIT"/*.nii.gz; do
        SUBJ=$(basename "$NII" .nii.gz)
        OUT="$OUT_BASE/pet/${SUBJ}.nii.gz"
        if [ -f "$OUT" ]; then
            echo "[PET $SUBJ] Already done, skipping." | tee -a "$LOG"
            continue
        fi
        echo "" | tee -a "$LOG"
        echo "=== PET subject $SUBJ ===" | tee -a "$LOG"
        $PYTHON -u /home/wsic/Projects/senescence/denoising/n2v_denoise.py \
            --input "$NII" --output "$OUT" \
            --epochs 50 --device cuda:0 2>&1 | tee -a "$LOG"
    done
done

for SPLIT in train test; do
    for NII in "$MRI_DIR/$SPLIT"/*.nii.gz; do
        SUBJ=$(basename "$NII" .nii.gz)
        OUT="$OUT_BASE/mri/${SUBJ}.nii.gz"
        if [ -f "$OUT" ]; then
            echo "[MRI $SUBJ] Already done, skipping." | tee -a "$LOG"
            continue
        fi
        echo "" | tee -a "$LOG"
        echo "=== MRI subject $SUBJ ===" | tee -a "$LOG"
        $PYTHON -u /home/wsic/Projects/senescence/denoising/n2v_denoise.py \
            --input "$NII" --output "$OUT" \
            --epochs 50 --device cuda:0 2>&1 | tee -a "$LOG"
    done
done

echo "" | tee -a "$LOG"
echo "=== All done: $(date) ===" | tee -a "$LOG"
