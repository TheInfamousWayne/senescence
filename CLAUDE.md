# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

Biomedical image denoising research platform for PET and MRI medical imaging. Three complementary approaches are implemented: Noise2Void (N2V), DiffBIR (diffusion-based), and GAN2GAN.

## Repository Structure

```
senescence/
├── n2v/                    # TensorFlow N2V implementation (primary)
├── pytorch-noise2void/     # PyTorch N2V implementation
├── denoising/              # DiffBIR and GAN2GAN approaches + evaluation
└── phantom_dataset/        # Phantom data for validation
```

## Commands

### N2V (TensorFlow)

```bash
cd n2v
pip install -e .            # Development install

# Training
python phantom_train.py     # Programmatic training entry point
python scripts/trainN2V.py --baseDir models --name <model_name> \
  --dataPath data/phantom_pet/180kBq \
  --patchSizeXY 64 --patchSizeZ 64 --epochs 100 --stepsPerEpoch 400

# Inference
python phantom_predict.py
python scripts/predictN2V.py --baseDir models --name <model_name> \
  --dataPath data/phantom_pet/180kBq --output results

# Tests
pytest tests/
python tests/functional/test_training3D.py
```

### PyTorch N2V

```bash
cd pytorch-noise2void
python main.py --mode train --scope resnet --name_data bsd500 \
  --dir_data ./datasets --dir_log ./log --dir_checkpoint ./checkpoint --gpu_ids 0
python main.py --mode test --scope resnet --name_data bsd500 \
  --dir_checkpoint ./checkpoint --dir_result ./results
```

### Denoising / Evaluation

```bash
cd denoising
python DiffBIR.py --input_nii data/phantoms/180kBq/phantom.nii \
  --output_nii results/phantom_denoised.nii --device cuda --steps 50
python gan2gan.py
python metrics.py        # CRC and CV metrics on phantom data
python create_roi.py     # Create sphere ROI masks for phantom evaluation
```

## Architecture

### N2V Core (`n2v/n2v/`)

- **`models/n2v_standard.py`**: Main `N2V` class, inherits from CSBDeep's `CARE`. Handles training loop, data splitting, and tile-based 3D prediction.
- **`models/n2v_config.py`**: `N2VConfig` — all hyperparameters (patch size, epochs, learning rate, masking ratio).
- **`internals/N2V_DataGenerator.py`**: Loads NIfTI/TIFF/PNG, extracts patches, applies blind-spot masking.
- **`nets/unet.py`** + **`nets/unet_blocks.py`**: U-Net backbone. N2V2 variant uses `nets/blurpool.py` to reduce checkerboard artifacts.
- **`utils/n2v_utils.py`**: Pixel masking strategies (uniform, normal, median-absolute-deviation).

### Data Flow

```
NIfTI/TIFF → N2V_DataGenerator (patches + masking) → U-Net training
→ Saved model (weights_best.h5 + tf_model/) → Tile-based inference
→ Denoised NIfTI → metrics.py (CRC, CV, SNR on phantom ROIs)
```

### Denoising Module (`denoising/`)

- **`DiffBIR.py`**: Processes 3D volumes slice-by-slice using `submodels/DiffBIR/` (requires PyTorch 2.2.2+cu118, CUDA 11.8).
- **`gan2gan.py`**: Generates synthetic noisy pairs, trains a denoiser GAN.
- **`metrics.py`**: Contrast Recovery Coefficient (CRC) and Coefficient of Variation (CV) for quantitative phantom evaluation.
- **`create_roi.py`**: Creates spherical ROI masks aligned to phantom sphere locations.

## Technology Stack

- **TF N2V**: TensorFlow 2.10 or 2.13 (incompatible with 2.16+), Python 3.9+, CSBDeep ≥0.7.2
- **DiffBIR**: PyTorch 2.2.2+cu118, xformers 0.0.25, CUDA 11.8
- **Medical I/O**: nibabel (NIfTI), medpy, nilearn, scipy.ndimage
- **Training monitoring**: TensorBoard

## Trained Models (`n2v/models/`)

10 pre-trained models covering PET/MRI senescence data and phantom data at various training configurations. Each contains `config.json`, `weights_best.h5`, and `tf_model/` (SavedModel format).

## Data Layout

```
n2v/data/
├── senescence/{pet,mri}/{train,val,test,predictions}/
└── phantom_pet/180kBq/phantom.nii
```
