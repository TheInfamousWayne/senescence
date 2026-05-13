#!/usr/bin/env python3
"""
denoise_pet_with_diffbir.py

This script loads a 3D PET volume (NIfTI), applies DiffBIR denoising
slice-by-slice, and saves the denoised volume as a new NIfTI file.

It assumes the following folder structure in the current working directory:

  submodels/
    DiffBIR/                    <-- cloned GitHub repo (or will be cloned automatically)
    models/
      general_full_v1.ckpt      <-- pretrained DiffBIR checkpoint (must be placed here)
  data/
    phantoms/
      180kBq/
        phantom.nii             <-- your input PET

Usage (with all defaults in place):
    python denoise_pet_with_diffbir.py

Or, to override any path:
    python denoise_pet_with_diffbir.py \
        --input_nii path/to/input.nii \
        --output_nii path/to/output_denoised.nii \
        --diffbir_repo submodels/DiffBIR \
        --ckpt_name general_full_v1.ckpt \
        --device cuda \
        --image_size 512 \
        --steps 50
"""

import os
import argparse
import numpy as np
import nibabel as nib
from PIL import Image
import torch
from torchvision import transforms
import subprocess

# =============================================================================
# 1. Parse command line arguments (with defaults)
# =============================================================================
parser = argparse.ArgumentParser(description="Denoise a PET NIfTI using DiffBIR")

parser.add_argument(
    "--input_nii",
    type=str,
    default="data/phantoms/180kBq/phantom.nii",
    help="Path to the input PET NIfTI (default: data/phantoms/180kBq/phantom.nii)",
)
parser.add_argument(
    "--output_nii",
    type=str,
    default="data/phantoms/DiffBIR/phantom180_denoised.nii",
    help="Path to save the denoised NIfTI (default: data/phantoms/180kBq/phantom_denoised.nii)",
)
parser.add_argument(
    "--diffbir_repo",
    type=str,
    default="submodels/DiffBIR",
    help="Path where the DiffBIR GitHub repo should live (default: submodels/DiffBIR)",
)
parser.add_argument(
    "--ckpt_name",
    type=str,
    default="general_full_v1.ckpt",
    help="Filename of the pretrained checkpoint under submodels/models/ (default: general_full_v1.ckpt)",
)
parser.add_argument(
    "--device",
    type=str,
    default="cuda",
    help="Torch device to use (e.g. 'cuda' or 'cpu'; default: cuda)",
)
parser.add_argument(
    "--temp_image_dir",
    type=str,
    default="tmp_diffbir_slices",
    help="Temporary folder to store 2D slice images (default: tmp_diffbir_slices)",
)
parser.add_argument(
    "--image_size",
    type=int,
    default=512,
    help="Target size for DiffBIR's input (it always does square; default: 512)",
)
parser.add_argument(
    "--steps",
    type=int,
    default=50,
    help="Number of diffusion steps during inference (default: 50)",
)

args = parser.parse_args()

# =============================================================================
# 2. Ensure `submodels/` and its subfolders exist
# =============================================================================
base_submodels_dir = "submodels"
diffbir_dir = args.diffbir_repo
models_dir = os.path.join(base_submodels_dir, "models")
ckpt_path = os.path.join(models_dir, args.ckpt_name)

os.makedirs(base_submodels_dir, exist_ok=True)
os.makedirs(models_dir, exist_ok=True)

# =============================================================================
# 3. Clone DiffBIR (if not already present)
# =============================================================================
if not os.path.isdir(diffbir_dir):
    print(f"Cloning DiffBIR into '{diffbir_dir}' …")
    os.system(f"git clone https://github.com/XPixelGroup/DiffBIR.git {diffbir_dir} --quiet")
    print("Installing DiffBIR Python dependencies …")
    os.system(f"pip install -r {os.path.join(diffbir_dir, 'requirements.txt')} >/dev/null")
else:
    print(f"Found existing DiffBIR repo at '{diffbir_dir}'. Skipping clone.")
    # Still ensure requirements are installed
    os.system(f"pip install -r {os.path.join(diffbir_dir, 'requirements.txt')} >/dev/null")

# =============================================================================
# 4. Check for pretrained checkpoint
# =============================================================================
if not os.path.isfile(ckpt_path):
    print(f"\nERROR: Pretrained checkpoint not found at '{ckpt_path}'.")
    print("Please download 'general_full_v1.ckpt' from:")
    print("  https://github.com/XPixelGroup/DiffBIR/releases/")
    print(f"and place it under: {models_dir}/{args.ckpt_name}")
    exit(1)
else:
    print(f"Using pretrained checkpoint: {ckpt_path}")

# =============================================================================
# 5. Add DiffBIR to PYTHONPATH so we can import its modules
# =============================================================================
if diffbir_dir not in os.environ.get("PYTHONPATH", ""):
    os.environ["PYTHONPATH"] = diffbir_dir + os.pathsep + os.environ.get("PYTHONPATH", "")

# =============================================================================
# 6. Import DiffBIR's inference component dynamically
# =============================================================================
import sys
sys.path.insert(0, diffbir_dir)

from diffbir.inference import (
    BSRInferenceLoop,
    BFRInferenceLoop,
    BIDInferenceLoop,
    UnAlignedBFRInferenceLoop,
    CustomInferenceLoop,
)

# =============================================================================
# 7. Load the 3D PET volume
# =============================================================================
print(f"\nLoading input volume: {args.input_nii}")
nii = nib.load(args.input_nii)
volume = nii.get_fdata(dtype=np.float32)  # shape: (Nz, Ny, Nx)
affine = nii.affine
header = nii.header

Nz, Ny, Nx = volume.shape
print(f"Volume shape: (Nz={Nz}, Ny={Ny}, Nx={Nx})")

# Ensure the temporary image directory exists
os.makedirs(args.temp_image_dir, exist_ok=True)

# =============================================================================
# 8. Convert each axial slice to PNG (normalized 0–255)
# =============================================================================
pil_transform = transforms.Compose([
    transforms.Resize((args.image_size, args.image_size)),
    transforms.ToTensor(),  # yields [0,1]
])

input_slices_dir = os.path.abspath(os.path.join(args.temp_image_dir, "input_slices"))
output_slices_dir = os.path.abspath(os.path.join(args.temp_image_dir, "output_slices"))
os.makedirs(input_slices_dir, exist_ok=True)
os.makedirs(output_slices_dir, exist_ok=True)

print(f"\nConverting {Nz} axial slices to PNG in '{input_slices_dir}' …")
slice_mins = []
slice_maxs = []
for iz in range(Nz):
    slice_data = volume[iz, :, :]  # shape: (Ny, Nx)
    slice_min = float(slice_data.min())
    slice_max = float(slice_data.max())
    slice_mins.append(slice_min)
    slice_maxs.append(slice_max)

    if slice_max > slice_min:
        slice_norm = (slice_data - slice_min) / (slice_max - slice_min)
    else:
        slice_norm = np.zeros_like(slice_data)

    slice_uint8 = (slice_norm * 255.0).astype(np.uint8)
    pil_img = Image.fromarray(slice_uint8)
    png_path = os.path.join(input_slices_dir, f"slice_{iz:03d}.png")
    pil_img.save(png_path)

print("✓ All slices saved as 8-bit PNGs.")

# =============================================================================
# 9. Run DiffBIR inference on the folder of 2D slices
# =============================================================================
print(f"\nRunning DiffBIR inference on '{input_slices_dir}' → '{output_slices_dir}' …")

# Build the command for subprocess
inference_cmd = [
    "python",
    "inference.py",
    "--task", "denoise",
    "--version", "v1",
    "--ckpt", ckpt_path,
    "--steps", str(args.steps),
    "--input", input_slices_dir,
    "--output", output_slices_dir,
    "--device", args.device,
    "--precision", "fp32",
]

subprocess.run(inference_cmd, check=True, cwd=diffbir_dir)
print("✓ DiffBIR inference complete. Denoised PNGs are in:", output_slices_dir)

# =============================================================================
# 10. Read back the denoised slices & reconstruct 3D volume
# =============================================================================
denoised_volume = np.zeros_like(volume, dtype=np.float32)
print("\nReading denoised PNGs and reconstructing 3D volume …")
for iz in range(Nz):
    out_png = os.path.join(output_slices_dir, f"slice_{iz:03d}.png")
    if not os.path.isfile(out_png):
        raise FileNotFoundError(f"Expected denoised slice not found: {out_png}")

    denoised_img = Image.open(out_png).convert("L")
    denoised_img = denoised_img.resize((Nx, Ny), resample=Image.BICUBIC)
    arr = np.asarray(denoised_img, dtype=np.float32) / 255.0

    # Re‐apply original slice's min/max
    smin = slice_mins[iz]
    smax = slice_maxs[iz]
    denoised_volume[iz, :, :] = arr * (smax - smin) + smin

print("✓ 3D reconstruction complete.")

# =============================================================================
# 11. Save the denoised 3D volume as a new NIfTI
# =============================================================================
print(f"\nSaving denoised volume to: {args.output_nii}")
denoised_nii = nib.Nifti1Image(denoised_volume, affine=affine, header=header)
nib.save(denoised_nii, args.output_nii)
print("✓ Done.")
