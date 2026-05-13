#!/usr/bin/env python3
"""
Apply a trained denoiser checkpoint to all clinical subjects in a directory.

Usage:
  python apply_to_clinical.py \
    --input_dir ../pytorch-noise2void/data/pet \
    --modality pet \
    --checkpoint results/n2v2/phantom_2kBq_model.pth \
    --method n2v2 \
    --output_dir results/clinical/pet_denoised
"""

import argparse
import os
import numpy as np
import torch


# ---------------------------------------------------------------------------
# I/O helpers
# ---------------------------------------------------------------------------

def load_dicom_subject(folder):
    """Load a DICOM folder sorted by InstanceNumber → (volume float32, affine None)."""
    import pydicom
    dcm_files = [os.path.join(folder, f)
                 for f in os.listdir(folder) if f.lower().endswith(".dcm")]
    if not dcm_files:
        raise ValueError(f"No .dcm files found in {folder}")
    dcm_files.sort(
        key=lambda p: int(pydicom.dcmread(p, stop_before_pixels=True).InstanceNumber)
    )
    slices = [pydicom.dcmread(f).pixel_array.astype(np.float32) for f in dcm_files]
    return np.stack(slices, axis=0), None


def load_nifti(path):
    import nibabel as nib
    img = nib.load(path)
    return img.get_fdata().astype(np.float32), img.affine


def load_subject(path):
    """Load a subject from a DICOM folder or NIfTI file."""
    if os.path.isdir(path):
        return load_dicom_subject(path)
    elif path.endswith(".nii") or path.endswith(".nii.gz"):
        return load_nifti(path)
    else:
        raise ValueError(f"Cannot load subject from: {path}")


def save_nifti(vol, affine, path):
    import nibabel as nib
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    if affine is None:
        affine = np.eye(4)
    nib.save(nib.Nifti1Image(vol.astype(np.float32), affine), path)


# ---------------------------------------------------------------------------
# Model loaders
# ---------------------------------------------------------------------------

def load_n2v2_model(checkpoint_path, device):
    from n2v_denoise import N2V2UNet
    model = N2V2UNet(in_ch=1, out_ch=1, base=32).to(device)
    model.load_state_dict(torch.load(checkpoint_path, map_location=device))
    model.eval()
    return model


def load_diffusion_model(checkpoint_path, device, supervised=False):
    from diffusion_denoise import ConditionalUNet
    in_ch = 2 if supervised else 1
    model = ConditionalUNet(in_ch=in_ch, base=32, time_emb_dim=128).to(device)
    model.load_state_dict(torch.load(checkpoint_path, map_location=device))
    model.eval()
    return model


def load_gan2gan_model(checkpoint_path, device):
    from gan2gan import UNet2D
    model = UNet2D(in_channels=1, out_channels=1, init_features=32).to(device)
    model.load_state_dict(torch.load(checkpoint_path, map_location=device))
    model.eval()
    return model


# ---------------------------------------------------------------------------
# Inference helpers
# ---------------------------------------------------------------------------

def infer_n2v2(model, volume, device, patch_size=64):
    """Tiled 2D inference with 50% overlap."""
    from n2v_denoise import infer_volume
    Nz, H, W = volume.shape
    vmin, vmax = volume.min(), volume.max()
    vol_norm = (volume - vmin) / (vmax - vmin + 1e-8)
    den_norm = infer_volume(model, vol_norm, device, patch_size=patch_size, overlap=0.5)
    return den_norm * (vmax - vmin) + vmin


def infer_diffusion(model, volume, device, betas, diffusion_steps=50, patch_size=64):
    """DDIM inference, self-supervised mode."""
    from diffusion_denoise import infer_volume, cosine_beta_schedule
    if betas is None:
        betas = cosine_beta_schedule(1000)
    Nz, H, W = volume.shape
    vmin, vmax = volume.min(), volume.max()
    vol_norm = (volume - vmin) / (vmax - vmin + 1e-8)
    den_norm = infer_volume(
        model, betas, vol_norm, device,
        n_steps=diffusion_steps,
        supervised_mode=False,
        patch_size=patch_size,
        overlap=0.5,
    )
    return den_norm * (vmax - vmin) + vmin


def infer_gan2gan(model, volume, device, patch_size=64):
    """Non-overlapping tile inference."""
    Nz, H, W = volume.shape
    vmin, vmax = volume.min(), volume.max()
    vol_norm = 2.0 * (volume - vmin) / (vmax - vmin + 1e-8) - 1.0

    denoised_norm = np.zeros_like(vol_norm)
    model.eval()
    with torch.no_grad():
        for z in range(Nz):
            sl = vol_norm[z]
            pad_h = (patch_size - (H % patch_size)) % patch_size
            pad_w = (patch_size - (W % patch_size)) % patch_size
            sl_padded = np.pad(sl,
                               ((pad_h//2, pad_h - pad_h//2),
                                (pad_w//2, pad_w - pad_w//2)),
                               mode="reflect")
            Hp, Wp = sl_padded.shape
            out_padded = np.zeros_like(sl_padded)
            for i in range(0, Hp, patch_size):
                for j in range(0, Wp, patch_size):
                    patch = sl_padded[i:i+patch_size, j:j+patch_size]
                    t = torch.from_numpy(patch).unsqueeze(0).unsqueeze(0).float().to(device)
                    out = model(t).squeeze().cpu().numpy()
                    out_padded[i:i+patch_size, j:j+patch_size] = out
            i0, i1 = pad_h//2, pad_h//2 + H
            j0, j1 = pad_w//2, pad_w//2 + W
            denoised_norm[z] = out_padded[i0:i1, j0:j1]

    # Denormalize from [-1,1] back to original kBq/mL range
    return (denoised_norm + 1.0) / 2.0 * (vmax - vmin) + vmin


# ---------------------------------------------------------------------------
# SNR computation (using a uniform background region)
# ---------------------------------------------------------------------------

def compute_snr(volume):
    """
    Estimate SNR using top quartile (signal) vs. background uniformity.
    Returns SNR in dB.
    """
    flat = volume.flatten()
    p75 = np.percentile(flat, 75)
    p25 = np.percentile(flat, 25)
    signal_mean = flat[flat >= p75].mean()
    bg_std = flat[(flat >= p25) & (flat < p75)].std()
    if bg_std < 1e-8:
        return float("inf")
    return 20.0 * np.log10(signal_mean / bg_std)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="Apply trained denoiser to all clinical subjects."
    )
    parser.add_argument("--input_dir", required=True,
                        help="Directory of subject folders (DICOM) or NIfTI files")
    parser.add_argument("--modality", choices=["pet", "mri"], default="pet")
    parser.add_argument("--checkpoint", required=True,
                        help="Path to trained model checkpoint (.pth)")
    parser.add_argument("--method", choices=["n2v2", "gan2gan", "diffusion"], required=True)
    parser.add_argument("--output_dir", required=True,
                        help="Directory for denoised NIfTI outputs")
    parser.add_argument("--patch_size", type=int, default=64)
    parser.add_argument("--diffusion_steps", type=int, default=50,
                        help="DDIM steps (diffusion method only)")
    parser.add_argument("--device", default=None)
    args = parser.parse_args()

    device = torch.device(args.device if args.device else
                          ("cuda" if torch.cuda.is_available() else "cpu"))
    print(f"Device: {device}")

    # Load model
    print(f"Loading {args.method} checkpoint from {args.checkpoint} ...")
    if args.method == "n2v2":
        model = load_n2v2_model(args.checkpoint, device)
    elif args.method == "diffusion":
        model = load_diffusion_model(args.checkpoint, device, supervised=False)
    elif args.method == "gan2gan":
        model = load_gan2gan_model(args.checkpoint, device)

    os.makedirs(args.output_dir, exist_ok=True)

    # Find subjects
    entries = sorted(os.listdir(args.input_dir))
    subjects = []
    for entry in entries:
        full = os.path.join(args.input_dir, entry)
        if os.path.isdir(full):
            subjects.append(full)
        elif entry.endswith(".nii") or entry.endswith(".nii.gz"):
            subjects.append(full)
    print(f"Found {len(subjects)} subjects in {args.input_dir}")

    results = []
    for subj_path in subjects:
        subj_name = os.path.basename(subj_path.rstrip("/"))
        print(f"\nProcessing: {subj_name}")

        try:
            volume, affine = load_subject(subj_path)
        except Exception as e:
            print(f"  ERROR loading {subj_name}: {e}")
            continue

        print(f"  Shape: {volume.shape},  Range: [{volume.min():.1f}, {volume.max():.1f}]")

        # Denoise
        if args.method == "n2v2":
            denoised = infer_n2v2(model, volume, device, patch_size=args.patch_size)
        elif args.method == "diffusion":
            denoised = infer_diffusion(model, volume, device,
                                       betas=None,
                                       diffusion_steps=args.diffusion_steps,
                                       patch_size=args.patch_size)
        elif args.method == "gan2gan":
            denoised = infer_gan2gan(model, volume, device, patch_size=args.patch_size)

        # Compute SNR
        snr_orig = compute_snr(volume)
        snr_den  = compute_snr(denoised)
        snr_gain = snr_den - snr_orig
        print(f"  SNR: {snr_orig:.1f} dB → {snr_den:.1f} dB  (Δ = {snr_gain:+.1f} dB)")
        results.append((subj_name, snr_orig, snr_den, snr_gain))

        # Save
        out_path = os.path.join(args.output_dir, f"{subj_name}_denoised.nii.gz")
        save_nifti(denoised, affine, out_path)
        print(f"  Saved → {out_path}")

    # Summary
    if results:
        print("\n=== Summary ===")
        print(f"{'Subject':<30}  {'Orig SNR':>10}  {'Den SNR':>10}  {'ΔSNR':>8}")
        print("-" * 62)
        for name, s_orig, s_den, s_gain in results:
            print(f"{name:<30}  {s_orig:>10.1f}  {s_den:>10.1f}  {s_gain:>+8.1f}")
        gains = [g for _, _, _, g in results]
        print(f"\nMean ΔSNR: {np.mean(gains):.1f} dB  (n={len(gains)})")


if __name__ == "__main__":
    main()
