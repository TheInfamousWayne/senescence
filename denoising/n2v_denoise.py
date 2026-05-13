#!/usr/bin/env python3
"""
N2V2 self-supervised denoiser for PET/MRI volumes.

Improvements over vanilla N2V:
  - Median-based masking: masked pixel replaced by median of random neighbors
  - No first skip connection in U-Net (prevents trivial identity shortcut)
  - MaxBlurPool2d after each encoder downsampling (reduces checkerboard artifacts)
"""

import argparse
import os
import random

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader

# ---------------------------------------------------------------------------
# I/O helpers
# ---------------------------------------------------------------------------

def load_volume(path):
    """Load NIfTI or DICOM folder → (volume_float32, affine_or_None)."""
    if os.path.isdir(path):
        return _load_dicom_dir(path)
    else:
        return _load_nifti(path)


def _load_nifti(path):
    import nibabel as nib
    img = nib.load(path)
    vol = img.get_fdata().astype(np.float32)
    return vol, img.affine


def _load_nifti_4d_frame(path, frame_idx):
    """Load a single time frame from a 4D NIfTI."""
    import nibabel as nib
    img = nib.load(path)
    vol = img.get_fdata().astype(np.float32)
    return vol[..., frame_idx], img.affine


def _load_dicom_dir(folder):
    import pydicom
    files = sorted(
        [os.path.join(folder, f) for f in os.listdir(folder) if f.endswith(".dcm")],
        key=lambda p: pydicom.dcmread(p, stop_before_pixels=True).InstanceNumber
    )
    slices = [pydicom.dcmread(f).pixel_array.astype(np.float32) for f in files]
    vol = np.stack(slices, axis=0)  # (Nz, H, W)
    return vol, None


def save_volume(vol, affine, path, support_mask=None, clip_min=0.0):
    """
    Save denoised volume as NIfTI.

    support_mask: bool array, same shape as vol — positions that were zero in
        the input are zeroed in the output. This restores the FOV/background
        support of the original (PET background is often ~87% pure zeros) and
        keeps the .nii.gz compressible to roughly the input size.
    clip_min: clamp denoised values to this lower bound (PET activity is
        non-negative).
    """
    import nibabel as nib
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    if affine is None:
        affine = np.eye(4)
    out = vol.astype(np.float32)
    if clip_min is not None:
        np.clip(out, clip_min, None, out=out)
    if support_mask is not None:
        out[support_mask] = 0.0
    nib.save(nib.Nifti1Image(out, affine), path)


# ---------------------------------------------------------------------------
# MaxBlurPool2d (anti-aliased pooling to reduce checkerboard artifacts)
# ---------------------------------------------------------------------------

class MaxBlurPool2d(nn.Module):
    """MaxPool followed by a 3x3 Gaussian blur."""
    def __init__(self, channels):
        super().__init__()
        self.maxpool = nn.MaxPool2d(kernel_size=2, stride=2)
        # Fixed 3x3 Gaussian kernel
        kernel = torch.tensor([[1, 2, 1],
                                [2, 4, 2],
                                [1, 2, 1]], dtype=torch.float32) / 16.0
        kernel = kernel.view(1, 1, 3, 3).repeat(channels, 1, 1, 1)
        self.register_buffer("blur_kernel", kernel)
        self.channels = channels

    def forward(self, x):
        x = self.maxpool(x)                                                         # H/2 exactly
        x = nn.functional.conv2d(x, self.blur_kernel, padding=1, groups=self.channels)  # same size
        return x


# ---------------------------------------------------------------------------
# N2V2 U-Net
# ---------------------------------------------------------------------------

class ConvBlock(nn.Module):
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.block(x)


class N2V2UNet(nn.Module):
    """
    4-level U-Net with:
      - MaxBlurPool2d instead of MaxPool in encoder
      - No first-level skip connection (enc1 is NOT concatenated in decoder)
    """
    def __init__(self, in_ch=1, out_ch=1, base=32):
        super().__init__()
        b = base
        # Encoder
        self.enc1 = ConvBlock(in_ch, b)
        self.down1 = MaxBlurPool2d(b)

        self.enc2 = ConvBlock(b, b*2)
        self.down2 = MaxBlurPool2d(b*2)

        self.enc3 = ConvBlock(b*2, b*4)
        self.down3 = MaxBlurPool2d(b*4)

        self.enc4 = ConvBlock(b*4, b*8)
        self.down4 = MaxBlurPool2d(b*8)

        # Bottleneck
        self.bottleneck = ConvBlock(b*8, b*16)

        # Decoder (no skip from enc1)
        self.up4 = nn.ConvTranspose2d(b*16, b*8, 2, stride=2)
        self.dec4 = ConvBlock(b*8 + b*8, b*8)

        self.up3 = nn.ConvTranspose2d(b*8, b*4, 2, stride=2)
        self.dec3 = ConvBlock(b*4 + b*4, b*4)

        self.up2 = nn.ConvTranspose2d(b*4, b*2, 2, stride=2)
        self.dec2 = ConvBlock(b*2 + b*2, b*2)

        self.up1 = nn.ConvTranspose2d(b*2, b, 2, stride=2)
        self.dec1 = ConvBlock(b, b)  # NO skip from enc1

        self.out_conv = nn.Conv2d(b, out_ch, 1)

    def forward(self, x):
        e1 = self.enc1(x)
        e2 = self.enc2(self.down1(e1))
        e3 = self.enc3(self.down2(e2))
        e4 = self.enc4(self.down3(e3))
        bn = self.bottleneck(self.down4(e4))

        d4 = self.dec4(torch.cat([self.up4(bn), e4], dim=1))
        d3 = self.dec3(torch.cat([self.up3(d4), e3], dim=1))
        d2 = self.dec2(torch.cat([self.up2(d3), e2], dim=1))
        d1 = self.dec1(self.up1(d2))  # no skip

        return self.out_conv(d1)


# ---------------------------------------------------------------------------
# N2V2 Dataset with median-based masking
# ---------------------------------------------------------------------------

class N2V2Dataset(Dataset):
    """
    Extracts random 2D axial patches, applies N2V2 blind-spot masking.

    For each patch:
      1. Randomly select ~mask_fraction pixels as masked positions.
      2. For each masked position, replace with the *median* of a random subset
         of its 9-neighborhood (excluding center).
      3. Training target is the original (unmasked) pixel value.
      4. Loss is computed only at masked positions.
    """
    def __init__(self, volume, patch_size=64, steps_per_epoch=200, batch_size=64,
                 mask_fraction=0.02, neighbor_radius=5):
        """
        volume: 3D numpy array (Nz, H, W), normalized
        """
        self.volume = volume
        self.patch_size = patch_size
        self.n = steps_per_epoch * batch_size
        self.mask_fraction = mask_fraction
        self.neighbor_radius = neighbor_radius
        self.Nz, self.H, self.W = volume.shape

    def __len__(self):
        return self.n

    def __getitem__(self, idx):
        # Random axial slice
        z = random.randint(0, self.Nz - 1)
        sl = self.volume[z]

        # Random crop
        top  = random.randint(0, self.H - self.patch_size)
        left = random.randint(0, self.W - self.patch_size)
        patch = sl[top:top+self.patch_size, left:left+self.patch_size].copy()

        H, W = patch.shape
        n_masked = max(1, int(self.mask_fraction * H * W))

        # Random masked positions
        ys = np.random.randint(0, H, n_masked)
        xs = np.random.randint(0, W, n_masked)

        mask = np.zeros((H, W), dtype=np.float32)
        original_vals = np.zeros((H, W), dtype=np.float32)
        noisy_patch = patch.copy()

        r = self.neighbor_radius
        for y, x in zip(ys, xs):
            original_vals[y, x] = patch[y, x]
            mask[y, x] = 1.0

            # Collect neighbors in a window, excluding center
            y0 = max(0, y - r); y1 = min(H, y + r + 1)
            x0 = max(0, x - r); x1 = min(W, x + r + 1)
            neighbors = patch[y0:y1, x0:x1].flatten().tolist()
            # Remove center value
            center_idx = (y - y0) * (x1 - x0) + (x - x0)
            if 0 <= center_idx < len(neighbors):
                neighbors.pop(center_idx)
            if len(neighbors) == 0:
                neighbors = [patch[y, x]]

            noisy_patch[y, x] = float(np.median(neighbors))

        inp = torch.from_numpy(noisy_patch).unsqueeze(0)   # (1, H, W)
        tgt = torch.from_numpy(original_vals).unsqueeze(0) # (1, H, W)
        msk = torch.from_numpy(mask).unsqueeze(0)          # (1, H, W)

        return inp, tgt, msk


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------

def train(model, volume, args, device):
    dataset = N2V2Dataset(
        volume,
        patch_size=args.patch_size,
        steps_per_epoch=args.steps_per_epoch,
        batch_size=args.batch_size,
        mask_fraction=0.02,
    )
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=True,
                        num_workers=2, pin_memory=(device.type == "cuda"))

    optimizer = optim.Adam(model.parameters(), lr=args.lr)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    mse = nn.MSELoss(reduction="none")

    for epoch in range(args.epochs):
        model.train()
        total_loss = 0.0
        n_batches = 0

        for inp, tgt, msk in loader:
            inp = inp.to(device)
            tgt = tgt.to(device)
            msk = msk.to(device)

            pred = model(inp)
            # Loss only at masked positions
            loss_map = mse(pred, tgt)
            loss = (loss_map * msk).sum() / (msk.sum() + 1e-8)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            total_loss += loss.item()
            n_batches += 1

        scheduler.step()
        avg_loss = total_loss / max(n_batches, 1)
        print(f"Epoch [{epoch+1}/{args.epochs}]  Loss: {avg_loss:.6f}  LR: {scheduler.get_last_lr()[0]:.2e}")

    return model


# ---------------------------------------------------------------------------
# Inference: tiled 2D with 50% overlap and averaging
# ---------------------------------------------------------------------------

def infer_volume(model, volume, device, patch_size=64, overlap=0.5):
    model.eval()
    Nz, H, W = volume.shape
    denoised = np.zeros_like(volume)
    weight = np.zeros_like(volume)

    stride = max(1, int(patch_size * (1 - overlap)))

    with torch.no_grad():
        for z in range(Nz):
            sl = volume[z]
            out_sl = np.zeros((H, W), dtype=np.float32)
            wt_sl  = np.zeros((H, W), dtype=np.float32)

            ys = list(range(0, H - patch_size + 1, stride))
            if not ys or ys[-1] + patch_size < H:
                ys.append(max(0, H - patch_size))

            xs = list(range(0, W - patch_size + 1, stride))
            if not xs or xs[-1] + patch_size < W:
                xs.append(max(0, W - patch_size))

            for top in ys:
                for left in xs:
                    patch = sl[top:top+patch_size, left:left+patch_size]
                    t = torch.from_numpy(patch).unsqueeze(0).unsqueeze(0).to(device)
                    out = model(t).squeeze().cpu().numpy()
                    out_sl[top:top+patch_size, left:left+patch_size] += out
                    wt_sl[top:top+patch_size, left:left+patch_size]  += 1.0

            denoised[z] = out_sl / np.maximum(wt_sl, 1e-8)

    return denoised


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="N2V2 self-supervised denoiser for PET/MRI.")
    parser.add_argument("--input", required=True,
                        help="Path to NIfTI file or DICOM folder")
    parser.add_argument("--output", required=True,
                        help="Output NIfTI path")
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--patch_size", type=int, default=64)
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--steps_per_epoch", type=int, default=200)
    parser.add_argument("--lr", type=float, default=4e-4)
    parser.add_argument("--device", default=None, help="cuda/cpu (default: auto)")
    parser.add_argument("--save_checkpoint", default=None,
                        help="Path to save trained model (.pth)")
    args = parser.parse_args()

    if args.device:
        device = torch.device(args.device)
    else:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    # Load
    print(f"Loading {args.input} ...")
    import nibabel as nib
    img = nib.load(args.input) if not os.path.isdir(args.input) else None
    if img is not None and img.get_fdata().ndim == 4:
        raw4d = img.get_fdata().astype(np.float32)
        affine = img.affine
        n_frames = raw4d.shape[-1]
        print(f"4D volume {raw4d.shape} — denoising {n_frames} frames independently")

        denoised_frames = []
        for frame_idx in range(n_frames):
            print(f"\n--- Frame {frame_idx+1}/{n_frames} ---")
            volume = raw4d[..., frame_idx]
            print(f"  Shape: {volume.shape},  range: [{volume.min():.2f}, {volume.max():.2f}]")

            vmin, vmax = volume.min(), volume.max()
            vol_norm = (volume - vmin) / (vmax - vmin + 1e-8)

            model = N2V2UNet(in_ch=1, out_ch=1, base=32).to(device)
            if frame_idx == 0:
                n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
                print(f"  Model parameters: {n_params:,}")

            model = train(model, vol_norm, args, device)
            den_norm = infer_volume(model, vol_norm, device,
                                    patch_size=args.patch_size, overlap=0.5)
            denoised_frames.append(den_norm * (vmax - vmin) + vmin)

        denoised = np.stack(denoised_frames, axis=-1)
        zero_mask = (raw4d == 0)
        save_volume(denoised, affine, args.output, support_mask=zero_mask)
        print(f"\nDenoised 4D volume saved to {args.output}")
        return

    volume, affine = load_volume(args.input)
    print(f"Volume shape: {volume.shape},  range: [{volume.min():.2f}, {volume.max():.2f}]")

    # Normalize to [0, 1] for training
    vmin, vmax = volume.min(), volume.max()
    vol_norm = (volume - vmin) / (vmax - vmin + 1e-8)

    # Train
    model = N2V2UNet(in_ch=1, out_ch=1, base=32).to(device)
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Model parameters: {n_params:,}")

    print("Training N2V2 ...")
    model = train(model, vol_norm, args, device)

    if args.save_checkpoint:
        os.makedirs(os.path.dirname(os.path.abspath(args.save_checkpoint)), exist_ok=True)
        torch.save(model.state_dict(), args.save_checkpoint)
        print(f"Checkpoint saved to {args.save_checkpoint}")

    # Inference
    print("Running inference ...")
    den_norm = infer_volume(model, vol_norm, device,
                            patch_size=args.patch_size, overlap=0.5)

    # Denormalize
    denoised = den_norm * (vmax - vmin) + vmin

    # Save (restore input zero support to keep file compressible and
    # physically meaningful: nothing should "leak" into pure-zero background)
    zero_mask = (volume == 0)
    save_volume(denoised, affine, args.output, support_mask=zero_mask)
    print(f"Denoised volume saved to {args.output}")


if __name__ == "__main__":
    main()
