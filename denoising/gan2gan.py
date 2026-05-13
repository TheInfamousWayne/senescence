# gan2gan.py

import argparse
import os
import random
import numpy as np
import nibabel as nib
from glob import glob

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader

################################################################################
# 1. CONFIGURATION AND HYPERPARAMETERS
################################################################################

# GAN hyperparameters
GAN_LATENT_DIM   = 128
GAN_IMG_SIZE     = 64      # we’ll crop 64×64 patches
GAN_CHANNELS_IMG = 1       # single‐channel PET slices
GAN_FMAP_BASE    = 64      # base feature map size
GAN_BATCH_SIZE   = 32
GAN_BETA1        = 0.5     # for Adam

# Denoiser (U-Net) hyperparameters
DN_BATCH_SIZE    = 32
DN_LR            = 1e-4

# How many synthetic noisy patches to generate for denoiser training
NUM_SYNTHETIC_PATCHES = 10000

# Seed for reproducibility
SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

################################################################################
# 2. UTILITIES: LOADING + PATCH EXTRACTION
################################################################################

def load_nifti_as_array(path):
    """
    Load a NIfTI file as a 3D NumPy array (dtype=np.float32), 
    and return also its affine for saving outputs later.
    """
    nii = nib.load(path)
    data = nii.get_fdata(dtype=np.float32)
    return data, nii.affine

def normalize_volume(vol):
    """
    Simple min-max normalization to [-1, +1] across the entire volume.
    (GANs tend to train better when inputs are in [-1,1].)
    """
    vmin, vmax = vol.min(), vol.max()
    if vmax - vmin < 1e-8:
        return np.zeros_like(vol)
    vol = 2.0 * (vol - vmin) / (vmax - vmin) - 1.0
    return vol

class PatchDataset2D(Dataset):
    """
    A PyTorch Dataset that:
      • takes a list of 2D slices (H×W),
      • randomly crops random 2D patches of size (patch_size × patch_size),
      • returns them as torch.FloatTensor in [-1,1].
    """
    def __init__(self, slices, patch_size, num_patches_per_epoch=50000):
        """
        slices: a list of (H, W) numpy arrays (normalized to [-1,1])
        patch_size: int
        num_patches_per_epoch: how many random patches to extract in one epoch
        """
        self.slices = slices
        self.patch_size = patch_size
        self.n_patches = num_patches_per_epoch

    def __len__(self):
        return self.n_patches

    def __getitem__(self, idx):
        # Randomly pick one slice
        sl = random.choice(self.slices)
        H, W = sl.shape

        # Random top-left corner for the crop
        top = random.randint(0, H - self.patch_size)
        left = random.randint(0, W - self.patch_size)

        patch = sl[top: top + self.patch_size, left: left + self.patch_size]
        # Convert to torch tensor with shape (C, H, W)
        patch = torch.from_numpy(patch).unsqueeze(0).float()  # (1, p, p)

        return patch

################################################################################
# 3. MODEL DEFINITIONS
################################################################################

################################################################################
# 3.1. 2D GAN (Generator + Discriminator)
################################################################################

class Gen2D(nn.Module):
    """
    A simple DCGAN‐like 2D generator for 64×64 → 64×64 output.
    Input: latent vector z ∈ R^{GAN_LATENT_DIM}
    Output: one 64×64 single‐channel image in [-1,1].
    """
    def __init__(self, latent_dim, fmap_base=64, out_channels=1):
        super(Gen2D, self).__init__()
        ngf = fmap_base
        self.net = nn.Sequential(
            # Input: (latent_dim) → project and reshape to (ngf*8)×4×4
            nn.Linear(latent_dim, (ngf*8)*4*4),
            nn.BatchNorm1d((ngf*8)*4*4),
            nn.ReLU(True),
            # reshape
            nn.Unflatten(1, (ngf*8, 4, 4)),
            # Upsample to 8×8
            nn.ConvTranspose2d(ngf*8, ngf*4, kernel_size=4, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(ngf*4),
            nn.ReLU(True),
            # Upsample to 16×16
            nn.ConvTranspose2d(ngf*4, ngf*2, kernel_size=4, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(ngf*2),
            nn.ReLU(True),
            # Upsample to 32×32
            nn.ConvTranspose2d(ngf*2, ngf, kernel_size=4, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(ngf),
            nn.ReLU(True),
            # Upsample to 64×64
            nn.ConvTranspose2d(ngf, out_channels, kernel_size=4, stride=2, padding=1, bias=False),
            nn.Tanh()  # output in [-1,1]
        )

    def forward(self, z):
        return self.net(z)

class Disc2D(nn.Module):
    """
    A simple DCGAN‐style 2D discriminator for 64×64 single‐channel patches.
    Output: probability (0→fake; 1→real).
    """
    def __init__(self, in_channels=1, fmap_base=64):
        super(Disc2D, self).__init__()
        ndf = fmap_base
        self.net = nn.Sequential(
            # Input: (1)×64×64 → 32×32
            nn.Conv2d(in_channels, ndf, kernel_size=4, stride=2, padding=1, bias=False),
            nn.LeakyReLU(0.2, inplace=True),
            # → 16×16
            nn.Conv2d(ndf, ndf*2, kernel_size=4, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(ndf*2),
            nn.LeakyReLU(0.2, inplace=True),
            # → 8×8
            nn.Conv2d(ndf*2, ndf*4, kernel_size=4, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(ndf*4),
            nn.LeakyReLU(0.2, inplace=True),
            # → 4×4
            nn.Conv2d(ndf*4, ndf*8, kernel_size=4, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(ndf*8),
            nn.LeakyReLU(0.2, inplace=True),
            # Final conv to 1×1
            nn.Conv2d(ndf*8, 1, kernel_size=4, stride=1, padding=0, bias=False),
            nn.Sigmoid()  # output probability
        )

    def forward(self, x):
        return self.net(x).view(-1, 1).squeeze(1)

################################################################################
# 3.2. 2D Denoiser (U-Net)
################################################################################

class UNet2D(nn.Module):
    """
    A lightweight 2D U-Net that takes a 1×64×64 “noisy” patch 
    and outputs a 1×64×64 “denoised” patch.
    """
    def __init__(self, in_channels=1, out_channels=1, init_features=32):
        super(UNet2D, self).__init__()
        features = init_features
        # encoder
        self.encoder1 = UNet2D._block(in_channels, features, name="enc1")
        self.pool1    = nn.MaxPool2d(kernel_size=2, stride=2)
        self.encoder2 = UNet2D._block(features, features*2, name="enc2")
        self.pool2    = nn.MaxPool2d(kernel_size=2, stride=2)
        self.encoder3 = UNet2D._block(features*2, features*4, name="enc3")
        self.pool3    = nn.MaxPool2d(kernel_size=2, stride=2)
        self.encoder4 = UNet2D._block(features*4, features*8, name="enc4")
        self.pool4    = nn.MaxPool2d(kernel_size=2, stride=2)

        # bottleneck
        self.bottleneck = UNet2D._block(features*8, features*16, name="bottleneck")

        # decoder
        self.upconv4 = nn.ConvTranspose2d(features*16, features*8, kernel_size=2, stride=2)
        self.decoder4 = UNet2D._block((features*8)*2, features*8, name="dec4")
        self.upconv3 = nn.ConvTranspose2d(features*8, features*4, kernel_size=2, stride=2)
        self.decoder3 = UNet2D._block((features*4)*2, features*4, name="dec3")
        self.upconv2 = nn.ConvTranspose2d(features*4, features*2, kernel_size=2, stride=2)
        self.decoder2 = UNet2D._block((features*2)*2, features*2, name="dec2")
        self.upconv1 = nn.ConvTranspose2d(features*2, features, kernel_size=2, stride=2)
        self.decoder1 = UNet2D._block(features*2, features, name="dec1")

        self.conv_final = nn.Conv2d(features, out_channels, kernel_size=1)

    def forward(self, x):
        # Encoder
        enc1 = self.encoder1(x)
        enc2 = self.encoder2(self.pool1(enc1))
        enc3 = self.encoder3(self.pool2(enc2))
        enc4 = self.encoder4(self.pool3(enc3))

        # Bottleneck
        bottleneck = self.bottleneck(self.pool4(enc4))

        # Decoder
        dec4 = self.upconv4(bottleneck)
        dec4 = torch.cat((dec4, enc4), dim=1)
        dec4 = self.decoder4(dec4)
        dec3 = self.upconv3(dec4)
        dec3 = torch.cat((dec3, enc3), dim=1)
        dec3 = self.decoder3(dec3)
        dec2 = self.upconv2(dec3)
        dec2 = torch.cat((dec2, enc2), dim=1)
        dec2 = self.decoder2(dec2)
        dec1 = self.upconv1(dec2)
        dec1 = torch.cat((dec1, enc1), dim=1)
        dec1 = self.decoder1(dec1)
        return self.conv_final(dec1)

    @staticmethod
    def _block(in_channels, features, name):
        return nn.Sequential(
            nn.Conv2d(in_channels, features, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(features),
            nn.ReLU(inplace=True),
            nn.Conv2d(features, features, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(features),
            nn.ReLU(inplace=True)
        )

################################################################################
# 4. TRAINING ROUTINES
################################################################################

# 4.1. GAN TRAINING FUNCTION
def train_gan(
    generator: Gen2D,
    discriminator: Disc2D,
    dataloader: DataLoader,
    num_epochs: int,
    lr: float,
    latent_dim: int,
    device: torch.device,
    output_dir: str
):
    """
    Standard DCGAN‐style training loop to fit G & D on the distribution of real PET patches.
    """
    # Loss functions
    criterion = nn.BCELoss()

    # Optimizers
    optimizerG = optim.Adam(generator.parameters(), lr=lr, betas=(GAN_BETA1, 0.999))
    optimizerD = optim.Adam(discriminator.parameters(), lr=lr, betas=(GAN_BETA1, 0.999))

    fixed_noise = torch.randn(GAN_BATCH_SIZE, latent_dim, device=device)

    G_losses, D_losses = [], []

    for epoch in range(num_epochs):
        epoch_G_loss = 0.0
        epoch_D_loss = 0.0

        for i, real_patches in enumerate(dataloader):
            real_patches = real_patches.to(device)  # shape (B,1,64,64)
            b_size = real_patches.size(0)

            # Create real/fake labels
            real_labels = torch.full((b_size,), 1.0, device=device)
            fake_labels = torch.full((b_size,), 0.0, device=device)

            ### (1) Update Discriminator: maximize log(D(x)) + log(1 - D(G(z))) ###
            discriminator.zero_grad()
            # Real
            outD_real = discriminator(real_patches)
            lossD_real = criterion(outD_real, real_labels)

            # Fake
            noise = torch.randn(b_size, latent_dim, device=device)
            fake_patches = generator(noise).detach()  # detach() to avoid G grad
            outD_fake = discriminator(fake_patches)
            lossD_fake = criterion(outD_fake, fake_labels)

            lossD = lossD_real + lossD_fake
            lossD.backward()
            optimizerD.step()

            ### (2) Update Generator: maximize log(D(G(z))) ###
            generator.zero_grad()
            noise2 = torch.randn(b_size, latent_dim, device=device)
            fake_patches2 = generator(noise2)
            outD_fake2 = discriminator(fake_patches2)
            lossG = criterion(outD_fake2, real_labels)
            lossG.backward()
            optimizerG.step()

            epoch_D_loss += lossD.item()
            epoch_G_loss += lossG.item()

        # Logging
        G_losses.append(epoch_G_loss / len(dataloader))
        D_losses.append(epoch_D_loss / len(dataloader))
        print(
            f"[GAN] Epoch [{epoch+1}/{num_epochs}]  "
            f"Loss_D: {D_losses[-1]:.4f}  Loss_G: {G_losses[-1]:.4f}"
        )

        # Save checkpoints every 50 epochs
        if (epoch + 1) % 50 == 0 or (epoch+1)==num_epochs:
            torch.save(generator.state_dict(), os.path.join(output_dir, f"G_epoch_{epoch+1}.pth"))
            torch.save(discriminator.state_dict(), os.path.join(output_dir, f"D_epoch_{epoch+1}.pth"))

    return generator

# 4.2. SYNTHETIC DATASET CREATION (using trained G)
def generate_synthetic_patches(
    generator: Gen2D,
    num_patches: int,
    latent_dim: int,
    device: torch.device
):
    """
    Use the trained generator to sample `num_patches` synthetic noisy patches.
    Returns a list of torch tensors of shape (1, 64, 64) each in [-1,1].
    """
    generator.eval()
    synthetics = []
    n_batches = (num_patches + GAN_BATCH_SIZE - 1) // GAN_BATCH_SIZE
    with torch.no_grad():
        for _ in range(n_batches):
            current_batch = min(GAN_BATCH_SIZE, num_patches - len(synthetics))
            noise = torch.randn(current_batch, latent_dim, device=device)
            fake_patches = generator(noise)  # (current_batch,1,64,64)
            for i in range(current_batch):
                synthetics.append(fake_patches[i].cpu())
            if len(synthetics) >= num_patches:
                break
    # Truncate exactly num_patches
    return synthetics[:num_patches]

# 4.3. DENOISER TRAINING (U-Net)
class SyntheticPairDataset(Dataset):
    """
    Pairs of (synthetic noisy patch, real noisy patch).
    Both are torch.Tensor of shape (1,64,64).
    """
    def __init__(self, synthetic_patches, real_patches):
        """
        synthetic_patches: list of torch.Tensor (1,64,64)
        real_patches:      list of torch.Tensor (1,64,64), 
                           same length as synthetic_patches
        """
        assert len(synthetic_patches) == len(real_patches)
        self.syn = synthetic_patches
        self.real = real_patches

    def __len__(self):
        return len(self.syn)

    def __getitem__(self, idx):
        return self.syn[idx], self.real[idx]

def train_denoiser(
    denoiser: UNet2D,
    synthetic_dataset: SyntheticPairDataset,
    num_epochs: int,
    lr: float,
    device: torch.device,
    output_dir: str
):
    """
    Train the U-Net denoiser on pairs of (synthetic_noisy → real_noisy).
    Loss: L1 (MAE) between output and real_noisy.
    """
    dataloader = DataLoader(synthetic_dataset, batch_size=DN_BATCH_SIZE, shuffle=True, num_workers=2, pin_memory=True)

    criterion = nn.L1Loss()
    optimizer = optim.Adam(denoiser.parameters(), lr=lr)

    for epoch in range(num_epochs):
        running_loss = 0.0
        denoiser.train()
        for syn_patches, real_patches in dataloader:
            syn_patches  = syn_patches.to(device)  # (B,1,64,64)
            real_patches = real_patches.to(device)

            optimizer.zero_grad()
            out = denoiser(syn_patches)
            loss = criterion(out, real_patches)
            loss.backward()
            optimizer.step()

            running_loss += loss.item()

        avg_loss = running_loss / len(dataloader)
        print(f"[Denoiser] Epoch [{epoch+1}/{num_epochs}]  Loss: {avg_loss:.6f}")

        # Save checkpoint every 25 epochs
        if (epoch + 1) % 25 == 0 or (epoch+1)==num_epochs:
            torch.save(denoiser.state_dict(), os.path.join(output_dir, f"DN_epoch_{epoch+1}.pth"))

    return denoiser

################################################################################
# 5. INFERENCE: APPLY DENOISER TO FULL 2D SLICES + SAVE 3D VOLUME
################################################################################

def denoise_full_volume(
    denoiser: UNet2D,
    original_slices: list,
    device: torch.device,
    patch_size: int = 64
):
    """
    Slide or tile each 2D slice of shape (H, W) through the U-Net to get a denoised slice.
    For simplicity, we do a sliding‐window with stride = patch_size (non‐overlapping). 
    If H or W is not divisible by patch_size, we pad the slice symmetrically.
    """
    denoised_slices = []
    denoiser.eval()
    with torch.no_grad():
        for sl in original_slices:
            H, W = sl.shape
            pad_h = (patch_size - (H % patch_size)) % patch_size
            pad_w = (patch_size - (W % patch_size)) % patch_size

            # Symmetric padding
            sl_padded = np.pad(sl, ((pad_h//2, pad_h - pad_h//2),
                                     (pad_w//2, pad_w - pad_w//2)),
                               mode='reflect')
            Hp, Wp = sl_padded.shape

            # Tile into non-overlapping patches
            denoised_padded = np.zeros_like(sl_padded, dtype=np.float32)
            for i in range(0, Hp, patch_size):
                for j in range(0, Wp, patch_size):
                    patch = sl_padded[i:i+patch_size, j:j+patch_size]
                    tensor_patch = torch.from_numpy(patch).unsqueeze(0).unsqueeze(0).float().to(device)
                    out_patch = denoiser(tensor_patch).cpu().squeeze().numpy()
                    denoised_padded[i:i+patch_size, j:j+patch_size] = out_patch

            # Unpad
            i0, i1 = pad_h//2, pad_h//2 + H
            j0, j1 = pad_w//2, pad_w//2 + W
            denoised_slice = denoised_padded[i0:i1, j0:j1]
            denoised_slices.append(denoised_slice)

    return denoised_slices

################################################################################
# 6. MAIN PIPELINE
################################################################################

def main():
    parser = argparse.ArgumentParser(description="GAN2GAN self-supervised PET denoiser.")
    parser.add_argument("--input", default="data/phantoms/180kBq/phantom.nii",
                        help="Path to input NIfTI file")
    parser.add_argument("--output_dir", default="results/gan2gan",
                        help="Directory to save checkpoints and output")
    parser.add_argument("--gan_epochs", type=int, default=200,
                        help="Number of GAN training epochs")
    parser.add_argument("--dn_epochs", type=int, default=100,
                        help="Number of denoiser training epochs")
    parser.add_argument("--device", default=None,
                        help="Device: cuda/cpu (default: auto-detect)")
    args = parser.parse_args()

    NIFTI_PATH = args.input
    OUTPUT_DIR = args.output_dir
    GAN_NUM_EPOCHS = args.gan_epochs
    DN_NUM_EPOCHS  = args.dn_epochs
    GAN_LR = 2e-4

    os.makedirs(OUTPUT_DIR, exist_ok=True)

    if args.device:
        DEVICE = torch.device(args.device)
    else:
        DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    if DEVICE.type == "cuda":
        torch.cuda.manual_seed(SEED)

    # ------------------------------------------------------------
    # 6.1. Load + Normalize
    # ------------------------------------------------------------
    volume, affine = load_nifti_as_array(NIFTI_PATH)
    # Save original range BEFORE normalization for denormalization later
    vmin, vmax = volume.min(), volume.max()
    volume = normalize_volume(volume)
    Nz, Ny, Nx = volume.shape

    # Extract axial slices (along z): each slice is (Ny, Nx)
    slices = [volume[z, :, :] for z in range(Nz)]

    # ------------------------------------------------------------
    # 6.2. Build Patch Dataset for GAN training
    # ------------------------------------------------------------
    patch_dataset = PatchDataset2D(slices, patch_size=GAN_IMG_SIZE, num_patches_per_epoch=50000)
    patch_loader  = DataLoader(patch_dataset, batch_size=GAN_BATCH_SIZE, shuffle=True, num_workers=4, pin_memory=True)

    # ------------------------------------------------------------
    # 6.3. Initialize GAN models
    # ------------------------------------------------------------
    netG = Gen2D(latent_dim=GAN_LATENT_DIM, fmap_base=GAN_FMAP_BASE, out_channels=1).to(DEVICE)
    netD = Disc2D(in_channels=1, fmap_base=GAN_FMAP_BASE).to(DEVICE)

    # ------------------------------------------------------------
    # 6.4. Train GAN (on real PET patches)
    # ------------------------------------------------------------
    print("=== Training GAN to model noisy‐PET patch distribution ===")
    netG = train_gan(
        generator=netG,
        discriminator=netD,
        dataloader=patch_loader,
        num_epochs=GAN_NUM_EPOCHS,
        lr=GAN_LR,
        latent_dim=GAN_LATENT_DIM,
        device=DEVICE,
        output_dir=OUTPUT_DIR
    )

    # ------------------------------------------------------------
    # 6.5. Generate synthetic noisy patches from trained G
    # ------------------------------------------------------------
    print("\n=== Generating synthetic noisy patches ===")
    synthetic_patches = generate_synthetic_patches(
        generator=netG,
        num_patches=NUM_SYNTHETIC_PATCHES,
        latent_dim=GAN_LATENT_DIM,
        device=DEVICE
    )  # List of torch.Tensor (1,64,64) in [-1,1]

    # ------------------------------------------------------------
    # 6.6. Sample the same number of real patches (randomly) for pairing
    # ------------------------------------------------------------
    print("=== Sampling real patches for pairing ===")
    real_patches_for_denoiser = []
    for _ in range(NUM_SYNTHETIC_PATCHES):
        # Reuse the PatchDataset2D to sample one random real patch
        idx = random.randint(0, len(patch_dataset)-1)
        real_patches_for_denoiser.append(patch_dataset[idx])  # already a torch.Tensor(1,64,64)

    # ------------------------------------------------------------
    # 6.7. Build SyntheticPairDataset and train denoiser
    # ------------------------------------------------------------
    synthetic_pair_ds = SyntheticPairDataset(synthetic_patches, real_patches_for_denoiser)
    netDenoiser = UNet2D(in_channels=1, out_channels=1, init_features=32).to(DEVICE)

    print("\n=== Training Denoiser (U-Net) on (synthetic-noisy → real-noisy) pairs ===")
    netDenoiser = train_denoiser(
        denoiser=netDenoiser,
        synthetic_dataset=synthetic_pair_ds,
        num_epochs=DN_NUM_EPOCHS,
        lr=DN_LR,
        device=DEVICE,
        output_dir=OUTPUT_DIR
    )

    # ------------------------------------------------------------
    # 6.8. Inference: Denoise entire volume, slice by slice
    # ------------------------------------------------------------
    print("\n=== Running inference on full PET volume ===")
    denoised_slices = denoise_full_volume(
        denoiser=netDenoiser,
        original_slices=slices,
        device=DEVICE,
        patch_size=GAN_IMG_SIZE
    )  # List of 225 arrays of shape (225, 235)

    # Stack back into 3D
    denoised_volume = np.stack(denoised_slices, axis=0)  # shape (225,225,235)

    # Denormalize back to original intensity range using pre-normalization min/max
    denoised_volume = (denoised_volume + 1.0) / 2.0  # in [0,1]
    denoised_volume = denoised_volume * (vmax - vmin) + vmin

    # ------------------------------------------------------------
    # 6.9. Save the denoised volume as a new NIfTI
    # ------------------------------------------------------------
    out_nii = nib.Nifti1Image(denoised_volume.astype(np.float32), affine)
    save_path = os.path.join(OUTPUT_DIR, "phantom_denoised_gan2gan.nii.gz")
    nib.save(out_nii, save_path)
    print(f"Denoised volume saved to: {save_path}")

if __name__ == "__main__":
    main()
