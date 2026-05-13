#!/usr/bin/env python3
"""Phase 4 — MR-guided Noise2Noise PET denoising.

Same N2N supervision (frame_a → frame_b within ±frame_window) as Phase 2,
but the 2.5D input is now 4 channels:
    [PET_z-1, PET_z, PET_z+1, MR_z]

The MR channel comes from `mr_in_pet.nii.gz` (MR resampled to PET voxel
grid via identity world-coord map; see resample_mr_to_pet.py).

The hypothesis: feeding the MR structural prior alongside PET lets the
U-Net distinguish "true edge" from "noise edge" — Phase 2's residual
edge bleed (especially on small organs like tumor) should shrink.
"""
import argparse
import os
import random

import nibabel as nib
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader

from n2v_phase1 import N2V2UNet25D, ssim_loss, grad_l1, save_volume
from n2v_phase1_5 import compute_body_mask, edge_aware_tv, air_l2, infer_tta


class N2NDatasetMR(Dataset):
    """Identical to Phase 2's N2NDataset, but a 4th input channel = MR."""

    def __init__(self, vol4d, mr3d, body_mask3d, frame_window=2,
                 patch=64, steps=200, batch=64):
        self.frames = [np.ascontiguousarray(vol4d[..., t])
                       for t in range(vol4d.shape[3])]
        self.mr = np.ascontiguousarray(mr3d)
        self.body = np.ascontiguousarray(body_mask3d)
        self.fov = np.ascontiguousarray((vol4d.sum(-1) != 0).astype(np.float32))
        self.shape = vol4d.shape[:3]
        self.T = vol4d.shape[3]
        self.frame_window = frame_window
        self.patch = patch
        self.n = steps * batch

    def __len__(self):
        return self.n

    def _three_slice(self, vol3d, axis, idx):
        s_low = max(0, idx - 1)
        s_high = min(self.shape[axis] - 1, idx + 1)
        return np.stack([np.take(vol3d, s_low, axis=axis),
                         np.take(vol3d, idx, axis=axis),
                         np.take(vol3d, s_high, axis=axis)], axis=0)

    def __getitem__(self, _):
        frame_a = random.randint(0, self.T - 1)
        cands = [f for f in range(max(0, frame_a - self.frame_window),
                                    min(self.T, frame_a + self.frame_window + 1))
                 if f != frame_a]
        frame_b = random.choice(cands) if cands else frame_a

        for _try in range(5):
            axis = random.randint(0, 2)
            if all(self.shape[a] >= self.patch for a in range(3) if a != axis):
                break
        idx = random.randint(0, self.shape[axis] - 1)

        v_a = self.frames[frame_a]
        v_b = self.frames[frame_b]
        pet3 = self._three_slice(v_a, axis, idx)            # (3,H,W)
        mr1 = np.take(self.mr, idx, axis=axis)[None]       # (1,H,W)
        sl4 = np.concatenate([pet3, mr1], axis=0)          # (4,H,W)
        target = np.take(v_b, idx, axis=axis)
        fov = np.take(self.fov, idx, axis=axis)
        body = np.take(self.body, idx, axis=axis)

        H, W = sl4.shape[1], sl4.shape[2]
        ph = max(0, self.patch - H); pw = max(0, self.patch - W)
        if ph or pw:
            sl4 = np.pad(sl4, ((0, 0), (0, ph), (0, pw)))
            target = np.pad(target, ((0, ph), (0, pw)))
            fov = np.pad(fov, ((0, ph), (0, pw)))
            body = np.pad(body, ((0, ph), (0, pw)))
            H, W = sl4.shape[1], sl4.shape[2]

        top = random.randint(0, H - self.patch)
        left = random.randint(0, W - self.patch)
        sl4 = sl4[:, top:top + self.patch, left:left + self.patch].copy()
        target = target[top:top + self.patch, left:left + self.patch].copy()
        fov = fov[top:top + self.patch, left:left + self.patch].copy()
        body = body[top:top + self.patch, left:left + self.patch].copy()

        return (torch.from_numpy(sl4),
                torch.from_numpy(target).unsqueeze(0),
                torch.from_numpy(fov).unsqueeze(0),
                torch.from_numpy(body).unsqueeze(0))


def train(model, vol4d, mr3d, body3d, args, device):
    ds = N2NDatasetMR(vol4d, mr3d, body3d, frame_window=args.frame_window,
                     patch=args.patch_size, steps=args.steps_per_epoch,
                     batch=args.batch_size)
    loader = DataLoader(ds, batch_size=args.batch_size, shuffle=True,
                        num_workers=2, pin_memory=(device.type == "cuda"))
    opt = optim.Adam(model.parameters(), lr=args.lr)
    sched = optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)
    w = dict(l1=1.0, ssim=0.1, grad=0.05, tv=0.05, air=0.1)
    print(f"  Loss weights: {w}")

    for epoch in range(args.epochs):
        model.train()
        running = {k: 0.0 for k in ("loss", "l1", "ssim", "grad", "tv", "air")}
        nb = 0
        for inp, tgt, fov, body in loader:
            inp = inp.to(device); tgt = tgt.to(device)
            fov = fov.to(device); body = body.to(device)
            ref_pet = inp[:, 1:2]  # the centre PET slice (input frame_a's z)

            pred = model(inp)
            l_l1 = ((pred - tgt).abs() * fov).sum() / fov.sum().clamp_min(1e-8)
            l_ss = ssim_loss(pred, tgt, fov)
            l_gr = grad_l1(pred, tgt, fov)
            l_tv = edge_aware_tv(pred, ref_pet, body)
            l_air = air_l2(pred, body)
            loss = (w["l1"]*l_l1 + w["ssim"]*l_ss + w["grad"]*l_gr
                    + w["tv"]*l_tv + w["air"]*l_air)
            opt.zero_grad(); loss.backward(); opt.step()
            running["loss"] += loss.item(); running["l1"] += l_l1.item()
            running["ssim"] += l_ss.item(); running["grad"] += l_gr.item()
            running["tv"] += l_tv.item(); running["air"] += l_air.item()
            nb += 1
        sched.step()
        avg = {k: v / max(nb, 1) for k, v in running.items()}
        print(f"Epoch [{epoch+1}/{args.epochs}]  loss={avg['loss']:.5f}  "
              f"l1={avg['l1']:.5f}  ssim={avg['ssim']:.5f}  grad={avg['grad']:.5f}  "
              f"tv={avg['tv']:.5f}  air={avg['air']:.5f}  lr={sched.get_last_lr()[0]:.2e}")
    return model


def infer_tta_4ch(model, vol3d, mr3d, device, patch=64, overlap=0.5,
                   axes=(0, 1, 2), aggregation="median"):
    """Like infer_tta from Phase 1.5 but input has MR as 4th channel."""
    from n2v_phase1_5 import _infer_along_axis_zero
    # We need a custom inference that injects MR at the centre.
    # Hack: monkey-patch _infer_along_axis_zero by giving it a wrapper.
    # Simpler: replicate that function here with 4-channel input.
    per_axis = []
    for axis in axes:
        # permute
        permuted = np.moveaxis(vol3d, axis, 0).copy()
        mr_perm = np.moveaxis(mr3d, axis, 0).copy()
        Nz, H, W = permuted.shape
        out = np.zeros_like(permuted)
        weight = np.zeros_like(permuted)
        # 2D Hann window
        hy = np.hanning(patch); hx = np.hanning(patch)
        hann = np.outer(hy, hx).astype(np.float32)
        stride = max(1, int(patch * (1 - overlap)))
        ys = list(range(0, max(1, H - patch + 1), stride))
        if ys[-1] != max(0, H - patch): ys.append(max(0, H - patch))
        xs = list(range(0, max(1, W - patch + 1), stride))
        if xs[-1] != max(0, W - patch): xs.append(max(0, W - patch))
        model.eval()
        with torch.no_grad():
            for z in range(Nz):
                z_lo = max(0, z - 1); z_hi = min(Nz - 1, z + 1)
                # 3-PET-slice + 1-MR-slice
                trip = np.stack([permuted[z_lo], permuted[z], permuted[z_hi],
                                  mr_perm[z]], axis=0)  # (4,H,W)
                for y in ys:
                    for x in xs:
                        patch4 = trip[:, y:y+patch, x:x+patch]
                        if patch4.shape[1] != patch or patch4.shape[2] != patch:
                            continue
                        ten = torch.from_numpy(patch4).unsqueeze(0).to(device)
                        pred = model(ten).cpu().numpy()[0, 0]
                        out[z, y:y+patch, x:x+patch] += pred * hann
                        weight[z, y:y+patch, x:x+patch] += hann
        out = out / np.maximum(weight, 1e-8)
        back = np.moveaxis(out, 0, axis)
        per_axis.append(back.astype(np.float32))
        print(f"  TTA axis={axis} done")
    stack = np.stack(per_axis, axis=0)
    return np.median(stack, axis=0) if aggregation == "median" else stack.mean(axis=0)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--input", required=True, help="4D PET nifti")
    p.add_argument("--mr_in_pet", required=True, help="3D MR-in-PET nifti")
    p.add_argument("--output", required=True)
    p.add_argument("--epochs", type=int, default=50)
    p.add_argument("--patch_size", type=int, default=64)
    p.add_argument("--batch_size", type=int, default=64)
    p.add_argument("--steps_per_epoch", type=int, default=200)
    p.add_argument("--lr", type=float, default=4e-4)
    p.add_argument("--frame_window", type=int, default=2)
    p.add_argument("--body_pct", type=float, default=10.0)
    p.add_argument("--device", default=None)
    p.add_argument("--save_checkpoint", default=None)
    args = p.parse_args()

    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    print(f"Device: {device}")

    img = nib.load(args.input)
    raw = np.asarray(img.dataobj, dtype=np.float32)
    affine = img.affine
    assert raw.ndim == 4
    print(f"4D PET {raw.shape}  range=[{raw.min():.2f},{raw.max():.2f}]")

    mr = np.asarray(nib.load(args.mr_in_pet).dataobj, dtype=np.float32)
    assert mr.shape == raw.shape[:3], f"MR shape {mr.shape} != PET 3D {raw.shape[:3]}"

    raw = np.ascontiguousarray(raw)
    zero_mask = (raw == 0)
    vmin, vmax = float(raw.min()), float(raw.max())
    norm4d = np.ascontiguousarray((raw - vmin) / (vmax - vmin + 1e-8))

    # Normalise MR to [0,1] using its own range
    mr_vmin, mr_vmax = float(mr.min()), float(mr.max())
    mr_norm = np.ascontiguousarray((mr - mr_vmin) / (mr_vmax - mr_vmin + 1e-8))
    print(f"MR-in-PET: range [{mr_vmin:.3f}, {mr_vmax:.3f}]  → normalised to [0,1]")

    body3d = compute_body_mask(norm4d.mean(axis=-1), low_pct=args.body_pct).astype(np.float32)
    body3d = np.ascontiguousarray(body3d)
    print(f"  body voxels: {body3d.mean()*100:.1f}%")

    model = N2V2UNet25D(in_ch=4, out_ch=1, base=32).to(device)
    print(f"  Model params: {sum(p.numel() for p in model.parameters()):,}  (in_ch=4)")

    print("Training MR-guided N2N on PET frames...")
    model = train(model, norm4d, mr_norm, body3d, args, device)

    if args.save_checkpoint:
        os.makedirs(os.path.dirname(os.path.abspath(args.save_checkpoint)), exist_ok=True)
        torch.save(model.state_dict(), args.save_checkpoint)
        print(f"Saved checkpoint → {args.save_checkpoint}")

    print("Inference per frame (median TTA)...")
    T = raw.shape[3]
    frames_out = []
    for i in range(T):
        print(f"\n--- Denoising frame {i+1}/{T} ---")
        den_norm = infer_tta_4ch(model, norm4d[..., i], mr_norm, device,
                                  patch=args.patch_size, overlap=0.5,
                                  aggregation="median")
        frames_out.append(den_norm)
    denoised_norm4d = np.stack(frames_out, axis=-1)

    denoised = denoised_norm4d * (vmax - vmin) + vmin
    save_volume(denoised, affine, args.output, support_mask=zero_mask)
    print(f"\nSaved → {args.output}")


if __name__ == "__main__":
    main()
