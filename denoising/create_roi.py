import matplotlib
matplotlib.use('Agg')

import argparse
import numpy as np
import nibabel as nib
from scipy import ndimage
from scipy.ndimage import label, center_of_mass
from skimage import measure
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
import os


def get_activity_level(pet_path):
    """Extract activity level from the PET path."""
    if "180kBq" in pet_path:
        return "180kBq"
    elif "2kBq" in pet_path:
        return "2kBq"
    else:
        raise ValueError("Activity level not found in path. Path must contain '180kBq' or '2kBq'")


def make_sphere_mask(volume_shape, center, diameter_mm, voxel_size_mm):
    """
    Create a boolean 3D mask of shape `volume_shape = (Nz, Ny, Nx)`,
    where all voxels whose centers lie within (diameter_mm/2) of `center`
    are marked True.

    - volume_shape : tuple of ints (Nz, Ny, Nx)
    - center       : tuple of floats (cx, cy, cz) in voxel indices
    - diameter_mm  : float, true sphere diameter in millimeters
    - voxel_size_mm: float or tuple (vz, vy, vx) in millimeters
    """
    Nz, Ny, Nx = volume_shape

    if not hasattr(voxel_size_mm, "__len__"):
        vz = vy = vx = voxel_size_mm
    else:
        vz, vy, vx = voxel_size_mm

    R_mm = diameter_mm / 2.0

    z = np.arange(Nz)
    y = np.arange(Ny)
    x = np.arange(Nx)
    zz, yy, xx = np.meshgrid(z, y, x, indexing="ij")

    cx, cy, cz = center

    dist_mm = np.sqrt(
        ((xx - cx) * vx) ** 2
      + ((yy - cy) * vy) ** 2
      + ((zz - cz) * vz) ** 2
    )

    return (dist_mm <= R_mm)


def main():
    parser = argparse.ArgumentParser(description="Create spherical ROI masks for phantom PET data.")
    parser.add_argument("--input", required=True, help="Path to phantom NIfTI file")
    parser.add_argument("--show-plot", action="store_true", help="Display the 3D visualization (requires display)")
    args = parser.parse_args()

    pet_path = args.input
    activity_level = get_activity_level(pet_path)
    results_dir = os.path.join("results", activity_level)
    os.makedirs(results_dir, exist_ok=True)

    # ---------------------------------------------------------------------------------------------------------------------
    # 1) LOAD THE PET VOLUME
    # ---------------------------------------------------------------------------------------------------------------------
    pet_nii  = nib.load(pet_path)
    pet_vol  = pet_nii.get_fdata().astype(np.float32)
    affine   = pet_nii.affine
    vox_mm_z, vox_mm_y, vox_mm_x = pet_nii.header.get_zooms()

    print("PET volume shape (Nz, Ny, Nx):", pet_vol.shape)
    print("Voxel spacing (mm) (z, y, x):", (vox_mm_z, vox_mm_y, vox_mm_x))

    # ---------------------------------------------------------------------------------------------------------------------
    # 2) OPTIONAL GAUSSIAN SMOOTHING
    # ---------------------------------------------------------------------------------------------------------------------
    pet_smooth = ndimage.gaussian_filter(pet_vol, sigma=1)

    # ---------------------------------------------------------------------------------------------------------------------
    # 3) THRESHOLD TO ISOLATE THE FOUR SPHERES
    # ---------------------------------------------------------------------------------------------------------------------
    # Strategy: for a 4:1 sphere-to-background phantom, the sphere signal is at
    # ~80% of max (after PV smoothing). Setting threshold at 30% of max cleanly
    # separates spheres from background while keeping all four sphere cores.
    flattened = pet_smooth.flatten()
    p20       = np.percentile(flattened, 20)
    vmax      = pet_smooth.max()
    threshold = 0.30 * vmax

    print(f"20th percentile (≈ background) = {p20:.1f}")
    print(f"Maximum voxel value              = {vmax:.1f}")
    print(f"→ Using threshold (0.30 × max)   = {threshold:.1f} to binarize spheres")

    binary_mask = pet_smooth > threshold
    print("Number of voxels above threshold:", np.count_nonzero(binary_mask))

    # ---------------------------------------------------------------------------------------------------------------------
    # 4) LABEL CONNECTED COMPONENTS & FIND THE FOUR LARGEST
    # ---------------------------------------------------------------------------------------------------------------------
    labeled, num_labels = label(binary_mask)
    print("Total connected components found:", num_labels)

    counts = np.bincount(labeled.flatten())
    label_counts = [(lbl, counts[lbl]) for lbl in range(1, num_labels + 1)]
    label_counts.sort(key=lambda x: x[1], reverse=True)

    top4 = label_counts[:4]
    sphere_labels = [lbl for (lbl, ct) in top4]
    print("Four largest connected-component labels & their voxel counts:", top4)

    sphere_centers_vox = []
    for lbl, ct in top4:
        cz, cy, cx = center_of_mass(binary_mask, labeled, lbl)
        sphere_centers_vox.append((cx, cy, cz))

    print("\nDetected sphere centroids (voxels):")
    for i, (cx, cy, cz) in enumerate(sphere_centers_vox, start=1):
        print(f"  Sphere #{i}: (x, y, z) = ({cx:.2f}, {cy:.2f}, {cz:.2f})")

    # ---------------------------------------------------------------------------------------------------------------------
    # 5) MATCH EACH COMPONENT TO ITS TRUE DIAMETER BY RANK ORDER
    # ---------------------------------------------------------------------------------------------------------------------
    # Rank-based matching: the largest connected component corresponds to the
    # largest sphere (7.82mm), second largest → 6.20mm, etc. This is robust to
    # partial-volume effects which would cause D_equiv estimates to be biased low.
    true_diams = np.array([3.90, 4.94, 6.20, 7.82])   # mm, ascending

    vox_vol_mm3 = vox_mm_z * vox_mm_y * vox_mm_x

    matched_spheres = []
    # top4 is already sorted descending by voxel count; true_diams ascending
    for rank, (lbl, ct) in enumerate(top4):
        comp_vol_mm3 = ct * vox_vol_mm3
        D_equiv_mm = ((6.0 * comp_vol_mm3) / np.pi) ** (1/3)
        # Rank 0 (largest) → true_diams[-1] (7.82mm), rank 3 (smallest) → true_diams[0] (3.90mm)
        matched_trueD = true_diams[-(rank + 1)]
        cz, cy, cx = center_of_mass(binary_mask, labeled, lbl)
        matched_spheres.append((lbl, ct, D_equiv_mm, matched_trueD, (cx, cy, cz)))

    print("\nLabel | VoxelCount | D_equiv(mm) | AssignedTrueD(mm) | Centroid (x,y,z)")
    for lbl, ct, Deq, Dtrue, (cx, cy, cz) in matched_spheres:
        print(f" {lbl:3d}   |   {ct:5d}   |   {Deq:5.2f}   |     {Dtrue:5.2f}       |  ({cx:.2f}, {cy:.2f}, {cz:.2f})")

    # Warn if D_equiv order doesn't match expected order (possible merge/split)
    assigned_diams = [Dtrue for (_, _, _, Dtrue, _) in matched_spheres]
    D_equivs = [Deq for (_, _, Deq, _, _) in matched_spheres]
    if D_equivs != sorted(D_equivs, reverse=True):
        print("\nWARNING: D_equiv ordering is not monotonically decreasing — components may be merged or split")

    sphere_centers_and_diams = [
        (cx, cy, cz, matched_trueD)
        for (_, _, _, matched_trueD, (cx, cy, cz)) in matched_spheres
    ]

    sphere_centers_and_diams.sort(key=lambda x: x[3])

    # ---------------------------------------------------------------------------------------------------------------------
    # 6) BUILD ALL FOUR SPHERE MASKS
    # ---------------------------------------------------------------------------------------------------------------------
    vox_size_mm = (vox_mm_z, vox_mm_y, vox_mm_x)
    volume_shape = pet_vol.shape
    sphere_masks = []

    for (cx, cy, cz, trueD) in sphere_centers_and_diams:
        mask_i = make_sphere_mask(volume_shape, (cx, cy, cz), trueD, vox_size_mm)
        sphere_masks.append(mask_i)

    print("\nBuilt four spherical ROI masks for diameters:", [d for (_,_,_,d) in sphere_centers_and_diams])

    # ---------------------------------------------------------------------------------------------------------------------
    # 7) BUILD BACKGROUND ROI
    # ---------------------------------------------------------------------------------------------------------------------
    xB, yB, zB = 55, 120, 120

    side_mm = 25.0
    side_vox = int(round(side_mm / vox_mm_x))
    half    = side_vox // 2

    bg_mask = np.zeros(volume_shape, dtype=bool)
    zb, yb, xb = int(round(zB)), int(round(yB)), int(round(xB))

    z0 = max(0, zb - half);   z1 = min(volume_shape[0], zb + half)
    y0 = max(0, yb - half);   y1 = min(volume_shape[1], yb + half)
    x0 = max(0, xb - half);   x1 = min(volume_shape[2], xb + half)

    bg_mask[z0:z1, y0:y1, x0:x1] = True
    print(f"\nBuilt background cube ROI at center ({xB},{yB},{zB}) with side ≈ {side_vox * vox_mm_x:.1f} mm")

    # ---------------------------------------------------------------------------------------------------------------------
    # 8) VISUALIZE THE FOUR SPHERICAL ROIs IN 3D
    # ---------------------------------------------------------------------------------------------------------------------
    colors = ["red", "green", "blue", "orange"]

    fig = plt.figure(figsize=(10, 10))
    ax = fig.add_subplot(111, projection="3d")
    ax.set_box_aspect((1, 1, 1))

    for i, mask_i in enumerate(sphere_masks):
        verts, faces, normals, values = measure.marching_cubes(
            mask_i.astype(np.uint8),
            level=0.5,
            spacing=(vox_mm_x, vox_mm_y, vox_mm_z)
        )
        mesh = Poly3DCollection(verts[faces], alpha=0.4)
        mesh.set_facecolor(colors[i])
        mesh.set_edgecolor("k")
        ax.add_collection3d(mesh)

    Nz, Ny, Nx = volume_shape
    max_dim = max(Nx * vox_mm_x, Ny * vox_mm_y, Nz * vox_mm_z) / 2.0

    x_mid = (Nx * vox_mm_x) / 2.0
    y_mid = (Ny * vox_mm_y) / 2.0
    z_mid = (Nz * vox_mm_z) / 2.0

    ax.set_xlim(x_mid - max_dim, x_mid + max_dim)
    ax.set_ylim(y_mid - max_dim, y_mid + max_dim)
    ax.set_zlim(z_mid - max_dim, z_mid + max_dim)

    ax.set_xlabel("X (mm)")
    ax.set_ylabel("Y (mm)")
    ax.set_zlabel("Z (mm)")
    ax.set_title("3D Visualization of the Four Spherical ROI Masks")
    plt.tight_layout()

    vis_path = os.path.join(results_dir, "sphere_visualization.png")
    plt.savefig(vis_path)
    print(f"Saved 3D visualization as \"{vis_path}\"")

    if args.show_plot:
        plt.show()

    plt.close()

    # ---------------------------------------------------------------------------------------------------------------------
    # 9) SAVE THE SPHERE MASKS AS NIfTI FILES
    # ---------------------------------------------------------------------------------------------------------------------
    for idx, mask_i in enumerate(sphere_masks, start=1):
        nii_mask = nib.Nifti1Image(mask_i.astype(np.uint8), affine)
        outname = os.path.join(results_dir, f"sphere_mask_{idx}_D_{sphere_centers_and_diams[idx-1][3]:.2f}mm.nii")
        nib.save(nii_mask, outname)
        print(f"Saved ROI mask #{idx} as \"{outname}\"")

    bg_nii = nib.Nifti1Image(bg_mask.astype(np.uint8), affine)
    bg_outname = os.path.join(results_dir, "background_cube_mask.nii")
    nib.save(bg_nii, bg_outname)
    print(f"Saved background cube mask as \"{bg_outname}\"")


if __name__ == "__main__":
    main()
