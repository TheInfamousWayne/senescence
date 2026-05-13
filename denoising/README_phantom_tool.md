# PET Phantom ROI Creation Tool

This tool automatically creates Region of Interest (ROI) masks for PET phantom data containing spherical inserts of different sizes. The masks are created using the 180 kBq phantom data to ensure high quality and reliable ROI definitions.

## Features

- Automatic detection of spherical inserts in PET phantom data
- Creation of precise spherical ROI masks based on known diameters
- Background ROI creation in a uniform region
- 3D visualization of all ROIs
- Organized output structure

## Prerequisites

- Python 3.x
- Required Python packages:
  - numpy
  - nibabel
  - scipy
  - scikit-image
  - matplotlib

## Directory Structure

```
.
├── data/
│   └── phantoms/
│       └── 180kBq/
│           └── phantom.nii
├── results/
│   └── 180kBq/
│       ├── sphere_mask_1_D_3.90mm.nii
│       ├── sphere_mask_2_D_4.94mm.nii
│       ├── sphere_mask_3_D_6.20mm.nii
│       ├── sphere_mask_4_D_7.82mm.nii
│       ├── background_cube_mask.nii
│       └── sphere_visualization.png
└── create_roi.py
```

## Usage

1. Place your phantom data in the appropriate directory:
   - `data/phantoms/180kBq/phantom.nii`

2. Run the script:
   ```bash
   python create_roi.py
   ```

3. The script will:
   - Load and process the PET volume
   - Detect the four spherical inserts
   - Create precise spherical ROI masks
   - Create a background ROI
   - Generate a 3D visualization
   - Save all outputs in the results directory

## Output Files

The script generates:

- Four spherical ROI masks (NIfTI format):
  - Sphere 1: 3.90 mm diameter
  - Sphere 2: 4.94 mm diameter
  - Sphere 3: 6.20 mm diameter
  - Sphere 4: 7.82 mm diameter
- One background ROI mask (NIfTI format)
- A 3D visualization image showing all ROIs

## Parameters

The script includes several configurable parameters:

- Background ROI location: Currently set to (55, 120, 120) in voxel coordinates
- Background ROI size: 25×25×25 mm³
- Gaussian smoothing sigma: 1.0 (can be adjusted for different noise levels)

## Visualization

The 3D visualization shows:
- Each sphere in a different color (red, green, blue, orange)
- The background ROI (if created)
- Proper scaling and orientation in millimeters
- Clear axis labels and title

## Notes

- The script automatically creates the results directory if it doesn't exist
- The background ROI is placed in a uniform region away from the phantom edges and spheres
- The script includes error handling for missing directories and invalid paths

## Contributing

Feel free to submit issues and enhancement requests! 