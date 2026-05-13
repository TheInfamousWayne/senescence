#%%
import nibabel as nib
from medpy.io import load
from pathlib import Path
from nilearn import plotting
import ipyvolume as ipv
import numpy as np

nifti_folder = "/home/wsic/Projects/datasets/Francisco/Mouse Experiments/2022-11-16-FrRe-Ise-22-02/nifti/"
modality = "pet"
sample_id = "001"

img_path = Path(f"{nifti_folder}/{modality}/{sample_id}/{sample_id}.nii.gz")

# img = nib.load(img_path)
# data = img.get_fdata()

img, img_header = load(img_path)
img = np.moveaxis(img, -2, -1)

#%%
import napari

viewer = napari.Viewer()
viewer.add_image(img, name='image')

napari.run()
