import os
import numpy as np
import torch
import nibabel as nib
import torch.nn.functional as F
from scipy.ndimage import zoom


def inspect_file(file_path): #inspect single mri file

    print("\nInspecting file:", file_path)

    img = nib.load(file_path)
    data = img.get_fdata()
    header = img.header

    print("Shape:", data.shape)
    print("Voxel spacing:", header.get_zooms())
    print("Datatype:", data.dtype)

    print("Min intensity:", np.min(data))
    print("Max intensity:", np.max(data))
    print("Mean intensity:", np.mean(data))


def preprocess_nifti(file_path, target_size=(128,128,128), target_spacing=(1.0, 1.0, 1.0)): #preprocess single file
    print(f"\nProcessing file: {file_path}")

    img = nib.load(file_path)
    data = img.get_fdata()
    original_shape = data.shape
    original_spacing = img.header.get_zooms()
    print(f"Original shape: {original_shape}")
    print(f"Original voxel spacing: {original_spacing}")

    # Remove NaNs
    nan_count = np.isnan(data).sum()
    data = np.nan_to_num(data)
    print(f"Removed {nan_count} NaNs")

    # Normalize intensity
    min_val = np.min(data)
    max_val = np.max(data)
    if max_val > min_val:
        data = (data - min_val) / (max_val - min_val)
        print(f"Normalized intensity: min={min_val}, max={max_val}")
    else:
        print("Warning: max equals min, skipping normalization")

    # Resample to isotropic spacing
    zoom_factors = [original_spacing[i]/target_spacing[i] for i in range(3)]
    data = zoom(data, zoom=zoom_factors, order=1)  # linear interpolation
    print(f"Resampled to isotropic spacing: {target_spacing}, new shape: {data.shape}")

    # Convert to torch tensor
    tensor = torch.tensor(data).float()

    # Add channel dimension
    tensor = tensor.unsqueeze(0)
    print(f"Added channel dimension, shape: {tensor.shape}")

    # Add batch dimension for interpolation
    tensor = tensor.unsqueeze(0)

    # Resize to target size for network
    tensor = F.interpolate(
        tensor,
        size=target_size,
        mode="trilinear",
        align_corners=False
    )
    print(f"Resized to target size: {target_size}")

    # Remove batch dimension
    tensor = tensor.squeeze(0)
    print(f"Final tensor shape: {tensor.shape}")

    return tensor


def preprocess_dataset(input_root, output_root, target_size=(128,128,128)): #process entire dataset
    print(f"Processing dataset: {input_root}")
    print(f"Output folder: {output_root}")

    for root, dirs, files in os.walk(input_root):
        for file in files:
            if not (file.endswith(".nii") or file.endswith(".nii.gz")):
                continue

            input_path = os.path.join(root, file)

            # Preserve folder structure
            relative_path = os.path.relpath(root, input_root)
            output_folder = os.path.join(output_root, relative_path)
            os.makedirs(output_folder, exist_ok=True)

            output_file = file.replace(".nii.gz", ".pt").replace(".nii", ".pt")
            output_path = os.path.join(output_folder, output_file)

            try:
                tensor = preprocess_nifti(input_path, target_size=target_size, target_spacing=(1.0,1.0,1.0))
                torch.save(tensor, output_path)
                print(f"Saved preprocessed tensor to: {output_path}")

            except Exception as e:
                print("Failed:", input_path)
                print(e)


def find_first_nifti(data_root): #find one file to inspect

    for root, dirs, files in os.walk(data_root):

        for file in files:

            if file.endswith(".nii") or file.endswith(".nii.gz"):
                return os.path.join(root, file)

    return None


if __name__ == "__main__":

    DATA_DIR = "data"
    OUTPUT_DIR = "processed"

    os.makedirs(OUTPUT_DIR, exist_ok=True)

    # Inspect one example file
    example_file = find_first_nifti(DATA_DIR)

    if example_file:
        inspect_file(example_file)

    # Preprocess entire dataset
    preprocess_dataset(DATA_DIR, OUTPUT_DIR)

    print("\nFinished preprocessing dataset.")