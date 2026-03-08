import os
import nibabel as nib
import numpy as np
from multiprocessing import Pool, cpu_count
from collections import defaultdict
from tqdm import tqdm


DATASET_PATH = "/Volumes/SSD 2/Yale-Brain-Mets-Longitudinal"


def get_modality(filename):

    name = filename.upper()

    if "POST" in name:
        return "T1c (POST)"

    if "PRE" in name:
        return "T1 (PRE)"

    if "FLAIR" in name:
        return "FLAIR"

    if "T2" in name:
        return "T2"

    return "UNKNOWN"


def collect_files(dataset_path):

    file_list = []

    for patient in os.listdir(dataset_path):

        patient_path = os.path.join(dataset_path, patient)

        if not os.path.isdir(patient_path):
            continue

        for timepoint in os.listdir(patient_path):

            tp_path = os.path.join(patient_path, timepoint)

            if not os.path.isdir(tp_path):
                continue

            for file in os.listdir(tp_path):

                if file.endswith(".nii.gz"):

                    file_list.append(os.path.join(tp_path, file))

    return file_list


def process_file(file_path):

    try:

        img = nib.load(file_path)

        shape = img.shape
        spacing = img.header.get_zooms()

        modality = get_modality(os.path.basename(file_path))

        return (shape, spacing, modality)

    except:

        return None



def audit_dataset(dataset_path):

    print("\nCollecting MRI files...")

    files = collect_files(dataset_path)

    print("Total MRI files found:", len(files))

    print("\nRunning parallel audit using", cpu_count(), "CPU cores...\n")

    with Pool(cpu_count()) as pool:

        results = list(tqdm(pool.map(process_file, files), total=len(files)))

    shapes = []
    spacings = []
    modality_counts = defaultdict(int)

    for r in results:

        if r is None:
            continue

        shape, spacing, modality = r

        shapes.append(shape)
        spacings.append(spacing)
        modality_counts[modality] += 1

    shape_array = np.array(shapes)
    spacing_array = np.array(spacings)

    avg_shape = shape_array.mean(axis=0)
    avg_spacing = spacing_array.mean(axis=0)

    print("----------- DATASET SUMMARY -----------\n")

    print("Dataset path:", dataset_path)

    print("\nTotal MRI volumes:", len(shapes))

    print("\nModalities detected:")

    for m,c in modality_counts.items():
        print(f"  {m}: {c}")

    print("\nAverage volume shape:", avg_shape.astype(int))
    print("Average voxel spacing:", np.round(avg_spacing,2))

    print("\nUnique shapes:", len(set(shapes)))

    print("\nAudit complete.\n")


if __name__ == "__main__":

    audit_dataset(DATASET_PATH)