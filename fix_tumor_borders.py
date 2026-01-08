import h5py
import numpy as np
import cv2
import os
from tqdm import tqdm

def extract_border_from_mask(mask):
    """
    Extract border/contour coordinates from a monkeypox mask
    """
    if mask.max() == 0:
        # Empty mask, return empty border
        return np.array([])

    # Convert to uint8 for cv2
    mask_uint8 = (mask > 0).astype(np.uint8) * 255

    # Find contours
    contours, _ = cv2.findContours(mask_uint8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    if len(contours) == 0:
        return np.array([])

    # Get the largest contour
    largest_contour = max(contours, key=cv2.contourArea)

    # Reshape to (N, 2) format - [x, y] coordinates
    border = largest_contour.reshape(-1, 2)

    return border


def fix_mat_file_borders(input_folder, output_folder=None):
    """
    Read .mat files, extract borders from masks, and save updated files

    Args:
        input_folder: Folder containing original .mat files
        output_folder: Folder to save fixed files (if None, overwrites original)
    """
    if output_folder is None:
        output_folder = input_folder
    else:
        os.makedirs(output_folder, exist_ok=True)

    files = sorted([f for f in os.listdir(input_folder) if f.endswith('.mat')])

    stats = {
        'total': len(files),
        'with_borders': 0,
        'without_borders': 0,
        'errors': 0
    }

    print(f"Processing {len(files)} .mat files...")
    print(f"Input folder: {input_folder}")
    print(f"Output folder: {output_folder}")
    print("=" * 70)

    for file in tqdm(files, desc="Fixing monkeypox borders"):
        input_path = os.path.join(input_folder, file)
        output_path = os.path.join(output_folder, file)

        try:
            # Read original file
            with h5py.File(input_path, 'r') as f_in:
                # Read all data
                label = f_in['cjdata']['label'][:]
                pid = f_in['cjdata']['PID'][:]
                image = f_in['cjdata']['image'][:]
                tumor_mask = f_in['cjdata']['lesion_mask'][:]

                # Extract border from mask
                border = extract_border_from_mask(monkeypox_mask)

                if len(border) > 0:
                    stats['with_borders'] += 1
                else:
                    stats['without_borders'] += 1

            # Write to new file
            with h5py.File(output_path, 'w') as f_out:
                # Create main group
                cjdata = f_out.create_group('cjdata')

                # Save all data
                cjdata.create_dataset('label', data=label)
                cjdata.create_dataset('PID', data=pid)
                cjdata.create_dataset('image', data=image)
                cjdata.create_dataset('lesion_mask', data=monkeypox_mask)

                # Save extracted border
                if len(border) > 0:
                    cjdata.create_dataset('lesion_border', data=border)
                else:
                    # Create empty dataset with proper shape
                    cjdata.create_dataset('lesion_border', data=h5py.Empty("f"))

        except Exception as e:
            stats['errors'] += 1
            print(f"\nError processing {file}: {str(e)}")

    print("\n" + "=" * 70)
    print("Processing Complete!")
    print(f"Total files: {stats['total']}")
    print(f"Files with borders extracted: {stats['with_borders']}")
    print(f"Files without borders (empty masks): {stats['without_borders']}")
    print(f"Errors: {stats['errors']}")
    print("=" * 70)

    return stats


def verify_borders(folder, num_samples=5):
    """
    Verify that borders were correctly added
    """
    files = sorted([f for f in os.listdir(folder) if f.endswith('.mat')])[:num_samples]

    print(f"\nVerifying {len(files)} sample files...")
    print("=" * 70)

    for file in files:
        path = os.path.join(folder, file)
        with h5py.File(path, 'r') as f:
            label = f['cjdata']['label'][0][0]
            border = f['cjdata']['lesion_border'][:]
            mask = f['cjdata']['lesion_mask'][:]

            print(f"\nFile: {file}")
            print(f"  Label: {label}")
            print(f"  Mask shape: {mask.shape}, Non-zero pixels: {np.count_nonzero(mask)}")

            if hasattr(border, 'shape'):
                print(f"  Border shape: {border.shape}, Points: {len(border) if len(border.shape) > 0 else 0}")
            else:
                print(f"  Border: Empty")


if __name__ == "__main__":
    input_folder = "monkeypox_mat_files/"
    output_folder = "monkeypox_mat_files_fixed/"

    # Create backup folder for fixed files
    print("Creating fixed .mat files with extracted monkeypox borders...")
    print("Original files will be preserved.")
    print()

    # Fix the files
    stats = fix_mat_file_borders(input_folder, output_folder)

    # Verify a few samples
    verify_borders(output_folder, num_samples=5)

    print("\n✓ Done! Fixed files are in:", output_folder)
    print("\nTo use fixed files in your notebook, update the folder path to:")
    print(f"  folder = '{output_folder}'")
