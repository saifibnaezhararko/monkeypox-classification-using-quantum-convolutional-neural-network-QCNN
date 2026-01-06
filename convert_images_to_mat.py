"""
Image to .mat Converter
======================
এই script টা run করলে আপনার সব images MATLAB .mat format এ convert হবে।

📁 Dataset Structure:
--------------------
আপনার dataset folder এর ভেতর class অনুযায়ী subfolder থাকতে হবে:

monkeypox_dataset_original/
    ├── Monkeypox/          ← এই folder এর সব image → Label 1
    │   ├── M01_01.jpg
    │   ├── M01_02.jpg
    │   └── ...
    └── Others/             ← এই folder এর সব image → Label 2
        ├── NM01_01.jpg
        ├── NM02_01.jpg
        └── ...

🏷️ Label Mapping:
-----------------
Script automatically assigns labels based on folder names:
- Monkeypox folder → Label 1.0
- Others folder    → Label 2.0

📤 Output Format (monkeypox dataset compatible):
--------------------------------------------------
Each .mat file contains 'cjdata' group with:
- image: int16 array (grayscale image, 0-255 range)
- label: float64 (1.0 for Monkeypox, 2.0 for Others)
- PID: uint16 (Patient/Image ID)
- lesionBorder: float64 array (empty for now)
- lesionMask: uint8 array (zeros, same size as image)

Usage:
------
    python convert_images_to_mat.py

Author: Auto-generated for Monkeypox Detection
"""

import os
import cv2
import numpy as np
import h5py
from tqdm import tqdm
import argparse

def convert_images_to_mat(
    dataset_folder="monkeypox_augmented_images/",
    output_folder="monkeypox_mat_files_aug/",
    classes=['Monkeypox_augmented', 'Others_augmented'],
    img_size=(256, 256)
):
    """
    Convert all images from dataset to .mat files
    
    Parameters:
    -----------
    dataset_folder : str
        Input folder containing class subfolders with images
    output_folder : str
        Output folder where .mat files will be saved
    classes : list
        List of class names (folder names)
    img_size : tuple
        Target image size (height, width)
    """
    
    # Create output folder if it doesn't exist
    os.makedirs(output_folder, exist_ok=True)
    
    print("="*70)
    print("IMAGE TO .MAT CONVERTER")
    print("="*70)
    print(f"Input folder: {dataset_folder}")
    print(f"Output folder: {output_folder}")
    print(f"Classes: {classes}")
    print(f"Target image size: {img_size}")
    print("\n📋 Label Mapping:")
    for idx, cls in enumerate(classes):
        print(f"   {cls} folder → Label {idx + 1}")
    print("="*70)
    
    total_converted = 0
    total_errors = 0
    label_counts = {}  # Track how many images per class
    
    # Process each class
    for class_idx, class_name in enumerate(classes):
        class_path = os.path.join(dataset_folder, class_name)
        
        if not os.path.exists(class_path):
            print(f"\n⚠️ Warning: Folder '{class_path}' does not exist! Skipping...")
            continue
        
        # Get all image files
        supported_formats = ('.jpg', '.jpeg', '.png', '.bmp', '.tiff', '.tif')
        image_files = [f for f in os.listdir(class_path) 
                      if f.lower().endswith(supported_formats)]
        
        label_counts[class_name] = 0  # Initialize counter for this class
        
        print(f"\n📁 Processing class '{class_name}' → Label {class_idx + 1} ({len(image_files)} images)...")
        
        # Process each image
        for img_file in tqdm(image_files, desc=f"Converting {class_name}"):
            try:
                # Read image
                img_path = os.path.join(class_path, img_file)
                img = cv2.imread(img_path)
                
                if img is None:
                    print(f"  ⚠️ Could not read: {img_file}")
                    total_errors += 1
                    continue
                
                # Convert to grayscale
                img_gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
                
                # Resize
                img_resized = cv2.resize(img_gray, img_size)
                
                # Keep as integer (0-255) for monkeypox dataset
                # Convert to int16 to match the original format
                img_int = img_resized.astype(np.int16)
                
                # Prepare data following monkeypox dataset structure
                # Label: float64, shape (1, 1)
                label = np.array([[float(class_idx + 1)]], dtype=np.float64)
                
                # PID: uint16, can be a column vector
                pid = np.array([[total_converted + 1]], dtype=np.uint16)
                
                # lesionBorder: float64, shape (1, n) - empty for now
                lesion_border = np.array([[]], dtype=np.float64)
                
                # lesionMask: uint8, same shape as image - zeros for now
                lesion_mask = np.zeros(img_size, dtype=np.uint8)
                
                # Create output filename - sequential numbering for monkeypox dataset
                output_filename = f"{total_converted + 1}.mat"
                output_path = os.path.join(output_folder, output_filename)
                
                # Save as .mat file using h5py (v7.3 format)
                with h5py.File(output_path, 'w') as hf:
                    # Create cjdata group
                    cjdata = hf.create_group('cjdata')
                    
                    # Add datasets for monkeypox dataset
                    cjdata.create_dataset('image', data=img_int, dtype=np.int16)
                    cjdata.create_dataset('label', data=label, dtype=np.float64)
                    cjdata.create_dataset('PID', data=pid, dtype=np.uint16)
                    cjdata.create_dataset('lesionBorder', data=lesion_border, dtype=np.float64)
                    cjdata.create_dataset('lesionMask', data=lesion_mask, dtype=np.uint8)
                
                total_converted += 1
                label_counts[class_name] += 1  # Increment class counter
                
            except Exception as e:
                print(f"  ❌ Error processing {img_file}: {e}")
                total_errors += 1
    
    # Summary
    print("\n" + "="*70)
    print("CONVERSION COMPLETE!")
    print("="*70)
    print(f"✅ Successfully converted: {total_converted} images")
    print(f"❌ Errors: {total_errors}")
    print(f"\n📊 Label Distribution:")
    for idx, (class_name, count) in enumerate(label_counts.items()):
        print(f"   Label {idx + 1} ({class_name}): {count} images")
    print(f"\n📂 Output folder: {output_folder}")
    print("="*70)
    
    return total_converted, total_errors


def load_mat_file_example(mat_file_path):
    """
    Example function to load and display a .mat file
    
    Parameters:
    -----------
    mat_file_path : str
        Path to the .mat file
    """
    try:
        # Load .mat file using h5py
        with h5py.File(mat_file_path, 'r') as f:
            # Extract data
            image = f['cjdata']['image'][:]
            label = f['cjdata']['label'][0, 0]
            pid = f['cjdata']['PID'][:]
            lesion_border = f['cjdata']['lesionBorder'][:]
            lesion_mask = f['cjdata']['lesionMask'][:]
            
            print(f"\n.mat File Info:")
            print(f"  File: {mat_file_path}")
            print(f"  Image shape: {image.shape}, dtype: {image.dtype}")
            print(f"  Label: {label} (dtype: {f['cjdata']['label'].dtype})")
            print(f"  PID: {pid.flatten()}")
            print(f"  Lesion Border shape: {lesion_border.shape}")
            print(f"  Lesion Mask shape: {lesion_mask.shape}")
            
            return image, label
        
    except Exception as e:
        print(f"Error loading .mat file: {e}")
        return None, None


if __name__ == "__main__":
    # Setup argument parser
    parser = argparse.ArgumentParser(
        description='Convert images to MATLAB .mat format'
    )
    
    parser.add_argument(
        '--input',
        type=str,
        default='monkeypox_augmented_images/',
        help='Input folder containing class subfolders (default: monkeypox_augmented_images/)'
    )
    
    parser.add_argument(
        '--output',
        type=str,
        default='monkeypox_mat_files_aug/',
        help='Output folder for .mat files (default: monkeypox_mat_files_aug/)'
    )
    
    parser.add_argument(
        '--classes',
        type=str,
        nargs='+',
        default=['Monkeypox_augmented', 'Others_augmented'],
        help='List of class names (default: Monkeypox_augmented Others_augmented)'
    )
    
    parser.add_argument(
        '--size',
        type=int,
        nargs=2,
        default=[256, 256],
        help='Target image size as height width (default: 256 256)'
    )
    
    parser.add_argument(
        '--test',
        type=str,
        default=None,
        help='Test loading a .mat file (provide path to .mat file)'
    )
    
    args = parser.parse_args()
    
    # Test mode: load and display a .mat file
    if args.test:
        print("Testing .mat file loading...")
        load_mat_file_example(args.test)
    
    # Convert mode: convert all images
    else:
        img_size = tuple(args.size)
        
        total_converted, total_errors = convert_images_to_mat(
            dataset_folder=args.input,
            output_folder=args.output,
            classes=args.classes,
            img_size=img_size
        )
        
        # If conversion successful, show example of how to load
        if total_converted > 0:
            print("\n" + "="*70)
            print("HOW TO USE THE .MAT FILES:")
            print("="*70)
            print("\nIn Python:")
            print("  import h5py")
            print("  f = h5py.File('your_file.mat', 'r')")
            print("  image = f['cjdata']['image'][:]")
            print("  label = f['cjdata']['label'][0, 0]")
            print("  f.close()")
            print("\nIn MATLAB:")
            print("  load('your_file.mat');")
            print("  image = cjdata.image;")
            print("  label = cjdata.label;")
            print("="*70)
