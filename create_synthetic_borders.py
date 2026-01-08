import h5py
import numpy as np
import cv2
import os
from tqdm import tqdm

def detect_lesion_from_image(image):
    """
    Detect lesion/abnormal regions from image using image processing

    This uses adaptive thresholding and morphological operations
    to find potential lesion regions
    """
    # Normalize image to 0-255
    img_norm = cv2.normalize(image, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)

    # Apply Gaussian blur to reduce noise
    blurred = cv2.GaussianBlur(img_norm, (5, 5), 0)

    # Apply adaptive thresholding to find dark/bright regions
    # For monkeypox lesions (usually darker or brighter than surrounding skin)
    thresh = cv2.adaptiveThreshold(blurred, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                   cv2.THRESH_BINARY_INV, 11, 2)

    # Morphological operations to clean up
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))

    # Remove small noise
    opened = cv2.morphologyEx(thresh, cv2.MORPH_OPEN, kernel, iterations=2)

    # Close gaps
    closed = cv2.morphologyEx(opened, cv2.MORPH_CLOSE, kernel, iterations=2)

    return closed


def extract_border_from_detected_mask(mask):
    """
    Extract largest contour from detected mask
    """
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    if len(contours) == 0:
        return np.array([]), mask

    # Filter contours by area (remove very small detections)
    min_area = 100  # Minimum 100 pixels
    valid_contours = [c for c in contours if cv2.contourArea(c) > min_area]

    if len(valid_contours) == 0:
        return np.array([]), mask

    # Get largest contour (most likely the main lesion)
    largest_contour = max(valid_contours, key=cv2.contourArea)

    # Create mask from contour
    detected_mask = np.zeros_like(mask)
    cv2.drawContours(detected_mask, [largest_contour], -1, 255, -1)

    # Extract border coordinates
    border = largest_contour.reshape(-1, 2)

    return border, detected_mask


def create_synthetic_borders(input_folder, output_folder):
    """
    Create synthetic lesion borders and masks by detecting lesions from images
    """
    os.makedirs(output_folder, exist_ok=True)

    files = sorted([f for f in os.listdir(input_folder) if f.endswith('.mat')])

    stats = {
        'total': len(files),
        'detected': 0,
        'not_detected': 0,
        'errors': 0
    }

    print(f"Creating synthetic borders for {len(files)} files...")
    print(f"Input: {input_folder}")
    print(f"Output: {output_folder}")
    print("=" * 70)

    for file in tqdm(files, desc="Processing"):
        input_path = os.path.join(input_folder, file)
        output_path = os.path.join(output_folder, file)

        try:
            # Read original file
            with h5py.File(input_path, 'r') as f_in:
                label = f_in['cjdata']['label'][:]
                pid = f_in['cjdata']['PID'][:]
                image = f_in['cjdata']['image'][:]

            # Detect lesion from image
            detected_mask = detect_lesion_from_image(image)

            # Extract border
            border, final_mask = extract_border_from_detected_mask(detected_mask)

            if len(border) > 0:
                stats['detected'] += 1
            else:
                stats['not_detected'] += 1

            # Write to new file
            with h5py.File(output_path, 'w') as f_out:
                cjdata = f_out.create_group('cjdata')

                cjdata.create_dataset('label', data=label)
                cjdata.create_dataset('PID', data=pid)
                cjdata.create_dataset('image', data=image)

                # Save detected mask (normalized to 0-1)
                cjdata.create_dataset('lesion_mask', data=(final_mask / 255.0))

                # Save border
                if len(border) > 0:
                    cjdata.create_dataset('lesion_border', data=border)
                else:
                    cjdata.create_dataset('lesion_border', data=h5py.Empty("f"))

        except Exception as e:
            stats['errors'] += 1
            print(f"\nError processing {file}: {str(e)}")

    print("\n" + "=" * 70)
    print("Processing Complete!")
    print(f"Total files: {stats['total']}")
    print(f"Lesions detected: {stats['detected']}")
    print(f"No lesions detected: {stats['not_detected']}")
    print(f"Errors: {stats['errors']}")
    print("=" * 70)

    return stats


def visualize_detection(folder, num_samples=5):
    """
    Visualize detected borders on original images
    """
    import matplotlib.pyplot as plt

    files = sorted([f for f in os.listdir(folder) if f.endswith('.mat')])

    # Sample random files
    sample_files = np.random.choice(files, min(num_samples, len(files)), replace=False)

    fig, axes = plt.subplots(2, num_samples, figsize=(20, 8))

    for i, file in enumerate(sample_files):
        path = os.path.join(folder, file)

        with h5py.File(path, 'r') as f:
            image = f['cjdata']['image'][:]
            mask = f['cjdata']['lesion_mask'][:]
            label = f['cjdata']['label'][0][0]

            try:
                border = f['cjdata']['lesion_border'][:]
            except:
                border = np.array([])

        # Normalize image
        img_norm = cv2.normalize(image, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)

        # Plot original image
        axes[0, i].imshow(img_norm, cmap='gray')
        axes[0, i].set_title(f'Label: {int(label)}\n{file}', fontsize=10)
        axes[0, i].axis('off')

        # Plot with border overlay
        axes[1, i].imshow(img_norm, cmap='gray')
        if len(border) > 0:
            # Draw border
            border_closed = np.vstack([border, border[0]])
            axes[1, i].plot(border_closed[:, 0], border_closed[:, 1], 'r-', linewidth=2)
        axes[1, i].set_title(f'Border: {len(border)} pts', fontsize=10)
        axes[1, i].axis('off')

    fig.suptitle('Synthetic Border Detection Results', fontsize=16)
    plt.tight_layout()
    plt.savefig('synthetic_border_visualization.png', dpi=150, bbox_inches='tight')
    plt.show()

    print("\n✓ Visualization saved as: synthetic_border_visualization.png")


if __name__ == "__main__":
    input_folder = "monkeypox_mat_files/"
    output_folder = "monkeypox_mat_files_with_synthetic_borders/"

    print("=" * 70)
    print("SYNTHETIC LESION BORDER DETECTION")
    print("=" * 70)
    print("\nThis script will:")
    print("1. Detect lesion regions from images using image processing")
    print("2. Create synthetic lesion masks")
    print("3. Extract borders from detected regions")
    print()
    print("Note: Detection is automatic and may not be perfect!")
    print("=" * 70)
    print()

    # Create synthetic borders
    stats = create_synthetic_borders(input_folder, output_folder)

    # Visualize some results
    print("\nGenerating visualization...")
    visualize_detection(output_folder, num_samples=5)

    print("\n" + "=" * 70)
    print("✓ DONE!")
    print(f"Fixed files with synthetic borders: {output_folder}")
    print("\nTo use in your notebook, update:")
    print(f"  folder = '{output_folder}'")
    print("=" * 70)
