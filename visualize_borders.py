import h5py
import numpy as np
import cv2
import matplotlib.pyplot as plt
import os

def visualize_borders(folder, num_samples=6, save_name='border_check.png'):
    """
    Visualize original images with detected borders
    """
    files = sorted([f for f in os.listdir(folder) if f.endswith('.mat')])

    # Select random samples
    sample_indices = np.random.choice(len(files), min(num_samples, len(files)), replace=False)
    sample_files = [files[i] for i in sorted(sample_indices)]

    # Create subplots
    cols = 3
    rows = (num_samples + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(15, 5*rows))
    axes = axes.flatten() if num_samples > 1 else [axes]

    detected_count = 0

    for idx, file in enumerate(sample_files):
        path = os.path.join(folder, file)

        with h5py.File(path, 'r') as f:
            image = f['cjdata']['image'][:]
            label = f['cjdata']['label'][0][0]
            mask = f['cjdata']['lesion_mask'][:]

            try:
                border = f['cjdata']['lesion_border'][:]
                has_border = len(border) > 0
            except:
                border = np.array([])
                has_border = False

        # Normalize image for display
        img_display = cv2.normalize(image, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)

        # Display image
        axes[idx].imshow(img_display, cmap='gray')

        # Draw border if exists
        if has_border:
            detected_count += 1
            # Close the contour for visualization
            border_closed = np.vstack([border, border[0]])
            axes[idx].plot(border_closed[:, 0], border_closed[:, 1], 'r-', linewidth=2)
            title_color = 'green'
            border_text = f'{len(border)} points'
        else:
            title_color = 'red'
            border_text = 'No border'

        # Set title
        label_name = 'Monkeypox' if label == 1 else 'Others'
        axes[idx].set_title(f'{file}\nLabel: {label_name}\n{border_text}',
                           fontsize=10, color=title_color, weight='bold')
        axes[idx].axis('off')

    # Hide unused subplots
    for idx in range(num_samples, len(axes)):
        axes[idx].axis('off')

    plt.suptitle(f'Synthetic Border Visualization\n({detected_count}/{num_samples} files with borders detected)',
                 fontsize=14, weight='bold')
    plt.tight_layout()
    plt.savefig(save_name, dpi=150, bbox_inches='tight')
    print(f'✓ Saved visualization: {save_name}')
    plt.show()

    return detected_count, num_samples


def get_statistics(folder):
    """
    Get statistics about border detection
    """
    files = [f for f in os.listdir(folder) if f.endswith('.mat')]

    stats = {
        'total_files': len(files),
        'with_borders': 0,
        'without_borders': 0,
        'total_border_points': 0,
        'total_mask_pixels': 0,
        'by_label': {1: {'total': 0, 'with_borders': 0},
                     2: {'total': 0, 'with_borders': 0}}
    }

    print(f'Analyzing {len(files)} files...')

    for file in files:
        path = os.path.join(folder, file)

        with h5py.File(path, 'r') as f:
            label = int(f['cjdata']['label'][0][0])
            mask = f['cjdata']['lesion_mask'][:]

            try:
                border = f['cjdata']['lesion_border'][:]
                border_len = len(border)
            except:
                border_len = 0

            # Update stats
            stats['by_label'][label]['total'] += 1

            if border_len > 0:
                stats['with_borders'] += 1
                stats['by_label'][label]['with_borders'] += 1
                stats['total_border_points'] += border_len
            else:
                stats['without_borders'] += 1

            stats['total_mask_pixels'] += np.count_nonzero(mask)

    return stats


def print_statistics(stats):
    """
    Print formatted statistics
    """
    print('\n' + '=' * 70)
    print('SYNTHETIC BORDER DETECTION STATISTICS')
    print('=' * 70)
    print(f'Total files: {stats["total_files"]}')
    print(f'Files with borders: {stats["with_borders"]} ({stats["with_borders"]/stats["total_files"]*100:.1f}%)')
    print(f'Files without borders: {stats["without_borders"]} ({stats["without_borders"]/stats["total_files"]*100:.1f}%)')
    print(f'Average border points (when detected): {stats["total_border_points"]/max(stats["with_borders"], 1):.1f}')
    print()
    print('By Label:')
    print(f'  Label 1 (Monkeypox): {stats["by_label"][1]["total"]} files, '
          f'{stats["by_label"][1]["with_borders"]} with borders '
          f'({stats["by_label"][1]["with_borders"]/max(stats["by_label"][1]["total"], 1)*100:.1f}%)')
    print(f'  Label 2 (Others): {stats["by_label"][2]["total"]} files, '
          f'{stats["by_label"][2]["with_borders"]} with borders '
          f'({stats["by_label"][2]["with_borders"]/max(stats["by_label"][2]["total"], 1)*100:.1f}%)')
    print('=' * 70)


if __name__ == "__main__":
    folder = 'monkeypox_mat_files_with_synthetic_borders/'

    print('Checking synthetic borders...\n')

    # Get and print statistics
    stats = get_statistics(folder)
    print_statistics(stats)

    # Visualize samples
    print('\nGenerating visualization...')
    detected, total = visualize_borders(folder, num_samples=6)

    print(f'\n✓ Done! Check "border_check.png" to see results.')
