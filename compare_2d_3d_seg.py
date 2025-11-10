#!/usr/bin/env python3
"""
Compare 2D slice-by-slice segmentations with 3D aggregated segmentation.

This script:
1. Loads individual slice segmentation .npy files (2D results)
2. Loads the 3D aggregated segmentation result from u-Segment3D
3. Compares them slice-by-slice to find differences
4. Computes the union of all differences across slices
5. Saves comparison results and visualizations
"""

import numpy as np
from pathlib import Path
from datetime import datetime
import tifffile as tiff
import matplotlib.pyplot as plt
from skimage.color import label2rgb
from tqdm import tqdm
import yaml
import json

# Optional: import functions from other files if needed
try:
    from simple_script import load_and_preprocess_image
except ImportError:
    # Fallback if import fails
    def load_and_preprocess_image(input_tiff):
        """Load TIFF stack."""
        import tifffile as tiff
        from skimage.exposure import rescale_intensity
        img = tiff.imread(str(input_tiff)).astype(np.float32)
        img = rescale_intensity(img, in_range="image", out_range=(0, 1))
        return img


def load_slice_segmentations(slices_dir):
    """
    Load all slice segmentation .npy files.
    
    Args:
        slices_dir: Path to directory containing slice_*.npy files
        
    Returns:
        masks_2d: 3D array (Z, Y, X) of 2D slice segmentations
        flows_list: List of flow data for each slice
    """
    slices_dir = Path(slices_dir)
    seg_files = sorted(slices_dir.glob("slice_*.npy"))
    
    if len(seg_files) == 0:
        raise FileNotFoundError(f"No slice_*.npy files found in {slices_dir}")
    
    print(f"  Found {len(seg_files)} slice files")
    
    # Load first file to get dimensions
    test_dat = np.load(seg_files[0], allow_pickle=True).item()
    test_masks = test_dat["masks"]  # 2D: (Y, X)
    Y, X = test_masks.shape
    Z = len(seg_files)
    
    # Allocate 3D array for masks
    masks_2d = np.zeros((Z, Y, X), dtype=np.int32)
    flows_list = []
    
    # Load all slices
    print(f"  Loading {Z} slices...")
    for z, fname in enumerate(tqdm(seg_files, desc="  Loading slices", unit="slice")):
        dat = np.load(fname, allow_pickle=True).item()
        masks_2d[z] = dat["masks"].astype(np.int32)
        if "flows" in dat:
            flows_list.append(dat["flows"])
    
    print(f"  Loaded masks shape: {masks_2d.shape}")
    print(f"  Max label in 2D masks: {masks_2d.max()}")
    
    return masks_2d, flows_list


def load_3d_segmentation(seg3d_path):
    """
    Load 3D aggregated segmentation.
    
    Args:
        seg3d_path: Path to 3D segmentation file (.tif, .npy, or .pkl)
                    If RGB file is provided, will try to load corresponding labels file
        
    Returns:
        masks_3d: 3D array (Z, Y, X) of 3D aggregated segmentation
    """
    seg3d_path = Path(seg3d_path)
    
    if not seg3d_path.exists():
        raise FileNotFoundError(f"3D segmentation file not found: {seg3d_path}")
    
    print(f"  Loading 3D segmentation from: {seg3d_path}")
    
    if seg3d_path.suffix == '.npy':
        masks_3d = np.load(seg3d_path)
    elif seg3d_path.suffix == '.tif':
        masks_3d = tiff.imread(str(seg3d_path))
    elif seg3d_path.suffix == '.pkl':
        import pickle
        with open(seg3d_path, 'rb') as f:
            masks_3d = pickle.load(f)
    else:
        raise ValueError(f"Unsupported file format: {seg3d_path.suffix}")
    
    print(f"  Loaded 3D masks shape: {masks_3d.shape}")
    
    # Check if this is an RGB file (last dimension is 3)
    if masks_3d.ndim == 4 and masks_3d.shape[-1] == 3:
        print(f"  ⚠ Detected RGB file (shape: {masks_3d.shape})")
        print(f"  Attempting to load corresponding labels file...")
        
        # Try to find the labels file (replace "-RGB" with "")
        labels_path = Path(str(seg3d_path).replace("-RGB", ""))
        if labels_path.exists() and labels_path != seg3d_path:
            print(f"  Found labels file: {labels_path}")
            masks_3d = tiff.imread(str(labels_path))
            print(f"  Loaded labels shape: {masks_3d.shape}")
        else:
            print(f"  ⚠ Labels file not found, converting RGB to 8-bit grayscale")
            print(f"  Note: This will not preserve original label values!")
            # Convert RGB to grayscale (weighted average)
            # Using standard RGB to grayscale conversion: 0.299*R + 0.587*G + 0.114*B
            masks_3d = (0.299 * masks_3d[..., 0] + 
                       0.587 * masks_3d[..., 1] + 
                       0.114 * masks_3d[..., 2]).astype(np.uint8)
            print(f"  Converted to grayscale shape: {masks_3d.shape}")
            print(f"  ⚠ Warning: Grayscale values do not correspond to original labels!")
    
    # Ensure it's 3D (Z, Y, X)
    if masks_3d.ndim != 3:
        raise ValueError(f"Expected 3D array (Z, Y, X), got {masks_3d.ndim}D array with shape {masks_3d.shape}")
    
    print(f"  Final masks shape: {masks_3d.shape}")
    print(f"  Max value in 3D masks: {masks_3d.max()}")
    
    return masks_3d.astype(np.int32)


def count_particles(masks):
    """
    Count the number of unique particles in a segmentation mask.
    
    Args:
        masks: 2D or 3D array of labeled masks (0=background, 1,2,3,...=particles)
        
    Returns:
        n_particles: Number of unique particle labels
        unique_labels: Array of unique label values (excluding 0)
    """
    unique_labels = np.unique(masks)
    # Count non-zero labels (exclude background label 0)
    n_particles = len(unique_labels[unique_labels > 0])
    return n_particles, unique_labels[unique_labels > 0]


def compute_differences(masks_2d, masks_3d):
    """
    Compute differences between 2D and 3D segmentations slice-by-slice.
    
    Args:
        masks_2d: 3D array (Z, Y, X) of 2D slice segmentations
        masks_3d: 3D array (Z, Y, X) of 3D aggregated segmentation
        
    Returns:
        differences: Dictionary containing:
            - 'only_2d': pixels labeled in 2D but not in 3D (Z, Y, X)
            - 'only_3d': pixels labeled in 3D but not in 2D (Z, Y, X)
            - 'both': pixels labeled in both (Z, Y, X)
            - 'neither': pixels labeled in neither (Z, Y, X)
            - 'union_diff': union of all differences (Y, X) - flattened across Z
    """
    if masks_2d.shape != masks_3d.shape:
        raise ValueError(f"Shape mismatch: masks_2d {masks_2d.shape} != masks_3d {masks_3d.shape}")
    
    Z, Y, X = masks_2d.shape
    
    # Binary masks: 1 if labeled, 0 if background
    binary_2d = (masks_2d > 0).astype(np.uint8)
    binary_3d = (masks_3d > 0).astype(np.uint8)
    
    # Compute differences slice-by-slice
    only_2d = np.zeros((Z, Y, X), dtype=np.uint8)  # In 2D but not 3D
    only_3d = np.zeros((Z, Y, X), dtype=np.uint8)  # In 3D but not 2D
    both = np.zeros((Z, Y, X), dtype=np.uint8)      # In both
    neither = np.zeros((Z, Y, X), dtype=np.uint8)   # In neither
    
    print(f"  Computing differences for {Z} slices...")
    for z in tqdm(range(Z), desc="  Comparing slices", unit="slice"):
        slice_2d = binary_2d[z]
        slice_3d = binary_3d[z]
        
        only_2d[z] = (slice_2d > slice_3d).astype(np.uint8)
        only_3d[z] = (slice_3d > slice_2d).astype(np.uint8)
        both[z] = (slice_2d & slice_3d).astype(np.uint8)
        neither[z] = (~(slice_2d | slice_3d)).astype(np.uint8)
    
    # Union of differences: any pixel that differs in any slice
    # This is a 2D projection showing all regions where 2D and 3D disagree
    union_diff = (only_2d.sum(axis=0) > 0) | (only_3d.sum(axis=0) > 0)
    union_diff = union_diff.astype(np.uint8)
    
    differences = {
        'only_2d': only_2d,
        'only_3d': only_3d,
        'both': both,
        'neither': neither,
        'union_diff': union_diff
    }
    
    # Count particles in each segmentation
    n_particles_2d, _ = count_particles(masks_2d)
    n_particles_3d, _ = count_particles(masks_3d)
    
    # Print statistics
    print(f"\n  Particle counts:")
    print(f"    Total particles in 2D segmentation: {n_particles_2d:,}")
    print(f"    Total particles in 3D segmentation: {n_particles_3d:,}")
    print(f"\n  Difference statistics:")
    print(f"    Pixels only in 2D: {only_2d.sum():,} ({100*only_2d.sum()/only_2d.size:.2f}%)")
    print(f"    Pixels only in 3D: {only_3d.sum():,} ({100*only_3d.sum()/only_3d.size:.2f}%)")
    print(f"    Pixels in both: {both.sum():,} ({100*both.sum()/both.size:.2f}%)")
    print(f"    Pixels in neither: {neither.sum():,} ({100*neither.sum()/neither.size:.2f}%)")
    print(f"    Union of differences (2D projection): {union_diff.sum():,} pixels ({100*union_diff.sum()/union_diff.size:.2f}%)")
    
    # Add particle counts to differences dictionary
    differences['n_particles_2d'] = n_particles_2d
    differences['n_particles_3d'] = n_particles_3d
    
    return differences


def save_comparison_results(out_dir, differences, masks_2d, masks_3d):
    """
    Save comparison results and visualizations.
    
    Args:
        out_dir: Output directory
        differences: Dictionary from compute_differences()
        masks_2d: 2D slice segmentations
        masks_3d: 3D aggregated segmentation
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    
    print(f"\n  Saving comparison results to: {out_dir}")
    
    # Save difference arrays
    print(f"    Saving difference arrays...")
    tiff.imwrite(str(out_dir / "differences_only_2d.tif"), differences['only_2d'], imagej=True)
    tiff.imwrite(str(out_dir / "differences_only_3d.tif"), differences['only_3d'], imagej=True)
    tiff.imwrite(str(out_dir / "differences_both.tif"), differences['both'], imagej=True)
    tiff.imwrite(str(out_dir / "differences_union_2d.tif"), differences['union_diff'], imagej=True)
    
    np.save(out_dir / "differences_only_2d.npy", differences['only_2d'])
    np.save(out_dir / "differences_only_3d.npy", differences['only_3d'])
    np.save(out_dir / "differences_both.npy", differences['both'])
    np.save(out_dir / "differences_union_2d.npy", differences['union_diff'])
    
    print(f"      ✓ Saved difference arrays")
    
    # Save visualizations for middle slice
    mid_z = masks_2d.shape[0] // 2
    print(f"    Creating visualizations for slice {mid_z}...")
    
    # 1. Overlay showing differences
    fig, axes = plt.subplots(2, 2, figsize=(16, 16))
    
    # Original 2D segmentation
    axes[0, 0].imshow(label2rgb(masks_2d[mid_z], bg_label=0, alpha=0.7))
    axes[0, 0].set_title(f"2D Slice Segmentation (z={mid_z})")
    axes[0, 0].axis('off')
    
    # Original 3D segmentation
    axes[0, 1].imshow(label2rgb(masks_3d[mid_z], bg_label=0, alpha=0.7))
    axes[0, 1].set_title(f"3D Aggregated Segmentation (z={mid_z})")
    axes[0, 1].axis('off')
    
    # Differences overlay
    diff_overlay = np.zeros((masks_2d.shape[1], masks_2d.shape[2], 3))
    diff_overlay[:, :, 0] = differences['only_2d'][mid_z]  # Red for only 2D
    diff_overlay[:, :, 1] = differences['only_3d'][mid_z]  # Green for only 3D
    diff_overlay[:, :, 2] = differences['both'][mid_z]     # Blue for both
    axes[1, 0].imshow(diff_overlay)
    axes[1, 0].set_title(f"Differences (Red=only 2D, Green=only 3D, Blue=both)")
    axes[1, 0].axis('off')
    
    # Union of differences (2D projection)
    axes[1, 1].imshow(differences['union_diff'], cmap='hot')
    axes[1, 1].set_title("Union of Differences (All Slices)")
    axes[1, 1].axis('off')
    
    plt.tight_layout()
    plt.savefig(out_dir / "comparison_visualization.png", dpi=150, bbox_inches='tight')
    plt.close()
    print(f"      ✓ Saved: comparison_visualization.png")
    
    # 2. Side-by-side comparison
    fig, axes = plt.subplots(1, 3, figsize=(18, 6))
    
    axes[0].imshow(masks_2d[mid_z], cmap='nipy_spectral')
    axes[0].set_title(f"2D Segmentation (z={mid_z})")
    axes[0].axis('off')
    
    axes[1].imshow(masks_3d[mid_z], cmap='nipy_spectral')
    axes[1].set_title(f"3D Segmentation (z={mid_z})")
    axes[1].axis('off')
    
    # Difference map
    diff_map = np.zeros_like(masks_2d[mid_z], dtype=np.float32)
    diff_map[differences['only_2d'][mid_z] > 0] = 1.0  # Red
    diff_map[differences['only_3d'][mid_z] > 0] = 2.0  # Green
    diff_map[differences['both'][mid_z] > 0] = 0.5     # Gray
    
    axes[2].imshow(diff_map, cmap='RdYlGn', vmin=0, vmax=2)
    axes[2].set_title("Differences (Red=only 2D, Green=only 3D)")
    axes[2].axis('off')
    
    plt.tight_layout()
    plt.savefig(out_dir / "comparison_side_by_side.png", dpi=150, bbox_inches='tight')
    plt.close()
    print(f"      ✓ Saved: comparison_side_by_side.png")


def main():
    """Main function to run the comparison."""
    import argparse
    
    parser = argparse.ArgumentParser(
        description="Compare 2D slice segmentations with 3D aggregated segmentation"
    )
    parser.add_argument(
        '--slices-dir',
        type=str,
        required=True,
        help='Directory containing slice_*.npy files'
    )
    parser.add_argument(
        '--seg3d-path',
        type=str,
        required=True,
        help='Path to 3D segmentation file (.tif, .npy, or .pkl)'
    )
    parser.add_argument(
        '--output-dir',
        type=str,
        default=None,
        help='Output directory (default: outputs/compare_2d_3d_TIMESTAMP)'
    )
    parser.add_argument(
        '--config',
        type=str,
        default='config.yaml',
        help='Path to config file (optional, for metadata)'
    )
    
    args = parser.parse_args()
    
    print("="*70)
    print("Comparing 2D and 3D Segmentations")
    print("="*70)
    
    # Create output directory
    if args.output_dir is None:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        output_dir = Path(f"outputs/compare_2d_3d_{timestamp}")
    else:
        output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    print(f"Output directory: {output_dir}")
    
    # Load 2D slice segmentations
    print("\n" + "="*70)
    print("Loading 2D slice segmentations...")
    print("="*70)
    masks_2d, flows_list = load_slice_segmentations(args.slices_dir)
    
    # Load 3D aggregated segmentation
    print("\n" + "="*70)
    print("Loading 3D aggregated segmentation...")
    print("="*70)
    masks_3d = load_3d_segmentation(args.seg3d_path)
    
    # Compute differences
    print("\n" + "="*70)
    print("Computing differences...")
    print("="*70)
    differences = compute_differences(masks_2d, masks_3d)
    
    # Save results
    print("\n" + "="*70)
    print("Saving comparison results...")
    print("="*70)
    save_comparison_results(output_dir, differences, masks_2d, masks_3d)
    
    # Save metadata
    metadata = {
        "timestamp": datetime.now().isoformat(),
        "slices_dir": str(args.slices_dir),
        "seg3d_path": str(args.seg3d_path),
        "masks_2d_shape": list(masks_2d.shape),
        "masks_3d_shape": list(masks_3d.shape),
        "masks_2d_max_label": int(masks_2d.max()),
        "masks_3d_max_label": int(masks_3d.max()),
        "particle_counts": {
            "n_particles_2d": int(differences['n_particles_2d']),
            "n_particles_3d": int(differences['n_particles_3d']),
        },
        "statistics": {
            "pixels_only_2d": int(differences['only_2d'].sum()),
            "pixels_only_3d": int(differences['only_3d'].sum()),
            "pixels_both": int(differences['both'].sum()),
            "pixels_neither": int(differences['neither'].sum()),
            "union_diff_pixels": int(differences['union_diff'].sum()),
            "total_pixels": int(differences['only_2d'].size),
        }
    }
    
    with open(output_dir / "comparison_metadata.json", "w") as f:
        json.dump(metadata, f, indent=2)
    print(f"    ✓ Saved: comparison_metadata.json")
    
    print("\n" + "="*70)
    print("✓ Comparison complete!")
    print("="*70)
    print(f"Results saved to: {output_dir}")


if __name__ == "__main__":
    main()

