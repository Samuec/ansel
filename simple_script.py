#!/usr/bin/env python3
"""
Simple script to load a stack of images and run Cellpose-SAM segmentation.
"""

import os
import yaml
import cv2
import numpy as np
from pathlib import Path
from datetime import datetime
import tifffile as tiff
import json
import pickle
import matplotlib.pyplot as plt
import pandas as pd
from skimage.measure import regionprops_table
from tqdm import tqdm

# ============================================================================
# STEP 1: Set environment variable BEFORE importing cellpose
# ============================================================================
# Cellpose reads CELLPOSE_LOCAL_MODELS_PATH at module import time
# This MUST be set before importing cellpose.models

print("="*70)
print("Setting up Cellpose model path...")
print("="*70)

# Load config
with open('config.yaml', 'r') as f:
    config = yaml.safe_load(f)

# ============================================================================
# STEP 2: Set up model path (if needed) BEFORE importing cellpose
# ============================================================================
# Cellpose reads CELLPOSE_LOCAL_MODELS_PATH at import time
# Default location: C:\Users\Sam\.cellpose\models\ (where cpsam should be)

home = Path.home()
default_model_dir = home / ".cellpose" / "models"
cpsam_default = default_model_dir / "cpsam"

# ============================================================================
# STEP 3: NOW import cellpose (after setting environment variable)
# ============================================================================
import cellpose.models as models
import cellpose.plot as plot
import cellpose.io as io
import matplotlib.pyplot as plt
from skimage.exposure import rescale_intensity

# Optionally use u-Segment3D for 2D-to-3D aggregation
try:
    import segment3D.parameters as uSegment3D_params
    import segment3D.usegment3d as uSegment3D
    USEGMENT3D_AVAILABLE = True
except ImportError:
    USEGMENT3D_AVAILABLE = False
    uSegment3D_params = None
    uSegment3D = None

def load_and_preprocess_image(input_tiff):
    """Load TIFF stack and normalize to [0,1]."""
    input_path = Path(input_tiff).resolve()
    print(f"  Loading TIFF: {input_path}")
    
    if not input_path.exists():
        raise FileNotFoundError(
            f"Input TIFF file not found: {input_path}\n"
            f"  (resolved from: {input_tiff})"
        )
    
    img = tiff.imread(str(input_path)).astype(np.float32)
    
    # Check if 3D
    if img.ndim != 3:
        raise ValueError(f"Expected 3D TIFF stack (Z,Y,X), got {img.ndim}D array")
    
    if img.shape[0] == 1:
        raise ValueError("TIFF stack has only 1 slice (Z=1). This is not a 3D stack.")
    
    print(f"  Raw image shape (Z,Y,X): {img.shape}")
    print(f"  Raw image dtype: {img.dtype}, range: [{img.min():.3f}, {img.max():.3f}]")
    
    # Normalize intensity
    img = rescale_intensity(img, in_range="image", out_range=(0, 1))
    print(f"  Normalized image range: [{img.min():.3f}, {img.max():.3f}]")
    
    return img

# Verify Cellpose's MODEL_DIR matches our expectation
# Cellpose sets MODEL_DIR at import time, so we can check it now
# ============================================================================
# STEP 3: Load image
# ============================================================================
print("\n" + "="*70)
print("Loading image...")
print("="*70)

input_tiff = config['io']['input_tiff']
img = load_and_preprocess_image(input_tiff)

def image_resize(img, resize=400):
    ny,nx = img.shape[:2]
    if np.array(img.shape).max() > resize:
        if ny>nx:
            nx = int(nx/ny * resize)
            ny = resize
        else:
            ny = int(ny/nx * resize)
            nx = resize
        shape = (nx,ny)
        img = cv2.resize(img, shape)
    img = img.astype(np.uint8)
    return img

print(f"✓ Image loaded: shape={img.shape}, dtype={img.dtype}")
print(f"  Value range: [{img.min():.3f}, {img.max():.3f}]")

# ============================================================================
# STEP 4: Initialize model
# ============================================================================
print("\n" + "="*70)
print("Initializing Cellpose-SAM model...")
print("="*70)

# Replicate Cellpose's MODEL_DIR logic (from models.py lines 24-26)
model = models.CellposeModel(gpu=True, pretrained_model = 'cpsam')
    
# ============================================================================
# STEP 5: Run segmentation (2D or 3D based on config)
# ============================================================================
# Get calibration parameters
px_xy = float(config["calibration"]["px_xy"])
dz = float(config["calibration"]["dz"])
anisotropy = dz / px_xy

# Get segmentation mode from config
segmentation_mode = config.get("segmentation", {}).get("mode", "3d").lower()
if segmentation_mode not in ("2d", "3d"):
    raise ValueError(f"Invalid segmentation mode: {segmentation_mode}. Must be '2d' or '3d'")

# Get segmentation parameters from config
cellpose_cfg = config.get("cellpose3d", {})
diameter = cellpose_cfg.get("diameter", 15)
flow_threshold = cellpose_cfg.get("flow_threshold", 0.2)
cellprob_threshold = cellpose_cfg.get("cellprob_threshold", 0.0)
min_size = cellpose_cfg.get("min_size", 20)
batch_size = cellpose_cfg.get("batch_size", 8)
resize_value = cellpose_cfg.get("resize", 1000)
max_iter = cellpose_cfg.get("max_iter", 250)

print(f"\n" + "="*70)
if segmentation_mode == "2d":
    print("Running 2D segmentation (slice-by-slice)...")
else:
    print("Running 3D segmentation...")
print("="*70)

print(f"  Image shape (Z,Y,X): {img.shape}")
print(f"  Anisotropy (dz/px_xy): {anisotropy:.3f}")
print(f"  Segmentation parameters:")
print(f"    - diameter: {diameter} pixels")
print(f"    - flow_threshold: {flow_threshold}")
print(f"    - cellprob_threshold: {cellprob_threshold}")
print(f"    - min_size: {min_size} {'pixels' if segmentation_mode == '2d' else 'voxels'}")
if segmentation_mode == "3d":
    print(f"    - batch_size: {batch_size}")
print(f"    - resize: {resize_value}")
print(f"    - max_iter (niter): {max_iter}")

Z, Y, X = img.shape


# 2D mode: process each slice separately
print(f"  Processing {Z} slices individually in 2D mode...")

# Create output directory before processing (for incremental saving)
timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
out_dir = Path(f"outputs/simple_script_{timestamp}")
out_dir.mkdir(parents=True, exist_ok=True)
slices_dir = out_dir / "slices"
slices_dir.mkdir(exist_ok=True)
print(f"✓ Output directory: {out_dir}")


# Process each slice
print(f"  Starting to process {Z} slices...")
for z in tqdm(range(Z), desc="  2D Segmentation", unit="slice"):

    
    # 2D segmentation parameters
    eval_kwargs = {
        "do_3D": False,  # 2D mode
        "flow_threshold": flow_threshold,
        "cellprob_threshold": cellprob_threshold,
        "niter": max_iter,
    }
    
    masks, flows, styles = model.eval(img[z], **eval_kwargs)

    io.masks_flows_to_seg(
    images=img[z],
    masks=masks,
    flows=flows,
    file_names=f"{slices_dir}/slice_{z}.npy"
    )


# ============================================================================
# STEP 6: Save numerical arrays for post-processing
# ============================================================================
# Note: Output directory was already created before the loop for incremental saving
print("\n" + "="*70)
print("Saving numerical arrays...")
print("="*70)


# ============================================================================
# STEP 7: Save visualization images
# ============================================================================
print("\n" + "="*70)
print("Saving visualization images...")
print("="*70)

# Save visualization of middle slice
print("  Saving visualization images (middle slice)...")
mid_z = img.shape[0] // 2
from skimage.color import label2rgb
from skimage.util import img_as_ubyte   

# Segmentation visualization

fig2 = plt.figure(figsize=(12, 12))

plot.show_segmentation(fig2, img[9], masks, flows[0])

plt.axis('off')
plt.tight_layout()
plt.savefig(out_dir / "segmentation_mid_slice.png", dpi=150, bbox_inches='tight')
plt.close(fig2)
print(f"    ✓ Saved: segmentation_mid_slice.png")

# Overlay visualization (masks on image)
overlay = label2rgb(masks, image=img[9], bg_label=0, alpha=0.5)
fig3 = plt.figure(figsize=(10, 10))
plt.imshow(overlay)
plt.title(f"Segmentation Overlay (slice {mid_z}/{img.shape[0]-1})")
plt.axis('off')
plt.tight_layout()
plt.savefig(out_dir / "overlay_mid_slice.png", dpi=150, bbox_inches='tight')
plt.close(fig3)
print(f"    ✓ Saved: overlay_mid_slice.png")

# ============================================================================
# STEP 10: Save metadata and parameters
# ============================================================================
# print("\n" + "="*70)
# print("Saving metadata...")
# print("="*70)

# metadata = {
#     "timestamp": timestamp,
#     "input_file": str(config['io']['input_tiff']),
#     "image_shape": list(img.shape),
#     "image_dtype": str(img.dtype),
#     "image_value_range": [float(img.min()), float(img.max())],
#     "calibration": {
#         "px_xy": px_xy,
#         "dz": dz,
#         "anisotropy": anisotropy
#     },
#     "segmentation_params": {
#         "mode": segmentation_mode,
#         "diameter": diameter,
#         "flow_threshold": flow_threshold,
#         "cellprob_threshold": cellprob_threshold,
#         "min_size": min_size,
#         "batch_size": batch_size,
#         "resize": resize_value,
#         "max_iter": max_iter,
#         "pretrained_model": "cpsam"
#     },
#     "results": {
#         "n_objects": int(masks_3d.max()),
#         "masks_shape": list(masks_3d.shape),
#         "masks_dtype": str(masks_3d.dtype),
#         "masks_value_range": [int(masks_3d.min()), int(masks_3d.max())]
#     },
#     "centroids": {
#         "computed": compute_measurements,
#         "n_objects": len(df_objects),
#         "columns": list(df_objects.columns) if len(df_objects) > 0 else []
#     },
#     "flows_info": {
#         "available": flow is not None and len(flow) > 0,
#         "n_components": len(flow) if flow is not None else 0,
#         "flow_xy_shape": (
#             list(flow[0].shape) if (
#                 flow is not None and len(flow) > 0 and 
#                 isinstance(flow[0], np.ndarray)
#             ) else (
#                 "list" if (
#                     flow is not None and len(flow) > 0 and 
#                     isinstance(flow, list)
#                 ) else None
#             )
#         ),
#         "probability_map_available": (
#             flow is not None and len(flow) > 1 and flow[1] is not None and
#             isinstance(flow[1], np.ndarray)
#         ),
#         "probability_map_shape": (
#             list(flow[1].shape) if (
#                 flow is not None and len(flow) > 1 and flow[1] is not not None and
#                 isinstance(flow[1], np.ndarray)
#             ) else None
#         )
#     }
# }

# with open(out_dir / "metadata.json", "w") as f:
#     json.dump(metadata, f, indent=2)

# print(f"    ✓ Saved: metadata.json")

