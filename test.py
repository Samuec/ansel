import os
import yaml
import cv2
import numpy as np
from pathlib import Path
from datetime import datetime
import tifffile as tiff
import json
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
# Default location: C:\Users\sgvch\.cellpose\models\ (where cpsam should be)

home = Path.home()
default_model_dir = home / ".cellpose" / "models"
cpsam_default = default_model_dir / "cpsam"

# Check if model exists in default location


# ============================================================================
# STEP 3: NOW import cellpose (after setting environment variable)
# ============================================================================
import cellpose.models as models
import cellpose.plot as plot
import matplotlib.pyplot as plt
from segment3d import load_and_preprocess_image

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

# Replicate Cellpose's MODEL_DIR logic (from models.py lines 24-26)
model = models.CellposeModel(gpu=True, pretrained_model = 'cpsam')

# 2D segmentation parameters
eval_kwargs = {
    "do_3D": False,  # 2D mode
    "flow_threshold": 0.4,
    "cellprob_threshold": 1.0,
    "niter": 250,
}

masks, flows, styles = model.eval(image_resize(img[0],400), **eval_kwargs)

plt.imshow(masks)
plt.show()  