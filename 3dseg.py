# -*- coding: utf-8 -*-
"""
Created on Sun Nov  9 18:03:51 2025

@author: Sam
"""

import segment3D.parameters as uSegment3D_params
import segment3D.usegment3d as uSegment3D
import segment3D.file_io as uSegment3D_fio
import numpy as np
import glob, os
from scipy.special import expit  # sigmoid

# ------------------------------------------------------------------
# 1) Find your *_seg.npy files for the XY view and sort by z index
# ------------------------------------------------------------------
seg_files_xy = sorted(glob.glob(r"C:/Users/Sam/ansel/outputs/simple_script_20251109_182133/slices/*.npy"))  # adjust pattern

# sanity check: should == number of z planes
Z = len(seg_files_xy)
print("Found", Z, "XY slices")

# ------------------------------------------------------------------
# 2) Load one file to get (Y, X)
# ------------------------------------------------------------------
test_dat = np.load(seg_files_xy[0], allow_pickle=True).item()
f3_test  = test_dat["flows"][3]           # (3, Y, X)

test_dat   = np.load(seg_files_xy[0], allow_pickle=True).item()

# Get spatial size from the masks (always a numpy array)
test_masks = test_dat["masks"]          # 2D: (Y, X)
Y, X       = test_masks.shape

# ------------------------------------------------------------------
# 3) Allocate volumes for prob and flows
#    prob_xy: (Z, Y, X)
#    flows_xy: (2, Z, Y, X) -> [dY, dX]
# ------------------------------------------------------------------
img_segment_2D_xy_probs = np.zeros((Z, Y, X), dtype=np.float32)
img_segment_2D_xy_flows = np.zeros((2, Z, Y, X), dtype=np.float32)

# ------------------------------------------------------------------
# 4) Fill volumes slice-by-slice
# ------------------------------------------------------------------
for z, fname in enumerate(seg_files_xy):
    dat = np.load(fname, allow_pickle=True).item()
    f3  = dat["flows"][4]        # shape (3, Y, X) = [dY, dX, cellprob]

    dY    = f3[0].astype(np.float32)
    dX    = f3[1].astype(np.float32)
    cellp = f3[2].astype(np.float32)

    # --- (a) probability 0–1 ---
    # Option 1 (recommended): logistic of raw cellprob
    prob = expit(cellp)          # sigmoid: 1 / (1 + exp(-x))

    # Option 2 (alternative): rescale the uint8-like version
    # prob = dat["flows"][1].astype(np.float32) / 255.0

    img_segment_2D_xy_probs[z] = prob

    # --- (b) unit-length gradients ---
    mag = np.sqrt(dY**2 + dX**2) + 1e-8
    dY_unit = dY / mag
    dX_unit = dX / mag

    img_segment_2D_xy_flows[0, z] = dY_unit
    img_segment_2D_xy_flows[1, z] = dX_unit

print("XY probs shape:", img_segment_2D_xy_probs.shape)   # (Z, Y, X)
print("XY flows shape:", img_segment_2D_xy_flows.shape)   # (2, Z, X, Y)


aggregation_params = uSegment3D_params.get_2D_to_3D_aggregation_params()
# make sure that we say we are using Cellpose probability predictions which needs to be normalized. If not using Cellpose predicted masks, then set this to be False. We assume this has been appropriately normalized to 0-1
aggregation_params['combine_cell_probs']['cellpose_prob_mask'] = True 

# add some temporal decay 
aggregation_params['gradient_descent']['gradient_decay'] = 0.1 # increase this to alleviate splitting of elongated/branching structures with cellpose gradients or decrease towards 0.0 to encourage splitting. 
aggregation_params['postprocess_binary']['binary_fill_holes'] = True # we want the base segmentations to have holes filled
            

# Aggregate 2D labels to 3D
segmentation3D, (probability3D, gradients3D) = uSegment3D.aggregate_2D_to_3D_segmentation_direct_method(
    probs=[img_segment_2D_xy_probs,[],[]],
    gradients = [img_segment_2D_xy_flows,[],[]],
    params=aggregation_params,
    savefolder=None,
    basename=None
)


output_dir = "outputs/3dseg"
# 2. joint the save folder with the filename we wish to use. 2 files will be saved, 1=segmentation as labels and 2nd = 16color RGB colored segmentation for visualization
uSegment3D_fio.save_segmentation(os.path.join(output_dir,
                                                'uSegment3D_lamellipodia_labels.tif'), segmentation3D)


# 3. if you want to save the intermediate combined probability and gradients, we recommend using pickle 
uSegment3D_fio.write_pickle(os.path.join(output_dir,
                                                'uSegment3D_lamellipodia_3Dcombined_probs_and_gradients'), 
                            savedict={'probs': probability3D.astype(np.float32),
                                        'gradients': gradients3D.astype(np.float32)})