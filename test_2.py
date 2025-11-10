import numpy as np
from cellpose import models, core, io, plot, utils
from pathlib import Path
from tqdm import trange
import matplotlib.pyplot as plt
from natsort import natsorted
from segment3d import load_and_preprocess_image
import yaml
import tifffile as tiff
from datetime import datetime
import pickle
from skimage.color import label2rgb
from skimage.util import img_as_ubyte
import cv2

io.logger_setup() # run this to get printing of progress

#Check if colab notebook instance has GPU access
if core.use_gpu()==False:
  raise ImportError("No GPU access, change your runtime")

print("="*70)
print("Setting up Cellpose model path...")
print("="*70)

# Load config
with open('config.yaml', 'r') as f:
    config = yaml.safe_load(f)

model = models.CellposeModel(gpu=True, pretrained_model = 'cpsam')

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

flow_threshold = 0.4
cellprob_threshold = 0.0
tile_norm_blocksize = 0

masks, flows, _ = model.eval(image_resize(img,400), do_3D = False, flow_threshold=flow_threshold, cellprob_threshold=cellprob_threshold,
                                  normalize={"tile_norm_blocksize": tile_norm_blocksize})

# ============================================================================
# Save outputs: masks, flows, and probability maps
# ============================================================================
print("\n" + "="*70)
print("Setting up output directory...")
print("="*70)

timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
out_dir = Path(f"outputs/test_2_{timestamp}")
out_dir.mkdir(parents=True, exist_ok=True)
print(f"✓ Output directory: {out_dir}")

print("\n" + "="*70)
print("Saving masks, flows, and probability maps...")
print("="*70)

# Save masks (as TIFF and NPY)
print("  Saving masks...")
tiff.imwrite(
    str(out_dir / "masks_3d.tif"),
    masks.astype(np.uint16),
    imagej=True
)
np.save(out_dir / "masks_3d.npy", masks)
print(f"    ✓ Saved: masks_3d.tif, masks_3d.npy")
print(f"    Shape: {masks.shape}, dtype: {masks.dtype}, max label: {masks.max()}")

# Save flows and probability maps
print("  Saving flows...")
if flows is not None:
    # Handle 3D mode: flows is a structure where flows[0] = XY flow, flows[1] = probability map, flows[2] = Z flow
    if isinstance(flows, (list, tuple)) and len(flows) > 0:
        # Save XY flow (flows[0])
        flow_xy = flows[0]
        if flow_xy is not None:
            if flow_xy.ndim >= 2:
                tiff.imwrite(
                    str(out_dir / "flows_xy.tif"),
                    flow_xy.astype(np.float32),
                    imagej=True
                )
                np.save(out_dir / "flows_xy.npy", flow_xy)
                print(f"    ✓ Saved: flows_xy.tif, flows_xy.npy (shape: {flow_xy.shape})")
        
        # Save probability map (flows[1])
        if len(flows) > 1 and flows[1] is not None:
            prob_map = flows[1]
            tiff.imwrite(
                str(out_dir / "probability_map.tif"),
                prob_map.astype(np.float32),
                imagej=True
            )
            np.save(out_dir / "probability_map.npy", prob_map)
            print(f"    ✓ Saved: probability_map.tif, probability_map.npy (shape: {prob_map.shape})")
            print(f"    Range: [{prob_map.min():.3f}, {prob_map.max():.3f}]")
        
        # Save Z flow if available (flows[2])
        if len(flows) > 2 and flows[2] is not None:
            flow_z = flows[2]
            tiff.imwrite(
                str(out_dir / "flows_z.tif"),
                flow_z.astype(np.float32),
                imagej=True
            )
            np.save(out_dir / "flows_z.npy", flow_z)
            print(f"    ✓ Saved: flows_z.tif, flows_z.npy (shape: {flow_z.shape})")
        
        # Save complete flows structure using pickle (handles inhomogeneous shapes)
        with open(out_dir / "flows_complete.pkl", "wb") as f:
            pickle.dump(flows, f)
        print(f"    ✓ Saved: flows_complete.pkl (complete flows structure)")
    else:
        # If flows is not in expected format, save as pickle
        with open(out_dir / "flows_complete.pkl", "wb") as f:
            pickle.dump(flows, f)
        print(f"    ✓ Saved: flows_complete.pkl (flows structure)")
else:
    print("    ⚠ No flows available to save")

print(f"\n✓ All outputs saved to: {out_dir}")

# ============================================================================
# Display results and slices
# ============================================================================
print("\n" + "="*70)
print("Generating visualizations...")
print("="*70)

Z, Y, X = img.shape
mid_z = Z // 2

# 1. Display multiple slices with mask overlays
print("  Creating multi-slice overview...")
n_slices = min(8, Z)  # Show up to 8 slices
slice_indices = np.linspace(0, Z-1, n_slices, dtype=int)

fig1 = plt.figure(figsize=(20, 3))
for i, iplane in enumerate(slice_indices):
    # Get RGB image for this slice
    if img.ndim == 4 and img.shape[3] >= 2:
        img0 = plot.image_to_rgb(img[iplane, [1,0]].copy(), channels=[2,3])
    else:
        # If image doesn't have channels, convert to RGB
        img0 = np.stack([img[iplane]] * 3, axis=-1) if img.ndim == 3 else img[iplane]
        if img0.max() <= 1.0:
            img0 = (img0 * 255).astype(np.uint8)
        else:
            img0 = img_as_ubyte(img0)
    
    plt.subplot(1, n_slices, i+1)
    outlines = utils.masks_to_outlines(masks[iplane])
    outX, outY = np.nonzero(outlines)
    imgout = img0.copy()
    if len(outX) > 0:
        imgout[outX, outY] = np.array([255, 75, 75])
    plt.imshow(imgout)
    plt.title(f'Slice {iplane}')
    plt.axis('off')
plt.tight_layout()
plt.savefig(out_dir / "multi_slice_overview.png", dpi=150, bbox_inches='tight')
plt.close(fig1)
print(f"    ✓ Saved: multi_slice_overview.png")

# 2. Display middle slice with segmentation
print("  Creating middle slice segmentation visualization...")
if flows is not None and len(flows) > 0:
    fig2 = plt.figure(figsize=(12, 12))
    # Get flow data for middle slice
    if isinstance(flows[0], np.ndarray) and flows[0].ndim == 3:
        flow_data = flows[0][mid_z]
    else:
        flow_data = flows[0]
    plot.show_segmentation(fig2, img[mid_z], masks[mid_z], flow_data)
    plt.axis('off')
    plt.tight_layout()
    plt.savefig(out_dir / "segmentation_mid_slice.png", dpi=150, bbox_inches='tight')
    plt.close(fig2)
    print(f"    ✓ Saved: segmentation_mid_slice.png")

# 3. Display overlay (masks on image) for middle slice
print("  Creating overlay visualization...")
overlay = label2rgb(masks[mid_z], image=img[mid_z], bg_label=0, alpha=0.5)
fig3 = plt.figure(figsize=(10, 10))
plt.imshow(overlay)
plt.title(f"Segmentation Overlay (slice {mid_z}/{Z-1})")
plt.axis('off')
plt.tight_layout()
plt.savefig(out_dir / "overlay_mid_slice.png", dpi=150, bbox_inches='tight')
plt.close(fig3)
print(f"    ✓ Saved: overlay_mid_slice.png")

# 4. Display probability map if available
if flows is not None and len(flows) > 1 and flows[1] is not None:
    print("  Creating probability map visualization...")
    prob_map = flows[1]
    if prob_map.ndim == 3:
        prob_slice = prob_map[mid_z]
    else:
        prob_slice = prob_map
    
    fig4 = plt.figure(figsize=(10, 10))
    plt.imshow(prob_slice, cmap='hot', interpolation='nearest')
    plt.colorbar(label='Probability')
    plt.title(f"Probability Map (slice {mid_z}/{Z-1})")
    plt.axis('off')
    plt.tight_layout()
    plt.savefig(out_dir / "probability_map_mid_slice.png", dpi=150, bbox_inches='tight')
    plt.close(fig4)
    print(f"    ✓ Saved: probability_map_mid_slice.png")

# 5. Display flow visualization if available
if flows is not None and len(flows) > 0 and flows[0] is not None:
    print("  Creating flow visualization...")
    flow_xy = flows[0]
    if flow_xy.ndim == 3:
        flow_slice = flow_xy[mid_z]
    else:
        flow_slice = flow_xy
    
    if flow_slice.ndim == 2:
        fig5 = plt.figure(figsize=(10, 10))
        plt.imshow(flow_slice, cmap='viridis', interpolation='nearest')
        plt.colorbar(label='Flow Magnitude')
        plt.title(f"XY Flow (slice {mid_z}/{Z-1})")
        plt.axis('off')
        plt.tight_layout()
        plt.savefig(out_dir / "flow_xy_mid_slice.png", dpi=150, bbox_inches='tight')
        plt.close(fig5)
        print(f"    ✓ Saved: flow_xy_mid_slice.png")
    elif flow_slice.ndim == 3 and flow_slice.shape[0] == 2:
        # Two-channel flow (X and Y components)
        fig5 = plt.figure(figsize=(15, 5))
        plt.subplot(1, 3, 1)
        plt.imshow(flow_slice[0], cmap='RdBu', interpolation='nearest')
        plt.colorbar(label='Flow X')
        plt.title(f"Flow X (slice {mid_z})")
        plt.axis('off')
        
        plt.subplot(1, 3, 2)
        plt.imshow(flow_slice[1], cmap='RdBu', interpolation='nearest')
        plt.colorbar(label='Flow Y')
        plt.title(f"Flow Y (slice {mid_z})")
        plt.axis('off')
        
        plt.subplot(1, 3, 3)
        flow_mag = np.sqrt(flow_slice[0]**2 + flow_slice[1]**2)
        plt.imshow(flow_mag, cmap='viridis', interpolation='nearest')
        plt.colorbar(label='Flow Magnitude')
        plt.title(f"Flow Magnitude (slice {mid_z})")
        plt.axis('off')
        
        plt.tight_layout()
        plt.savefig(out_dir / "flow_xy_mid_slice.png", dpi=150, bbox_inches='tight')
        plt.close(fig5)
        print(f"    ✓ Saved: flow_xy_mid_slice.png")

# ============================================================================
# Display results interactively
# ============================================================================
print("\n" + "="*70)
print("Displaying results (interactive)...")
print("="*70)

# Show multi-slice overview
print("  Displaying multi-slice overview...")
fig_display1 = plt.figure(figsize=(20, 3))
for i, iplane in enumerate(slice_indices):
    if img.ndim == 4 and img.shape[3] >= 2:
        img0 = plot.image_to_rgb(img[iplane, [1,0]].copy(), channels=[2,3])
    else:
        img0 = np.stack([img[iplane]] * 3, axis=-1) if img.ndim == 3 else img[iplane]
        if img0.max() <= 1.0:
            img0 = (img0 * 255).astype(np.uint8)
        else:
            img0 = img_as_ubyte(img0)
    
    plt.subplot(1, n_slices, i+1)
    outlines = utils.masks_to_outlines(masks[iplane])
    outX, outY = np.nonzero(outlines)
    imgout = img0.copy()
    if len(outX) > 0:
        imgout[outX, outY] = np.array([255, 75, 75])
    plt.imshow(imgout)
    plt.title(f'Slice {iplane}')
    plt.axis('off')
plt.tight_layout()
plt.show()

# Show middle slice segmentation
if flows is not None and len(flows) > 0:
    print("  Displaying middle slice segmentation...")
    fig_display2 = plt.figure(figsize=(12, 12))
    if isinstance(flows[0], np.ndarray) and flows[0].ndim == 3:
        flow_data = flows[0][mid_z]
    else:
        flow_data = flows[0]
    plot.show_segmentation(fig_display2, img[mid_z], masks[mid_z], flow_data)
    plt.axis('off')
    plt.tight_layout()
    plt.show()

# Show overlay
print("  Displaying overlay...")
fig_display3 = plt.figure(figsize=(10, 10))
overlay_display = label2rgb(masks[mid_z], image=img[mid_z], bg_label=0, alpha=0.5)
plt.imshow(overlay_display)
plt.title(f"Segmentation Overlay (slice {mid_z}/{Z-1})")
plt.axis('off')
plt.tight_layout()
plt.show()

print(f"\n✓ All visualizations saved to: {out_dir}")
print(f"  - multi_slice_overview.png")
print(f"  - segmentation_mid_slice.png")
print(f"  - overlay_mid_slice.png")
if flows is not None and len(flows) > 1 and flows[1] is not None:
    print(f"  - probability_map_mid_slice.png")
if flows is not None and len(flows) > 0 and flows[0] is not None:
    print(f"  - flow_xy_mid_slice.png")