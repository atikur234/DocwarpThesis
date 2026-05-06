import cv2
import numpy as np
import os
import math
import glob

# ================= CONFIGURATION =================
# Input Folder (Where your flat Tobacco800 images are)
INPUT_DIR = "input_docs"

# Output Folders (Where the generated data will go)
OUTPUT_IMG_DIR = "output_images"
OUTPUT_MASK_DIR = "output_masks"

# Distortion Parameters (Adjust these if you want more/less curl)
AMPLITUDE = 20   # Height of the curl wave (pixels)
FREQUENCY = 0.01 # Tightness of the curl wave
# =================================================

def ensure_dirs():
    """Creates output directories if they don't exist."""
    os.makedirs(OUTPUT_IMG_DIR, exist_ok=True)
    os.makedirs(OUTPUT_MASK_DIR, exist_ok=True)

def generate_flat_mask(image):
    """
    Creates a binary mask from a flat image.
    Text becomes WHITE (255), Background becomes BLACK (0).
    """
    # Convert to Grayscale
    if len(image.shape) == 3:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    else:
        gray = image
    
    # Adaptive Thresholding (Handles shadows/uneven lighting well)
    mask = cv2.adaptiveThreshold(
        gray, 255, 
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C, 
        cv2.THRESH_BINARY_INV, # Invert: Text is White
        11, 2
    )
    
    # Optional: Dilate to make text lines thicker/connected
    kernel = np.ones((2,2), np.uint8)
    mask = cv2.dilate(mask, kernel, iterations=1)
    
    return mask

def apply_curl_distortion(img, mask):
    """
    Applies a vertical 'Sine Wave' curl to both image and mask.
    This simulates a page being bent.
    """
    rows, cols = img.shape[:2]

    # 1. Create the Source Map (Where pixels come FROM)
    map_x = np.zeros((rows, cols), np.float32)
    map_y = np.zeros((rows, cols), np.float32)

    # 2. Generate the mesh grid for distortion
    for i in range(rows):
        for j in range(cols):
            # The Math: shift Y based on X position (Sine wave)
            offset_y = AMPLITUDE * math.sin(j * FREQUENCY)
            
            # Map the new (i, j) back to source pixel (i - offset, j)
            map_x[i, j] = j 
            map_y[i, j] = i + offset_y 

    # 3. Apply the remapping (Distortion)
    # Distort Image (Linear interpolation for smooth look)
    distorted_img = cv2.remap(img, map_x, map_y, cv2.INTER_LINEAR, 
                              borderMode=cv2.BORDER_CONSTANT, borderValue=(255,255,255))
    
    # Distort Mask (Nearest Neighbor to keep strict black/white)
    distorted_mask = cv2.remap(mask, map_x, map_y, cv2.INTER_NEAREST, 
                               borderMode=cv2.BORDER_CONSTANT, borderValue=0)

    return distorted_img, distorted_mask

def main():
    print("Step 1: Generating Synthetic Data...")
    ensure_dirs()
    
    # Get list of all images in input_docs (including subfolders)
    # Supports .tif, .jpg, .png, .bmp
    extensions = ['*.tif', '*.jpg', '*.jpeg', '*.png', '*.bmp']
    input_files = []
    for ext in extensions:
        input_files.extend(glob.glob(os.path.join(INPUT_DIR, "**", ext), recursive=True))
    
    print(f"Found {len(input_files)} images in '{INPUT_DIR}'. Processing...")

    count = 0
    for file_path in input_files:
        try:
            # 1. Load Image
            original_img = cv2.imread(file_path)
            if original_img is None:
                print(f"  [Error] Could not read {file_path}")
                continue
            
            filename = os.path.basename(file_path)
            
            # --- Checkpoint: Skip if already exists ---
            if os.path.exists(os.path.join(OUTPUT_IMG_DIR, filename)):
                continue

            # 2. Create Flat Binary Mask
            flat_mask = generate_flat_mask(original_img)
            
            # 3. Apply Distortion to BOTH
            final_img, final_mask = apply_curl_distortion(original_img, flat_mask)
            
            # 4. Save Output
            cv2.imwrite(os.path.join(OUTPUT_IMG_DIR, filename), final_img)
            cv2.imwrite(os.path.join(OUTPUT_MASK_DIR, filename), final_mask)
            
            count += 1
            if count % 10 == 0:
                print(f"  Processed {count} images...")

        except Exception as e:
            print(f"  [Error] Failed on {file_path}: {e}")

    print(f"\n[Done] Generated {count} distorted images and masks.")

if __name__ == "__main__":
    main()