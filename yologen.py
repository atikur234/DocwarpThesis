import cv2
import numpy as np
import os
import shutil
import glob
from sklearn.model_selection import train_test_split

# ================= CONFIGURATION =================
MASK_DIR = "output_masks"       
IMG_DIR = "output_images"       
OUTPUT_BASE = "datasets/thesis_data" 
# =================================================

def ensure_yolo_dirs():
    # Remove old dataset if it exists to avoid mixing data
    if os.path.exists(OUTPUT_BASE):
        shutil.rmtree(OUTPUT_BASE)
    
    for split in ['train', 'val']:
        os.makedirs(os.path.join(OUTPUT_BASE, 'images', split), exist_ok=True)
        os.makedirs(os.path.join(OUTPUT_BASE, 'labels', split), exist_ok=True)

def mask_to_polygon(mask_path):
    mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
    if mask is None: return None
    
    h, w = mask.shape
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    polygons = []
    for cnt in contours:
        if cv2.contourArea(cnt) < 50: 
            continue
            
        # --- FIX: SIMPLIFY POLYGON (Reduces points from 2000 -> 50) ---
        epsilon = 0.005 * cv2.arcLength(cnt, True)
        approx = cv2.approxPolyDP(cnt, epsilon, True)
        
        # If simplification made it invalid (<3 points), skip
        if len(approx) < 3: continue
        # -----------------------------------------------------------

        # Normalize (0 to 1)
        poly = approx.reshape(-1, 2).astype(float)
        poly[:, 0] /= w 
        poly[:, 1] /= h 
        
        # Format for YOLO
        poly_flat = poly.flatten().tolist()
        str_poly = "0 " + " ".join([f"{p:.6f}" for p in poly_flat])
        polygons.append(str_poly)
        
    return polygons

def main():
    print("Step 2: Optimizing Dataset for YOLO...")
    ensure_yolo_dirs()
    
    mask_files = glob.glob(os.path.join(MASK_DIR, "**", "*.*"), recursive=True)
    mask_files = [f for f in mask_files if f.lower().endswith(('.png', '.jpg', '.bmp'))]
    
    if not mask_files:
        print("[ERROR] No masks found! Run Step 1 first.")
        return

    train_files, val_files = train_test_split(mask_files, test_size=0.2, random_state=42)

    count = 0
    for split, files in [('train', train_files), ('val', val_files)]:
        print(f"Processing {split} set ({len(files)} images)...")
        
        for mask_path in files:
            # Find matching image
            filename = os.path.basename(mask_path)
            # Try to find the image in the parallel folder
            img_path = os.path.join(IMG_DIR, filename)
            
            # If not found directly, search recursively (robustness)
            if not os.path.exists(img_path):
                 # Try finding it in subfolders if Step 1 made them
                 candidates = glob.glob(os.path.join(IMG_DIR, "**", filename), recursive=True)
                 if candidates: img_path = candidates[0]
                 else: continue

            # Convert
            polygons = mask_to_polygon(mask_path)
            if not polygons: continue
            
            # Save Label
            name_no_ext = os.path.splitext(filename)[0]
            label_out_path = os.path.join(OUTPUT_BASE, 'labels', split, name_no_ext + ".txt")
            with open(label_out_path, 'w') as f:
                f.write("\n".join(polygons))
                
            # Copy Image
            img_out_path = os.path.join(OUTPUT_BASE, 'images', split, filename)
            shutil.copy2(img_path, img_out_path)
            
            count += 1
            if count % 100 == 0:
                print(f"  Converted {count} files...", end='\r')

    print(f"\n[SUCCESS] Optimized Dataset Ready: {OUTPUT_BASE}")

if __name__ == "__main__":
    main()