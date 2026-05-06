from ultralytics import YOLO
import numpy as np
import cv2
from scipy.interpolate import griddata

print("🚀 Starting Phase 3: Generalized Document Dewarping...")

# 1. Load Model and Image
model = YOLO(r"D:\DocDewarp_Thesis\runs\segment\runs\segment\aj1_model_V26\weights\best.pt")
image_path = r"C:\Users\rambo\Downloads\360b2764-cca0-465b-8b8c-9ac249514b2d.jpg"

results = model.predict(source=image_path, save=False, imgsz=1024, conf=0.30, device="0")

img = cv2.imread(image_path)
h, w = img.shape[:2]

src_points = []
dst_points = []

# 2. Extract Math and Calculate Displacements
print("📐 Calculating generalized mathematical grid...")
for result in results:
    if result.masks is not None:
        polygons = result.masks.xy
        
        for poly in polygons:
            x_coords = poly[:, 0]
            y_coords = poly[:, 1]
            
            x_min, x_max = int(np.min(x_coords)), int(np.max(x_coords))
            box_width = x_max - x_min
            
            # ---> FIX 1: Relaxed Filtering <---
            # Lowered the threshold so we don't accidentally ignore short code blocks
            if len(poly) < 10 or box_width < (w * 0.015): 
                continue
            
            # ---> FIX 2: Generalized Polynomial Math <---
            # If it's a very short word, keep it straight
            if box_width < (w * 0.15):
                poly_degree = 1
            # For most text lines (like code blocks), use a 2nd-degree curve to catch wrinkles safely
            elif box_width < (w * 0.50):
                poly_degree = 2
            # For extremely long lines spanning the whole page, use the 3rd-degree S-curve
            else:
                poly_degree = 3
                
            coefficients = np.polyfit(x_coords, y_coords, deg=poly_degree)
            poly_function = np.poly1d(coefficients)
            
            # Generate 50 points evenly spaced along this curve
            x_curve = np.linspace(x_min, x_max, 50)
            y_curve = poly_function(x_curve)
            
            # Calculate the "Target" Y (A perfectly straight horizontal line)
            flat_y = np.mean(y_curve)
            
            for x, y in zip(x_curve, y_curve):
                src_points.append([x, y])         
                dst_points.append([x, flat_y])    

src_points = np.array(src_points)
dst_points = np.array(dst_points)

# 3. Anchor the Corners
print("📌 Pinning image anchors...")
anchors = np.array([
    [0, 0], [w, 0], [0, h], [w, h],                
    [w/2, 0], [w/2, h], [0, h/2], [w, h/2]         
])
src_points = np.vstack((src_points, anchors))
dst_points = np.vstack((dst_points, anchors))

# Calculate the difference
dx = dst_points[:, 0] - src_points[:, 0]
dy = dst_points[:, 1] - src_points[:, 1]

# 4. Generate mesh
print("🕸️ Building 2D Mesh Grid (This takes a few seconds)...")
grid_x, grid_y = np.meshgrid(np.arange(w), np.arange(h))

# 5. Interpolate
grid_dx = griddata(src_points, dx, (grid_x, grid_y), method='linear', fill_value=0)
grid_dy = griddata(src_points, dy, (grid_x, grid_y), method='linear', fill_value=0)

map_x = (grid_x - grid_dx).astype(np.float32)
map_y = (grid_y - grid_dy).astype(np.float32)

# 6. PULL!
print("✨ Un-wrinkling the document...")
dewarped_img = cv2.remap(img, map_x, map_y, interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=(255,255,255))

output_name = "final_dewarped_crumpled.jpg"
cv2.imwrite(output_name, dewarped_img)
print(f"✅ Masterpiece complete! Saved to {output_name}")