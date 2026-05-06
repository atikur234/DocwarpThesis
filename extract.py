from ultralytics import YOLO
import numpy as np
import cv2

# 1. Load Model and Image
model = YOLO(r"D:\DocDewarp_Thesis\runs\segment\runs\segment\aj1_model_V26\weights\best.pt")
image_path = r"c:\Users\rambo\Downloads\360b2764-cca0-465b-8b8c-9ac249514b2d.jpg"

results = model.predict(source=image_path, save=False, imgsz=1024, conf=0.30, device="0")

img = cv2.imread(image_path)
img_h, img_w = img.shape[:2]

for result in results:
    if result.masks is not None:
        polygons = result.masks.xy
        
        for poly in polygons:
            x_coords = poly[:, 0]
            y_coords = poly[:, 1]
            
            x_min, x_max = int(np.min(x_coords)), int(np.max(x_coords))
            box_width = x_max - x_min
            
            # Find the vertical height of the text on the page
            y_center = np.mean(y_coords) 
            
            # Smart Filtering
            if len(poly) < 10 or box_width < (img_w * 0.03): 
                continue
            
            # ---> THE ULTIMATE SPATIAL MATH <---
            # 1. Short flowchart boxes -> Straight rigid line
            if box_width < (img_w * 0.40):
                poly_degree = 1
            # 2. Top 25% of the page (Headers) -> Straight rigid line (Fixes the rainbow!)
            elif y_center < (img_h * 0.25):
                poly_degree = 1
            # 3. Middle/Bottom of the page (Paragraphs) -> 3rd-Degree "S" curve
            else:
                poly_degree = 3
                
            coefficients = np.polyfit(x_coords, y_coords, deg=poly_degree)
            poly_function = np.poly1d(coefficients)
            
            x_curve = np.linspace(x_min, x_max, 100)
            y_curve = poly_function(x_curve)
            
            curve_points = np.vstack((x_curve, y_curve)).astype(np.int32).T
            curve_points = curve_points.reshape((-1, 1, 2))
            
            poly_int = poly.astype(np.int32).reshape((-1, 1, 2))
            cv2.polylines(img, [poly_int], isClosed=True, color=(144, 238, 144), thickness=2)
            cv2.polylines(img, [curve_points], isClosed=False, color=(0, 0, 255), thickness=5)

output_name = "mathematical_proof_v4.jpg"
cv2.imwrite(output_name, img)
print(f"\n✅ Success! Saved mathematical visualization to {output_name}")