from ultralytics import YOLO
import numpy as np
import cv2
import os

print("🚀 Starting Standardized Region Extraction for U-Net...")

# 1. Setup Models and Paths
model = YOLO(r"D:\DocDewarp_Thesis\runs\segment\runs\segment\aj1_model_V26\weights\best.pt")
image_path = r"C:\Users\rambo\Downloads\360b2764-cca0-465b-8b8c-9ac249514b2d.jpg"

# 2. U-Net Tensor Requirements (Change these to match your model's input layer!)
TARGET_W = 1024
TARGET_H = 128

output_dir = "unet_training_tensors"
os.makedirs(output_dir, exist_ok=True)

# Run Prediction
results = model.predict(source=image_path, save=False, imgsz=1024, conf=0.30, device="0")
img = cv2.imread(image_path)
img_h, img_w = img.shape[:2]

crop_count = 0

# 3. Process, Crop, and Pad
print(f"✂️ Cutting and standardizing text regions...")
for result in results:
    if result.masks is not None:
        polygons = result.masks.xy
        
        for poly in polygons:
            x_min, x_max = int(np.min(poly[:, 0])), int(np.max(poly[:, 0]))
            y_min, y_max = int(np.min(poly[:, 1])), int(np.max(poly[:, 1]))
            
            box_width = x_max - x_min
            if box_width < (img_w * 0.015) or len(poly) < 10: 
                continue

            margin = 15
            x1 = max(0, x_min - margin)
            y1 = max(0, y_min - margin)
            x2 = min(img_w, x_max + margin)
            y2 = min(img_h, y_max + margin)
            
            # Extract the raw crop
            cropped_line = img[y1:y2, x1:x2]
            crop_h, crop_w = cropped_line.shape[:2]
            
            # --- THE TENSOR STANDARDIZATION (LETTERBOXING) ---
            
            # Calculate the scale to fit the target box without distorting
            scale = min(TARGET_W / crop_w, TARGET_H / crop_h)
            
            # If the image is larger than the target, shrink it proportionally
            if scale < 1.0:
                new_w = int(crop_w * scale)
                new_h = int(crop_h * scale)
                resized_line = cv2.resize(cropped_line, (new_w, new_h), interpolation=cv2.INTER_AREA)
            else:
                new_w = crop_w
                new_h = crop_h
                resized_line = cropped_line
                
            # Create a blank white canvas of exactly TARGET_H x TARGET_W
            # 255 represents pure white pixels
            canvas = np.ones((TARGET_H, TARGET_W, 3), dtype=np.uint8) * 255
            
            # Calculate exact center coordinates to drop the image
            x_offset = (TARGET_W - new_w) // 2
            y_offset = (TARGET_H - new_h) // 2
            
            # Paste the text line onto the white canvas
            canvas[y_offset:y_offset+new_h, x_offset:x_offset+new_w] = resized_line
            
            # Save the perfectly formatted U-Net tensor
            save_path = os.path.join(output_dir, f"unet_tensor_{crop_count:03d}.jpg")
            cv2.imwrite(save_path, canvas)
            crop_count += 1

print(f"✅ Success! Standardized {crop_count} tensors (Size: {TARGET_W}x{TARGET_H}) into '{output_dir}'.")