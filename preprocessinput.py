from ultralytics import YOLO
import cv2
import numpy as np

# ================= CONFIGURATION =================
# Use your best model
MODEL_PATH = "runs/segment/thesis_model_v1/weights/best.pt"

# Use the wrinkled image path
TEST_IMAGE = r"c:\Users\rambo\Downloads\d8c8836b-c496-4a77-a628-0a39edac9cc1.jpg" 
# =================================================

def heavy_duty_cleaner(image):
    """
    Removes shadows and wrinkles using Morphological Operations.
    Think of this as 'digital ironing'.
    """
    # 1. Convert to grayscale
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    
    # 2. Define a "structure" (size of the features we want to keep)
    # We want to keep text (small), but remove background (large shadows)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (20, 20))
    
    # 3. Top-Hat Transform: Extracts bright text from dark background
    # This is magic for removing shadows!
    tophat = cv2.morphologyEx(gray, cv2.MORPH_TOPHAT, kernel)
    
    # 4. Threshold to make text pure white and paper pure black
    _, binary = cv2.threshold(tophat, 30, 255, cv2.THRESH_BINARY)
    
    # 5. Convert back to color format for YOLO
    final = cv2.cvtColor(binary, cv2.COLOR_GRAY2BGR)
    
    return final

def main():
    model = YOLO(MODEL_PATH)
    
    # 1. Load Original Image
    original_img = cv2.imread(TEST_IMAGE)
    if original_img is None:
        print("Image not found!")
        return

    # 2. Apply the Cleaner
    print("Applying digital ironing...")
    cleaned_img = heavy_duty_cleaner(original_img)
    
    # Show the cleaned version so you can see the difference
    cv2.imshow("Cleaned Input", cv2.resize(cleaned_img, (600, 800)))
    cv2.waitKey(2000)

   # 3. Run Detection (Memory-Safe Mode)
    print("Running AI detection...")
    
    results = model.predict(
        cleaned_img, 
        conf=0.15, 
        imgsz=1280,         # <--- Reduced slightly to save memory
        iou=0.5,
        device='cpu',
        retina_masks=False  # <--- CRITICAL FIX: Set to False to stop RAM crash
    )
    # 4. Plot results on the ORIGINAL image (not the B&W one)
    for result in results:
        # We use the masks from the B&W image, but draw them on the Color one
        res_plot = result.plot(img=original_img)
        
        cv2.imwrite("final_heavy_result.jpg", res_plot)
        print(f"Detected {len(result)} lines. Saved to 'final_heavy_result.jpg'")
        
        cv2.imshow("Final Result", cv2.resize(res_plot, (600, 800)))
        cv2.waitKey(0)
        cv2.destroyAllWindows()

if __name__ == "__main__":
    main()