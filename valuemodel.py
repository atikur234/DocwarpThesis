from ultralytics import YOLO
import cv2
import os

# ================= CONFIGURATION =================
MODEL_PATH = "runs/segment/thesis_model_v1/weights/best.pt" 
TEST_IMAGE = r"D:\DocDewarp_Thesis\input_docs\tobacco800\adh36e00-page2_2.png"
# =================================================

def main():
    print(f"Loading model from: {MODEL_PATH}")
    model = YOLO(MODEL_PATH)

    print(f"Running detection (High Res Mode)...")
    
    # --- KEY CHANGES ARE HERE ---
    # conf=0.10  -> Show anything with >10% confidence (Fixes missing lines)
    # imgsz=1280 -> Look at the image in HD (Fixes blurry small text)
    # iou=0.3    -> Helps separate lines that are close together
    results = model.predict(
        TEST_IMAGE, 
        conf=0.10, 
        imgsz=1280, 
        iou=0.3, 
        device='cpu', 
        save=True
    )

    # Show results
    for result in results:
        print(f"\n[SUCCESS] Detected {len(result.masks) if result.masks else 0} text lines!")
        
        im_array = result.plot()  # Draw masks
        
        # Save slightly bigger so you can see it
        cv2.imwrite("final_result_highres.jpg", im_array)
        
        # Resize for display on screen (otherwise it's too big)
        display_img = cv2.resize(im_array, (800, 1000))
        cv2.imshow("YOLOv8 Thesis Detection", display_img)
        cv2.waitKey(0) 
        cv2.destroyAllWindows()

if __name__ == "__main__":
    main()