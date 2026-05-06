from ultralytics import YOLO

def main():
    print("🔍 Loading your Fine-Tuned Thesis Model (FINAL2)...")
    
    # 1. Load your NEW best weights from FINAL2
    model_path = r"runs/segment/runs/segment/aj1_model_V26/weights/best.pt"
    model = YOLO(model_path) 
    
    # 2. Point this to ONE of your warped scanned images
    # ---> FIX THIS PATH: Put the exact name of an actual image file here <---
    image_path = r"C:\Users\rambo\OneDrive\Pictures\Screenshots\Screenshot 2026-01-28 190717.png" 
    
    print(f"📸 Testing on image: {image_path}")
    
    # 3. Run the prediction
    # save=True tells YOLO to draw the shapes and save the result as a new picture
    # conf=0.25 means it will only show lines it is at least 25% confident about
    results = model.predict(source=image_path, save=True, conf=0.30, device="cpu")
    
    print("\n✅ Test Complete!")
    print("Look at the terminal output right above this line to see exactly where your new image was saved (it is usually inside 'runs/segment/predict').")

if __name__ == "__main__":
    main()