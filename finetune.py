from ultralytics import YOLO
import os

# 1. Exact path to your new Roboflow dataset
DATASET_DIR = r"D:\DocDewarp_Thesis\Wrinkle Remove.v1i.yolov8"

# 2. Config telling YOLO to use the 'train' folder for everything
yaml_content = f"""
path: {DATASET_DIR} 
train: train/images
val: train/images  # <--- FIX: Pointed to the train folder
names:
  0: text_line
"""

def main():
    print("🎓 Step 4: Fine-Tuning on Real Warped Documents...")
    
    # Save the config file
    with open("real_data.yaml", "w") as f:
        f.write(yaml_content)
    
    # 3. LOAD YOUR 11.5-HOUR FOUNDATION MODEL
    print("Loading overnight model (v22)...")
    model = YOLO("runs/segment/thesis_model_v22/weights/best.pt") 
    
    # 4. Train for 50 epochs on the 25 real images
    # Notice: device="0" is set so it uses your RTX 5050!
    results = model.train(
        data="real_data.yaml",
        epochs=50,       
        imgsz=640,
        batch=4,        
        workers=0,      
        name="thesis_model_FINAL", 
        device="0",     
        amp=False       
    )
    
    print("\n[SUCCESS] Fine-Tuning Complete!")

if __name__ == "__main__":
    main()