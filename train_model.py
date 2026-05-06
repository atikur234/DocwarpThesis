from ultralytics import YOLO

def main():
    model = YOLO(r"runs\segment\thesis_model_FINAL2\weights\best.pt")

    results = model.train(
        data=r"D:\DocDewarp_Thesis\Wrinkle Remove.v4i.yolov8\data.yaml", 
        epochs=50, 
        imgsz=1024, 
        batch=4,    
        device="0",
        workers=0,  # <--- THE FIX: Stops Windows from duplicating RAM usage
        project="runs/segment",
        name="aj1_model_V2" 
    )

if __name__ == '__main__':
    main()