from ultralytics import YOLO


model = YOLO("yolov8s.pt")
model.train(
    data=r"C:\Users\Kaan\Desktop\wood_detection\data.yaml",
    epochs=50,
    imgsz=224,
    batch=16,
    name="wood_model"
)


model_best = YOLO(r"runs/detect/wood_model/weights/best.pt")
model_best.val(
    data=r"C:\Users\Kaan\Desktop\wood_detection\data.yaml",
    split="val"
)