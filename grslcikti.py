from ultralytics import YOLO
import cv2
import os


model = YOLO(r"C:\Users\Kaan\Desktop\runs\detect\wood_model\weights\best.pt")


test_images = [
    r"C:\Users\Kaan\Desktop\wood_detection\test\images"  
]


results = model.predict(
    source=test_images[0],
    save=True,
    save_txt=True,
    conf=0.5,
    name="wood_predictions"
)
