
from ultralytics import YOLO

# Load the lightweight YOLO11 Nano model
model = YOLO("yolo11n.pt")

print("YOLO model loaded successfully!")

# Start webcam object detection
model.predict(
    source=0,
    show=True,
    conf=0.4,
    imgsz=416,
    device="cpu"
)
