
from ultralytics import YOLO

# Load YOLO model
model = YOLO("yolo11n.pt")

print("Starting object tracking...")

# Track objects using ByteTrack
model.track(
    source=0,
    tracker="bytetrack.yaml",
    show=True,
    conf=0.4,
    imgsz=416,
    device="cpu",
    persist=True
)
