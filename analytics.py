
import cv2
import time
from ultralytics import YOLO

# Load YOLO model
model = YOLO("yolo11n.pt")

# Open webcam
camera = cv2.VideoCapture(0)

if not camera.isOpened():
    print("Cannot open webcam")
    exit()

# Store unique tracking IDs for each class
tracked_objects = {}

previous_time = time.time()

print("EdgeVision Analytics Started!")
print("Press Q to quit.")

while True:

    success, frame = camera.read()

    if not success:
        break

    # Run YOLO tracking
    results = model.track(
        frame,
        persist=True,
        tracker="bytetrack.yaml",
        conf=0.4,
        imgsz=416,
        device="cpu",
        verbose=False
    )

    result = results[0]

    # Process tracked objects
    if result.boxes is not None and result.boxes.id is not None:

        ids = result.boxes.id.cpu().tolist()
        classes = result.boxes.cls.cpu().tolist()

        for track_id, class_id in zip(ids, classes):

            class_name = model.names[int(class_id)]

            if class_name not in tracked_objects:
                tracked_objects[class_name] = set()

            tracked_objects[class_name].add(int(track_id))

    # Draw detection boxes
    annotated_frame = result.plot()

    # Calculate FPS
    current_time = time.time()
    fps = 1 / (current_time - previous_time)
    previous_time = current_time

    cv2.putText(
        annotated_frame,
        f"FPS: {fps:.1f}",
        (20, 35),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (0, 255, 0),
        2
    )

    # Display unique object counts
    y_position = 70

    total_objects = sum(
        len(ids) for ids in tracked_objects.values()
    )

    cv2.putText(
        annotated_frame,
        f"Unique objects: {total_objects}",
        (20, y_position),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (0, 255, 255),
        2
    )

    y_position += 35

    for class_name, ids in tracked_objects.items():

        text = f"{class_name}: {len(ids)}"

        cv2.putText(
            annotated_frame,
            text,
            (20, y_position),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (255, 255, 0),
            2
        )

        y_position += 30

    cv2.imshow("EdgeVision Analytics", annotated_frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

camera.release()
cv2.destroyAllWindows()

print("\nFinal unique object counts:")

for class_name, ids in tracked_objects.items():
    print(f"{class_name}: {len(ids)}")
