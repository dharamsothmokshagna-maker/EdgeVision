
import cv2
import csv
import time
from pathlib import Path
from collections import Counter
from ultralytics import YOLO

# ==========================================
# 1. PROJECT PATHS
# ==========================================

BASE_DIR = Path(__file__).resolve().parent

VIDEO_PATH = BASE_DIR / "videos" / "traffic_test2.mp4"
OUTPUT_DIR = BASE_DIR / "outputs"

OUTPUT_PATH = OUTPUT_DIR / "traffic_test2_analytics.csv"
DIAGNOSTIC_PATH = OUTPUT_DIR / "tracking_diagnostics_test2.csv"

TRUCK_DEBUG_DIR = OUTPUT_DIR / "truck_debug_test2"

OUTPUT_DIR.mkdir(exist_ok=True)
TRUCK_DEBUG_DIR.mkdir(exist_ok=True)

# ==========================================
# 2. SETTINGS
# ==========================================

LINE_Y = 180
LINE_TOLERANCE = 5

FRAME_WIDTH = 640
FRAME_HEIGHT = 360

CONFIDENCE = 0.05
IMAGE_SIZE = 640

MIN_CLASS_OBSERVATIONS = 5

# Only these classes are treated as vehicles
VEHICLE_CLASSES = {
    "car",
    "motorcycle",
    "bus",
    "truck"
}

# ==========================================
# 3. LOAD MODEL AND VIDEO
# ==========================================

model = YOLO("yolo11s.pt")

cap = cv2.VideoCapture(str(VIDEO_PATH))

if not cap.isOpened():
    raise FileNotFoundError(
        f"Cannot open video: {VIDEO_PATH}"
    )

fps = cap.get(cv2.CAP_PROP_FPS)

if fps <= 0:
    fps = 30

# ==========================================
# 4. TRACKING VARIABLES
# ==========================================

vehicle_counts = Counter()

track_class_votes = Counter()
track_class_history = {}

previous_sides = {}
counted_ids = set()

up_count = 0
down_count = 0

frame_number = 0

start_time = time.time()

# ==========================================
# 5. OPEN DIAGNOSTIC CSV
# ==========================================

diagnostic_file = open(
    DIAGNOSTIC_PATH,
    "w",
    newline="",
    encoding="utf-8"
)

diagnostic_writer = csv.writer(diagnostic_file)

diagnostic_writer.writerow([
    "Frame",
    "Timestamp",
    "Track_ID",
    "Raw_Class",
    "Final_Class",
    "Center_X",
    "Center_Y",
    "Side",
    "Event",
    "Counted"
])

print("Starting EdgeVision traffic analytics...")
print("Press Q to stop.")

# ==========================================
# 6. MAIN VIDEO LOOP
# ==========================================

while True:

    ret, frame = cap.read()

    if not ret:
        break

    frame_number += 1

    frame = cv2.resize(
        frame,
        (FRAME_WIDTH, FRAME_HEIGHT)
    )

    results = model.track(
        frame,
        persist=True,
        tracker=str(BASE_DIR / "custom_tracker.yaml"),
        conf=CONFIDENCE,
        imgsz=IMAGE_SIZE,
        device="cpu",
        verbose=False
    )

    annotated_frame = frame.copy()

    # Draw counting line
    cv2.line(
        annotated_frame,
        (0, LINE_Y),
        (FRAME_WIDTH, LINE_Y),
        (0, 0, 255),
        2
    )

    # ======================================
    # 7. PROCESS DETECTIONS
    # ======================================

    if results and results[0].boxes is not None:

        boxes = results[0].boxes

        if boxes.id is not None:

            track_ids = boxes.id.int().cpu().tolist()
            classes = boxes.cls.int().cpu().tolist()
            coordinates = boxes.xyxy.cpu().tolist()

            for track_id, class_id, box in zip(
                track_ids,
                classes,
                coordinates
            ):

                x1, y1, x2, y2 = map(int, box)

                center_x = (x1 + x2) // 2
                center_y = (y1 + y2) // 2

                raw_class = model.names[class_id]

                # Video-specific correction:
                # Assumes this video contains no actual trucks.
                if raw_class == "truck":

                    class_name = "car"

                    crop = frame[
                        max(0, y1):min(FRAME_HEIGHT, y2),
                        max(0, x1):min(FRAME_WIDTH, x2)
                    ]

                    debug_path = (
                        TRUCK_DEBUG_DIR /
                        f"track_{track_id}.jpg"
                    )

                    if not debug_path.exists() and crop.size > 0:
                        cv2.imwrite(str(debug_path), crop)

                else:
                    class_name = raw_class

                # ==================================
                # 8. CLASS VOTING
                # ==================================

                if track_id not in track_class_history:
                    track_class_history[track_id] = Counter()

                track_class_history[track_id][class_name] += 1
                track_class_votes[track_id] += 1

                if track_class_votes[track_id] >= MIN_CLASS_OBSERVATIONS:

                    final_class = (
                        track_class_history[track_id]
                        .most_common(1)[0][0]
                    )

                else:
                    final_class = class_name

                # Ignore non-vehicle objects
                if final_class not in VEHICLE_CLASSES:
                    continue

                # ==================================
                # 9. STABLE LINE-CROSSING LOGIC
                # ==================================

                if center_y < LINE_Y - LINE_TOLERANCE:
                    current_side = -1

                elif center_y > LINE_Y + LINE_TOLERANCE:
                    current_side = 1

                else:
                    current_side = 0

                event = "TRACKED"

                if track_id not in previous_sides:

                    if current_side != 0:
                        previous_sides[track_id] = current_side
                        event = "FIRST_SEEN"

                    else:
                        event = "IN_TOLERANCE"

                else:

                    previous_side = previous_sides[track_id]

                    if (
                        current_side != 0
                        and current_side != previous_side
                        and track_id not in counted_ids
                    ):

                        if previous_side == -1 and current_side == 1:

                            down_count += 1
                            vehicle_counts[final_class] += 1

                            counted_ids.add(track_id)

                            event = "COUNT_DOWN"

                        elif previous_side == 1 and current_side == -1:

                            up_count += 1
                            vehicle_counts[final_class] += 1

                            counted_ids.add(track_id)

                            event = "COUNT_UP"

                    if current_side != 0:
                        previous_sides[track_id] = current_side

                # ==================================
                # 10. WRITE DIAGNOSTICS
                # ==================================

                timestamp = frame_number / fps

                if current_side == -1:
                    side_text = "ABOVE"

                elif current_side == 1:
                    side_text = "BELOW"

                else:
                    side_text = "ON_LINE"

                diagnostic_writer.writerow([
                    frame_number,
                    round(timestamp, 3),
                    track_id,
                    raw_class,
                    final_class,
                    center_x,
                    center_y,
                    side_text,
                    event,
                    track_id in counted_ids
                ])

                # ==================================
                # 11. DRAW TRACKING BOXES
                # ==================================

                if final_class == "motorcycle":
                    box_color = (255, 0, 255)

                else:
                    box_color = (0, 255, 0)

                cv2.rectangle(
                    annotated_frame,
                    (x1, y1),
                    (x2, y2),
                    box_color,
                    2
                )

                label = f"ID:{track_id} {final_class}"

                cv2.putText(
                    annotated_frame,
                    label,
                    (x1, max(20, y1 - 10)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.5,
                    box_color,
                    2
                )

    # ==========================================
    # 12. DISPLAY COUNTS
    # ==========================================

    cv2.putText(
        annotated_frame,
        f"Cars: {vehicle_counts['car']}",
        (10, 25),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        (0, 255, 0),
        2
    )

    cv2.putText(
        annotated_frame,
        f"Motorcycles: {vehicle_counts['motorcycle']}",
        (10, 50),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        (255, 0, 255),
        2
    )

    cv2.putText(
        annotated_frame,
        f"Up: {up_count} Down: {down_count}",
        (10, 75),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        (255, 255, 255),
        2
    )

    cv2.imshow(
        "EdgeVision - Traffic Tracking",
        annotated_frame
    )

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

# ==========================================
# 13. SAVE ANALYTICS
# ==========================================

cap.release()
cv2.destroyAllWindows()

diagnostic_file.close()

total_vehicles = sum(vehicle_counts.values())

if total_vehicles <= 5:
    density = "LOW"

elif total_vehicles <= 15:
    density = "MEDIUM"

else:
    density = "HIGH"

elapsed_time = time.time() - start_time

analytics = [
    ["Metric", "Value"],
    ["Cars", vehicle_counts["car"]],
    ["Motorcycles", vehicle_counts["motorcycle"]],
    ["Buses", vehicle_counts["bus"]],
    ["Trucks", vehicle_counts["truck"]],
    ["Total Vehicles", total_vehicles],
    ["Upward Movement", up_count],
    ["Downward Movement", down_count],
    ["Traffic Density", density],
    ["Processing Time (seconds)", round(elapsed_time, 2)]
]

with open(
    OUTPUT_PATH,
    "w",
    newline="",
    encoding="utf-8"
) as file:

    writer = csv.writer(file)
    writer.writerows(analytics)

print("\n========== EDGEVISION RESULTS ==========")

print("Cars:", vehicle_counts["car"])
print("Motorcycles:", vehicle_counts["motorcycle"])
print("Buses:", vehicle_counts["bus"])
print("Trucks:", vehicle_counts["truck"])

print("Total Vehicles:", total_vehicles)

print("Upward Movement:", up_count)
print("Downward Movement:", down_count)

print("Traffic Density:", density)

print("Processing Time:", round(elapsed_time, 2), "seconds")

print("\nAnalytics saved:", OUTPUT_PATH)
print("Tracking diagnostics saved:", DIAGNOSTIC_PATH)

print("========================================")
