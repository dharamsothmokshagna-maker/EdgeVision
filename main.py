
import cv2
import time

camera = cv2.VideoCapture(0)

if not camera.isOpened():
    print("Error: Cannot open webcam")
    exit()

previous_time = 0

print("EdgeVision started!")
print("Press S to save a frame.")
print("Press Q to quit.")

while True:

    success, frame = camera.read()

    if not success:
        print("Cannot read camera frame")
        break

    # Calculate FPS
    current_time = time.time()
    fps = 1 / (current_time - previous_time) if previous_time else 0
    previous_time = current_time

    # Display FPS on video
    cv2.putText(
        frame,
        f"FPS: {int(fps)}",
        (20, 40),
        cv2.FONT_HERSHEY_SIMPLEX,
        1,
        (0, 255, 0),
        2
    )

    cv2.imshow("EdgeVision - Live Vision", frame)

    key = cv2.waitKey(1) & 0xFF

    if key == ord('s'):
        cv2.imwrite("outputs/captured_frame.jpg", frame)
        print("Frame saved!")

    elif key == ord('q'):
        break

camera.release()
cv2.destroyAllWindows()
