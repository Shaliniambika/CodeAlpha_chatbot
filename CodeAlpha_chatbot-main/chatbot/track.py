import cv2
import numpy as np
from ultralytics import YOLO
from sort import Sort
import time

# ===============================
# 1. Load YOLOv8 Pretrained Model
# ===============================
model = YOLO("yolov8n.pt")   # Nano model (fast & lightweight)

# ===============================
# 2. Initialize SORT Tracker
# ===============================
tracker = Sort(max_age=20, min_hits=3, iou_threshold=0.3)

# ===============================
# 3. Start Video Capture
# ===============================
# 0 = Webcam
# Or replace 0 with "video.mp4" for video file
cap = cv2.VideoCapture(0)

# Optional: Set resolution
cap.set(3, 640)
cap.set(4, 480)

prev_time = 0

while True:
    ret, frame = cap.read()
    if not ret:
        break

    # ===============================
    # 4. Object Detection using YOLO
    # ===============================
    results = model(frame, stream=True)

    detections = []

    for r in results:
        boxes = r.boxes
        for box in boxes:
            x1, y1, x2, y2 = box.xyxy[0]
            x1, y1, x2, y2 = int(x1), int(y1), int(x2), int(y2)

            conf = float(box.conf[0])
            cls = int(box.cls[0])

            # Only consider detections with confidence > 0.5
            if conf > 0.5:
                detections.append([x1, y1, x2, y2, conf])

    detections = np.array(detections)

    # ===============================
    # 5. Apply SORT Tracking
    # ===============================
    if len(detections) > 0:
        tracked_objects = tracker.update(detections)
    else:
        tracked_objects = tracker.update(np.empty((0, 5)))

    # ===============================
    # 6. Draw Bounding Boxes + IDs
    # ===============================
    for obj in tracked_objects:
        x1, y1, x2, y2, track_id = obj
        x1, y1, x2, y2, track_id = int(x1), int(y1), int(x2), int(y2), int(track_id)

        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
        cv2.putText(frame, f"ID: {track_id}",
                    (x1, y1 - 10),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6, (0, 255, 0), 2)

    # ===============================
    # 7. Calculate FPS
    # ===============================
    curr_time = time.time()
    fps = 1 / (curr_time - prev_time)
    prev_time = curr_time

    cv2.putText(frame, f"FPS: {int(fps)}",
                (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX,
                1, (0, 0, 255), 2)

    # ===============================
    # 8. Show Output
    # ===============================
    cv2.imshow("Object Detection and Tracking", frame)

    # Press ESC to exit
    if cv2.waitKey(1) & 0xFF == 27:
        break

cap.release()
cv2.destroyAllWindows()
