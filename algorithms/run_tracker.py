from ultralytics import YOLO
from custom_tracker import CustomSORT
from pathlib import Path
import numpy as np
import cv2
import time

model = YOLO("yolo26n.pt")


tracker = CustomSORT(
    max_age=30,
    min_hits=3,
    iou_threshold=0.3
)

video_path = "datasets/visdrone_video.mp4"

output_dir = Path("outputs")
output_dir.mkdir(exist_ok=True)

cap = cv2.VideoCapture(video_path)

if not cap.isOpened():
    raise RuntimeError("Cannot open video")

W = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
H = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
fps = cap.get(cv2.CAP_PROP_FPS)

if fps <= 0:
    cap.release()
    raise RuntimeError("Invalid video FPS")

writer = cv2.VideoWriter(
    str(output_dir / "custom_sort_960.mp4"),
    cv2.VideoWriter_fourcc(*"mp4v"),
    fps,
    (W, H)
)

if not writer.isOpened():
    cap.release()
    writer.release()
    raise RuntimeError("Cannot create output video")

frame_count = 0

start = time.perf_counter()

try:

    while True:

        ret, frame = cap.read()

        if not ret:
            break

        # Object Detection

        result = model.predict(frame, imgsz=960, conf=0.15, classes=[0, 1, 2, 3, 5, 7], device=0, verbose=False)[0]

        boxes = result.boxes.xyxy.cpu().numpy()
        scores = result.boxes.conf.cpu().numpy()
        classes = result.boxes.cls.cpu().numpy()

        detections = np.column_stack(
            (boxes, scores, classes)
        )

        # Custom Tracking

        tracks = tracker.update(detections)

        # Draw bounding boxes and IDs

        for track in tracks:

            x1, y1, x2, y2 = map(int, track["box"])

            track_id = track["track_id"]
            cls_id = track["class_id"]
            confidence = track["confidence"]

            label = (
                f"{model.names[cls_id]} "
                f"ID:{track_id} {confidence:.2f}"
            )

            cv2.rectangle(
                frame, (x1, y1), (x2, y2),
                (0, 255, 0), 2
            )

            cv2.putText(
                frame, label,
                (x1, max(15, y1 - 5)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5, (0, 255, 0), 2
            )

        writer.write(frame)

        frame_count += 1

        print("Frame:", frame_count,
              "Detections:", len(detections),
              "Tracks:", len(tracks))

finally:

    cap.release()
    writer.release()

end = time.perf_counter()

total_time = end - start

print("Total Frames:", frame_count)
print("Processing Time:", total_time, "seconds")
print("Processing FPS:", frame_count / total_time)
print("Video saved successfully")