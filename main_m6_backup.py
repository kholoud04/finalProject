import time
from collections import defaultdict, deque


import argparse
import sys
from pathlib import Path

import cv2
from ultralytics import YOLO

import csv#

parser = argparse.ArgumentParser()
parser.add_argument("--source", required=True)
parser.add_argument("--model", required=True)
parser.add_argument("--tracker", choices=["bytetrack", "botsort"], default="botsort")
parser.add_argument("--conf", type=float, default=0.4)
parser.add_argument("--iou", type=float, default=0.5)
parser.add_argument("--imgsz", type=int, default=640)
parser.add_argument("--output-dir", default="outputs")#
parser.add_argument("--save-video", action="store_true")#
parser.add_argument("--show", action="store_true")##
args = parser.parse_args()

# نتأكد إن الملفات موجودة
if not Path(args.source).is_file():
    sys.exit(f"Video not found: {args.source}")

if not Path(args.model).is_file():
    sys.exit(f"Model not found: {args.model}")

# نتأكد إن القيم منطقية
if not 0 <= args.conf <= 1 or not 0 <= args.iou <= 1:
    sys.exit("conf and iou must be between 0 and 1")

# نفتح الفيديو ونقرأ أول صورة منه
cap = cv2.VideoCapture(args.source)
ret, frame = cap.read()

if not ret:
    sys.exit("Cannot read video")

W = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
H = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
fps = cap.get(cv2.CAP_PROP_FPS)

print("Size:", W, "x", H)
print("FPS:", fps)

# نحمّل الموديل
model = YOLO(args.model, task="detect")


#
# مجلد وأسماء ملفات النتائج
output_dir = Path(args.output_dir)
output_dir.mkdir(parents=True, exist_ok=True)
name_base = Path(args.source).stem + "_" + args.tracker

# ملف الفيديو: بنفس حجم و FPS الأصلي
writer = None
if args.save_video:
    if fps <= 0:
        sys.exit("Invalid video FPS")
    writer = cv2.VideoWriter(
        str(output_dir / f"{name_base}.mp4"),
        cv2.VideoWriter_fourcc(*"mp4v"), fps, (W, H)
    )
    if not writer.isOpened():
        sys.exit("Cannot create output video")

# ملف النتائج
csv_file = open(output_dir / f"{name_base}.csv", "w", newline="")
csv_writer = csv.writer(csv_file)
csv_writer.writerow(["frame", "track_id", "class", "confidence",
                     "x1", "y1", "x2", "y2"])
#


frame_count = 0
history = defaultdict(lambda: deque(maxlen=30))  # آخر 30 موقع لكل ID
times = deque(maxlen=30)                         # زمن آخر 30 صورة



def wait_for_key(keys):
    # ننتظر لحد ما المستخدم يكبس زر من المطلوبين
    while True:
        key = cv2.waitKey(100) & 0xFF
        if key in [ord(k) for k in keys]:
            return chr(key)


stop_reason = "finished"

try:
    # شاشة البداية
    if args.show:
        start_screen = frame.copy()
        cv2.putText(start_screen, "S: start   P: pause   Q: quit", (10, 40),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
        cv2.imshow("Tracking", start_screen)
        if wait_for_key("sq") == "q":
            stop_reason = "stopped by user"
            ret = False

    while ret:
        loop_start = time.perf_counter()

        result = model.track(
            frame,
            persist=True,
            tracker=f"{args.tracker}.yaml",
            conf=args.conf,
            iou=args.iou,
            imgsz=args.imgsz,
            classes=[0, 1, 2, 3, 5, 7],
            verbose=False
        )[0]

        latency = (time.perf_counter() - loop_start) * 1000
        frame_count += 1

        if result.boxes.id is not None:
            for box in result.boxes:
                x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
                track_id = int(box.id.item())
                name = model.names[int(box.cls.item())]
                confidence = box.conf.item()

                csv_writer.writerow([frame_count, track_id, name,
                                     round(confidence, 3), x1, y1, x2, y2])

                label = f"{name} ID:{track_id} {confidence:.2f}"

                cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
                cv2.putText(frame, label, (x1, max(15, y1 - 5)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)

                # المسار
                history[track_id].append(((x1 + x2) // 2, (y1 + y2) // 2))
                points = list(history[track_id])
                for p1, p2 in zip(points, points[1:]):
                    cv2.line(frame, p1, p2, (0, 255, 255), 2)

        # السرعة
        if times:
            speed = len(times) / sum(times)
            cv2.putText(frame, f"FPS: {speed:.1f}  Latency: {latency:.1f} ms",
                        (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
            print(f"Frame: {frame_count}  FPS: {speed:.1f}  Latency: {latency:.1f} ms")

        if writer is not None:
            writer.write(frame)

        shown = frame
        ret, frame = cap.read()
        times.append(time.perf_counter() - loop_start)

        # العرض والأزرار
        if args.show:
            cv2.imshow("Tracking", shown)
            key = cv2.waitKey(1) & 0xFF
            if key == ord("p"):
                key = ord(wait_for_key("pq"))
            if key == ord("q"):
                stop_reason = "stopped by user"
                break

except KeyboardInterrupt:
    stop_reason = "stopped by Ctrl+C"

finally:
    # هذا الجزء بشتغل دايمًا، مهما كان سبب التوقف
    cap.release()
    csv_file.close()
    if writer is not None:
        writer.release()
    if args.show:
        cv2.destroyAllWindows()

print("Status:", stop_reason)
print("Total frames:", frame_count)


