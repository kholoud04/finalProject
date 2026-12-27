import argparse
import csv
import sys
import threading
import time
from collections import Counter, defaultdict, deque
from pathlib import Path
from queue import Empty, Full, Queue

import cv2
import numpy as np
from ultralytics import YOLO

import yaml

#------------+++
import cProfile
import pstats


# ---------- 1. الإعدادات ----------
parser = argparse.ArgumentParser()
parser.add_argument("--source", required=True)
parser.add_argument("--model", required=True)
parser.add_argument("--tracker", choices=["bytetrack", "botsort"], default="botsort")
parser.add_argument("--conf", type=float, default=0.4)
parser.add_argument("--iou", type=float, default=0.5)
parser.add_argument("--imgsz", type=int, default=640)
parser.add_argument("--output-dir", default="outputs/threaded")
parser.add_argument("--save-video", action="store_true")
parser.add_argument("--min-frames", type=int, default=10)
parser.add_argument("--roi", type=int, nargs=4)
parser.add_argument("--line", type=int, nargs=4)
parser.add_argument("--queue-size", type=int, default=8)
# نقرأ الإعدادات من ملف الكونفق
with open(Path(__file__).parent / "configs" / "default.yaml", encoding="utf-8") as f:
    parser.set_defaults(**yaml.safe_load(f))
args = parser.parse_args()

if not Path(args.source).is_file():
    sys.exit(f"Video not found: {args.source}")
if not Path(args.model).is_file():
    sys.exit(f"Model not found: {args.model}")
if not 0 <= args.conf <= 1 or not 0 <= args.iou <= 1:
    sys.exit("conf and iou must be between 0 and 1")
if args.queue_size < 1:
    sys.exit("queue-size must be at least 1")

cap = cv2.VideoCapture(args.source)
W = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
H = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
fps = cap.get(cv2.CAP_PROP_FPS)
if not cap.isOpened() or fps <= 0:
    sys.exit("Cannot read video")

if args.roi:
    rx1, ry1, rx2, ry2 = args.roi
    if not (0 <= rx1 < rx2 <= W and 0 <= ry1 < ry2 <= H):
        sys.exit(f"ROI must be inside {W} x {H}")
if args.line:
    line_a, line_b = tuple(args.line[:2]), tuple(args.line[2:])
    for x, y in (line_a, line_b):
        if not (0 <= x <= W and 0 <= y <= H):
            sys.exit(f"Line must be inside {W} x {H}")
    if line_a == line_b:
        sys.exit("Line points must be different")

model = YOLO(args.model, task="detect")

output_dir = Path(args.output_dir)
output_dir.mkdir(parents=True, exist_ok=True)
name_base = Path(args.source).stem + "_" + args.tracker

video = None
if args.save_video:
    video = cv2.VideoWriter(str(output_dir / f"{name_base}.mp4"),
                            cv2.VideoWriter_fourcc(*"mp4v"), fps, (W, H))
    if not video.isOpened():
        sys.exit("Cannot create output video")

# ---------- 2. الطوابير ----------
read_q = Queue(maxsize=args.queue_size)    # من القراءة للكشف
write_q = Queue(maxsize=args.queue_size)   # من الكشف للحفظ
stop = threading.Event()                   # إشارة: وقفوا كلكم
errors = []                                # أي خطأ صار بأي thread
total_latencies = []                       # من قراءة الفريم لحد حفظه


def put(q, item):
    # إذا الطابور مليان بنستنى، وما بنحذف ولا فريم
    while not stop.is_set():
        try:
            q.put(item, timeout=0.1)
            return True
        except Full:
            pass
    return False


def get(q):
    # إذا الطابور فاضي بنستنى. None يعني خلصنا
    while not stop.is_set():
        try:
            return q.get(timeout=0.1)
        except Empty:
            pass
    return None

#thread 1 +++++++++++ 	قراءة الفريمات وإرسالها للطابور
# ---------- 3. Thread القراءة ----------
def reader():
    try:
        while True:
            read_time = time.perf_counter()
            ret, frame = cap.read()
            if not ret or not put(read_q, (frame, read_time)):
                break
        put(read_q, None)                  # خلص الفيديو
    except Exception as e:
        errors.append(e)
        stop.set()
#++++++++

#thread 3 ++++++++++++++++++    	الرسم، حفظ الفيديو، حفظ CSV وصور العرض المباشر
# ---------- 4. Thread الرسم والحفظ ----------
def writer():
    try:
        with open(output_dir / f"{name_base}.csv", "w", newline="") as f:
            csv_writer = csv.writer(f)
            csv_writer.writerow(["frame", "track_id", "class", "confidence",
                                 "x1", "y1", "x2", "y2"])
            while True:
                item = write_q.get()
                if item is None:
                    break
                number, frame, read_time, objects, texts = item

                for track_id, name, conf, box, points, direction, seconds in objects:
                    x1, y1, x2, y2 = box
                    csv_writer.writerow([number, track_id, name, round(conf, 3), *box])
                    cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
                    write_text(frame, f"{name} ID:{track_id} {conf:.2f}",
                               (x1, max(15, y1 - 5)), (0, 255, 0))
                    for p1, p2 in zip(points, points[1:]):
                        cv2.line(frame, p1, p2, (0, 255, 255), 2)
                    write_text(frame, direction, (x1, y2 + 15), (255, 255, 0))
                    write_text(frame, seconds, (x1, y2 + 32), (255, 0, 255))

                if args.roi:
                    cv2.rectangle(frame, (rx1, ry1), (rx2, ry2), (255, 0, 255), 2)
                if args.line:
                    cv2.line(frame, line_a, line_b, (0, 165, 255), 3)
                for i, text in enumerate(texts):
                    write_text(frame, text, (10, 30 + 30 * i), (0, 0, 255), 0.8)

                if video is not None:
                    video.write(frame)
                if number % 3 == 0:        # صورة العرض المباشر، زي main.py
                    cv2.imwrite(str(output_dir / "live_tmp.jpg"), frame)
                    (output_dir / "live_tmp.jpg").replace(output_dir / "live.jpg")
                total_latencies.append((time.perf_counter() - read_time) * 1000)
    except Exception as e:
        errors.append(e)
        stop.set()
    finally:
        if video is not None:
            video.release()
#++++++++++++++++

def write_text(frame, text, position, color, size=0.5):
    cv2.putText(frame, text, position, cv2.FONT_HERSHEY_SIMPLEX, size, color, 2)


# ---------- 5. الحسابات (نفس main.py) ----------
frame_count = 0
history = defaultdict(lambda: deque(maxlen=30))
seen = defaultdict(int)
counted = {}
dwell = defaultdict(int)
last_foot = {}
crossed = {}
events = []
inside_roi = set()


def side(a, b, p):
    return (b[0] - a[0]) * (p[1] - a[1]) - (b[1] - a[1]) * (p[0] - a[0])


def log_event(event, track_id, name, detail=""):
    events.append([frame_count, round((frame_count - 1) / fps, 2),
                   event, track_id, name, detail])


def get_direction(points):
    if len(points) < 10:
        return ""
    dx = points[-1][0] - points[0][0]
    dy = points[-1][1] - points[0][1]
    if abs(dx) < 15 and abs(dy) < 15:
        return "still"
    if abs(dx) > abs(dy):
        return "right" if dx > 0 else "left"
    return "down" if dy > 0 else "up"


def analyze(box):
    # بنحسب كل إشي عن شخص واحد، وبنرجّع اللي لازم ينرسم
    x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
    track_id = int(box.id.item())
    name = model.names[int(box.cls.item())]
    foot = ((x1 + x2) // 2, y2)

    # العد
    seen[track_id] += 1
    if seen[track_id] >= args.min_frames and track_id not in counted:
        counted[track_id] = name
        log_event("counted", track_id, name)

    # المسار
    history[track_id].append(((x1 + x2) // 2, (y1 + y2) // 2))
    points = list(history[track_id])

    # قطع الخط
    if args.line:
        now = side(line_a, line_b, foot)
        if now != 0:
            prev = last_foot.get(track_id)
            if prev is not None and track_id not in crossed:
                changed_side = side(line_a, line_b, prev) * now < 0
                within_line = side(prev, foot, line_a) * side(prev, foot, line_b) <= 0
                if changed_side and within_line:
                    crossed[track_id] = "in" if now > 0 else "out"
                    log_event("line_cross", track_id, name, crossed[track_id])
            last_foot[track_id] = foot

    # وقت البقاء جوا المنطقة
    seconds = ""
    if args.roi:
        if rx1 <= foot[0] <= rx2 and ry1 <= foot[1] <= ry2:
            dwell[track_id] += 1
            if track_id not in inside_roi:
                inside_roi.add(track_id)
                log_event("roi_enter", track_id, name)
            seconds = f"{dwell[track_id] / fps:.1f}s"
        elif track_id in inside_roi:
            inside_roi.remove(track_id)
            log_event("roi_exit", track_id, name, f"{dwell[track_id] / fps:.1f}s")

    return (track_id, name, box.conf.item(), (x1, y1, x2, y2),
            points, get_direction(points), seconds)


# ---------- 6. التشغيل: الكشف والتتبع بالـ thread الرئيسي ----------

#------------+++
profiler = cProfile.Profile()
profiler.enable()      # ابدأ القياس
#------------+++

stop_reason = "finished"
latencies = []
times = deque(maxlen=30)
reader_thread = threading.Thread(target=reader)
writer_thread = threading.Thread(target=writer)

# أول تشغيل للموديل بطيء، فبنشغّله على صورة سودا قبل ما نبدأ القياس
model.predict(np.zeros((H, W, 3), np.uint8), imgsz=args.imgsz, verbose=False)
start = last = time.perf_counter()

try:
    reader_thread.start()
    writer_thread.start()
#thread 2 +++++++     الكشف، التتبع، التحليل، العد، الاتجاهات وحساب الأداء
    while True:
        item = get(read_q)
        if item is None:
            break
        frame, read_time = item

        t = time.perf_counter()
        result = model.track(frame, persist=True, tracker=f"{args.tracker}.yaml",
                             conf=args.conf, iou=args.iou, imgsz=args.imgsz,
                             classes=[0, 1, 2, 3, 5, 7], verbose=False)[0]
        latency = (time.perf_counter() - t) * 1000
        latencies.append(latency)
        frame_count += 1

        objects = []
        if result.boxes.id is not None:
            objects = [analyze(box) for box in result.boxes]

        now = time.perf_counter()
        times.append(now - last)
        last = now
        speed = len(times) / sum(times)
        print(f"Frame: {frame_count}  FPS: {speed:.1f}  Latency: {latency:.1f} ms")

        total = f"Total: {len(counted)}"
        for class_name, n in Counter(counted.values()).items():
            total += f"  {class_name}: {n}"
        texts = [f"FPS: {speed:.1f}  Latency: {latency:.1f} ms", total]
        if args.line:
            passed = Counter(d for i, d in crossed.items() if i in counted)
            texts.append(f"In: {passed['in']}  Out: {passed['out']}")

        if not put(write_q, (frame_count, frame, read_time, objects, texts)):
            break
#++++++++++++
except KeyboardInterrupt:
    stop_reason = "stopped by Ctrl+C"
except Exception as e:
    errors.append(e)
finally:
    # ---------- 7. الإغلاق المرتب ----------
    stop.set()                             # القارئ بوقف
    if reader_thread.is_alive():
        reader_thread.join()
    while writer_thread.is_alive():        # الحفظ بخلص اللي بالطابور وبعدها بوقف
        try:
            write_q.put(None, timeout=0.1)
            break
        except Full:
            pass
    if writer_thread.is_alive():
        writer_thread.join()
    cap.release()

total_time = time.perf_counter() - start
if errors:
    stop_reason = f"failed: {errors[0]}"

# ---------- 8. الملخص ----------
print("Status:", stop_reason)
print("Total frames:", frame_count)
print("Unique objects:", len(counted))
print("Per class:", dict(Counter(counted.values())))
print("All IDs before filtering:", len(seen))
if args.roi:
    print("Objects in ROI:", len([i for i in dwell if i in counted]))
if args.line:
    passed = Counter(d for i, d in crossed.items() if i in counted)
    print("Crossed in:", passed["in"], " Crossed out:", passed["out"])
if total_latencies:
    print(f"Processing time: {total_time:.2f} s")
    print(f"Throughput: {frame_count / total_time:.2f} FPS")
    print(f"Mean latency (detection + tracking): {sum(latencies) / len(latencies):.1f} ms")
    print(f"Mean latency (read to saved): {sum(total_latencies) / len(total_latencies):.1f} ms")

events = [e for e in events if e[3] in counted]
with open(output_dir / f"{name_base}_events.csv", "w", newline="") as f:
    event_writer = csv.writer(f)
    event_writer.writerow(["frame", "time_s", "event", "track_id", "class", "detail"])
    event_writer.writerows(events)
print("Events:", dict(Counter(e[2] for e in events)))

if errors:
    sys.exit(1)

#---------++++
profiler.disable()     # وقّف القياس
stats = pstats.Stats(profiler)
total = stats.total_tt

# كل خطوة والدوال اللي بتنتمي إلها
steps = {
    "Saving results": ["imwrite", "VideoWriter"],
    "AI detection": ["run_with_iobinding", "InferenceSession"],
    "Tracking": ["goodFeaturesToTrack", "calcOpticalFlowPyrLK"],
    "Reading video": ["VideoCapture"],
    "Drawing": ["<rectangle>", "<putText>", "<line>"],
}
step_times = {}
for step, words in steps.items():
    step_times[step] = sum(v[2] for k, v in stats.stats.items()
                           if any(w in k[2] for w in words))

slowest = max(step_times, key=step_times.get)
step_times["Other (startup + small tasks)"] = total - sum(step_times.values())

report = f"Performance report: {name_base}\nTotal time: {total:.0f} seconds\n\n"
for step, sec in step_times.items():
    report += f"{step:<30}{sec:6.1f} s {sec / total * 100:5.0f}%\n"
report += f"\nSlowest step: {slowest}\n"

print(report)
(output_dir / f"{name_base}_profile.txt").write_text(report)