import time
from collections import Counter, defaultdict, deque

import argparse
import sys
from pathlib import Path

import cv2
from ultralytics import YOLO

import csv

import yaml

#------------+++
import cProfile
import pstats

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
parser.add_argument("--min-frames", type=int, default=10)
parser.add_argument("--roi", type=int, nargs=4, metavar=("X1", "Y1", "X2", "Y2"))
parser.add_argument("--line", type=int, nargs=4, metavar=("X1", "Y1", "X2", "Y2"))
# نقرأ الإعدادات من ملف الكونفق
with open(Path(__file__).parent / "configs" / "default.yaml", encoding="utf-8") as f:
    parser.set_defaults(**yaml.safe_load(f))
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

# نتأكد إن المنطقة جوا حدود الصورة
if args.roi:
    rx1, ry1, rx2, ry2 = args.roi
    if not (0 <= rx1 < rx2 <= W and 0 <= ry1 < ry2 <= H):
        sys.exit(f"ROI must be inside {W} x {H}")
    if fps <= 0:
        sys.exit("Invalid video FPS")

# نتأكد إن الخط جوا حدود الصورة
if args.line:
    line_a, line_b = tuple(args.line[:2]), tuple(args.line[2:])
    for x, y in (line_a, line_b):
        if not (0 <= x <= W and 0 <= y <= H):
            sys.exit(f"Line must be inside {W} x {H}")
    if line_a == line_b:
        sys.exit("Line points must be different")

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
seen = defaultdict(int)   # كم صورة ظهر فيها كل ID
counted = {}              # الـ IDs اللي انعدت
dwell = defaultdict(int)  # كم صورة ضل كل ID جوا المنطقة
last_foot = {}            # آخر موقع لقدمين كل ID
crossed = {}              # الـ IDs اللي قطعت الخط، واتجاه كل واحد
events = []               # دفتر الأحداث
inside_roi = set()        # مين جوا المنطقة هسا

def wait_for_key(keys):
    # ننتظر لحد ما المستخدم يكبس زر من المطلوبين
    while True:
        key = cv2.waitKey(100) & 0xFF
        if key in [ord(k) for k in keys]:
            return chr(key)
        
def side(a, b, p):
    # على أي جهة من الخط a-b موجودة النقطة p (موجب أو سالب)
    return (b[0] - a[0]) * (p[1] - a[1]) - (b[1] - a[1]) * (p[0] - a[0])

def log_event(event, track_id, name, detail=""):
    time_s = round((frame_count - 1) / fps, 2) if fps > 0 else ""
    events.append([frame_count, time_s, event, track_id, name, detail])


def get_direction(points):
    # لسا ما عنا نقاط كافية
    if len(points) < 10:
        return ""

    dx = points[-1][0] - points[0][0]   # كم تحرك يمين أو يسار
    dy = points[-1][1] - points[0][1]   # كم تحرك فوق أو تحت

    if abs(dx) < 15 and abs(dy) < 15:
        return "still"
    if abs(dx) > abs(dy):
        return "right" if dx > 0 else "left"
    return "down" if dy > 0 else "up"

#------------+++
profiler = cProfile.Profile()
profiler.enable()      # ابدأ القياس
#------------+++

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
            # classes=[0, 1, 2, 3, 5, 7],
            classes=[0, 1, 2, 3, 4, 5, 8, 9] if "visdrone" in args.model.lower() else [0, 1, 2, 3, 5, 7],
            verbose=False
        )[0]

        latency = (time.perf_counter() - loop_start) * 1000
        frame_count += 1

#######  
        if frame_count == 1:
            first_done = time.perf_counter()
#######

        if result.boxes.id is not None:
            for box in result.boxes:
                x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
                track_id = int(box.id.item())
                name = model.names[int(box.cls.item())]
                confidence = box.conf.item()
                seen[track_id] += 1
                if seen[track_id] >= args.min_frames and track_id not in counted:
                    counted[track_id] = name

                    log_event("counted", track_id, name)

                csv_writer.writerow([frame_count, track_id, name,
                                     round(confidence, 3), x1, y1, x2, y2])
                #تجهيز النص الذي سيظهر على الجسم
                label = f"{name} ID:{track_id} {confidence:.2f}"

                cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
                cv2.putText(frame, label, (x1, max(15, y1 - 5)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)

                # المسار trajectory
                history[track_id].append(((x1 + x2) // 2, (y1 + y2) // 2))
                points = list(history[track_id])
                for p1, p2 in zip(points, points[1:]):
                    cv2.line(frame, p1, p2, (0, 255, 255), 2)
                    
                # الاتجاه تحت الصندوق
                direction = get_direction(points)
                cv2.putText(frame, direction, (x1, y2 + 15),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 0), 2)

                                # قطع الخط
                if args.line:
                    foot = ((x1 + x2) // 2, y2)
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
                if args.roi:
                    foot_x = (x1 + x2) // 2
                    foot_y = y2
                    if rx1 <= foot_x <= rx2 and ry1 <= foot_y <= ry2:
                        dwell[track_id] += 1

                        if track_id not in inside_roi:
                            inside_roi.add(track_id)
                            log_event("roi_enter", track_id, name)
                        
                        seconds = dwell[track_id] / fps
                        cv2.putText(frame, f"{seconds:.1f}s", (x1, y2 + 32),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 0, 255), 2)
                    elif track_id in inside_roi:
                        inside_roi.remove(track_id)
                        log_event("roi_exit", track_id, name, f"{dwell[track_id] / fps:.1f}s")


        # السرعة
        if times:
            speed = len(times) / sum(times)
            cv2.putText(frame, f"FPS: {speed:.1f}  Latency: {latency:.1f} ms",
                        (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
            print(f"Frame: {frame_count}  FPS: {speed:.1f}  Latency: {latency:.1f} ms")


        # نرسم المنطقة
        if args.roi:
            cv2.rectangle(frame, (rx1, ry1), (rx2, ry2), (255, 0, 255), 2)


        # نرسم الخط وعدد اللي قطعوه
        if args.line:
            passed = Counter(d for i, d in crossed.items() if i in counted)
            cv2.line(frame, line_a, line_b, (0, 165, 255), 3)
            cv2.putText(frame, f"In: {passed['in']}  Out: {passed['out']}", (10, 90),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 165, 255), 2)


                # نكتب العدد على الصورة
        text = f"Total: {len(counted)}"
        for class_name, number in Counter(counted.values()).items():
            text += f"  {class_name}: {number}"
        cv2.putText(frame, text, (10, 60),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
        
        if writer is not None:
            writer.write(frame)
####
         # نحفظ آخر صورة للعرض المباشر
        if frame_count % 3 == 0:
            cv2.imwrite(str(output_dir / "live_tmp.jpg"), frame)
            (output_dir / "live_tmp.jpg").replace(output_dir / "live.jpg")
####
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

#########
if frame_count > 1:
    total_time = time.perf_counter() - first_done
    print(f"Processing time: {total_time:.2f} s")
    print(f"Throughput: {(frame_count - 1) / total_time:.2f} FPS")
#########

print("Unique objects:", len(counted))
print("Per class:", dict(Counter(counted.values())))
print("All IDs before filtering:", len(seen))

if args.roi:
    # بس الـ IDs اللي انعدت، عشان نتجاهل الكشف الغلط
    in_roi = {i: n for i, n in dwell.items() if i in counted}
    print("Objects in ROI:", len(in_roi))
    for i, n in sorted(in_roi.items(), key=lambda x: x[1], reverse=True)[:5]:
        print(f"  ID {i}: {n / fps:.1f} s")

if args.line:
    passed = Counter(d for i, d in crossed.items() if i in counted)
    print("Crossed in:", passed["in"], " Crossed out:", passed["out"])

# نحفظ أحداث الـ IDs اللي انعدت بس
events = [e for e in events if e[3] in counted]
with open(output_dir / f"{name_base}_events.csv", "w", newline="") as f:
    event_writer = csv.writer(f)
    event_writer.writerow(["frame", "time_s", "event", "track_id", "class", "detail"])
    event_writer.writerows(events)

print("Events:", dict(Counter(e[2] for e in events)))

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