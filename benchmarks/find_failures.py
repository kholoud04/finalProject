# Module 10: بنقارن نتائج الموديل مع الإجابات الصحيحة، وبنحفظ الأخطاء
#
# قبل التحسين:  python benchmarks/find_failures.py --imgsz 640
# بعد التحسين:  python benchmarks/find_failures.py --imgsz 960

import argparse
import csv
import random
import time
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment
from ultralytics import YOLO

# ---------- 1. الإعدادات ----------
parser = argparse.ArgumentParser()
parser.add_argument("--imgsz", type=int, default=640)
parser.add_argument("--model", default="yolo26n.pt")
parser.add_argument("--conf", type=float, default=0.15)
parser.add_argument("--iou", type=float, default=0.5)
parser.add_argument("--max-frames", type=int, default=100)  # من كل فيديو
parser.add_argument("--per-type", type=int, default=3)      # صور من كل نوع لكل فيديو
parser.add_argument("--output-dir")
args = parser.parse_args()

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "datasets/VisDrone2019-MOT-val/VisDrone2019-MOT-val"
OUT = Path(args.output_dir or ROOT / f"outputs/failures_{args.imgsz}")
(OUT / "images").mkdir(parents=True, exist_ok=True)

# أصناف VisDrone -> أصناف YOLO
CLASS_MAP = {1: 0, 2: 0, 3: 1, 4: 2, 5: 2, 6: 7, 9: 5, 10: 3}
NAMES = {0: "person", 1: "bicycle", 2: "car", 3: "motorcycle", 5: "bus", 7: "truck"}


# ---------- 2. دوال مساعدة ----------
#حساب التداخل
def overlap(a, b, over_b=False):
    # IoU بين كل صندوق في a وكل صندوق في b (الصناديق x1, y1, x2, y2)
    # over_b=True: كم نسبة من الصندوق b موجودة جوا a
    left = np.maximum(a[:, None, :2], b[None, :, :2])
    right = np.minimum(a[:, None, 2:4], b[None, :, 2:4])
    inter = np.maximum(right - left, 0).prod(axis=2)
    area_a = (a[:, 2:4] - a[:, :2]).prod(axis=1)
    area_b = (b[:, 2:4] - b[:, :2]).prod(axis=1)
    total = area_b[None, :] if over_b else area_a[:, None] + area_b[None, :] - inter
    return inter / np.maximum(total, 1e-9)

#مطابقة الصناديق
def match(scores, minimum):
    # أفضل توزيع: كل جسم حقيقي مع توقع واحد
    scores = np.where(scores >= minimum, scores, 0)
    rows, cols = linear_sum_assignment(-scores)
    return [(g, p) for g, p in zip(rows, cols) if scores[g, p] > 0]

#تخمين سبب الخطأ
def guess_cause(gt_row, frame_brightness):
    # تخمين أولي للسبب، ولازم تراجعه بعينك
    causes = []
    if gt_row is not None:
        width, height = gt_row[2] - gt_row[0], gt_row[3] - gt_row[1]
        if width * height < 32 * 32:
            causes.append("small object")
        if gt_row[6] > 0:
            causes.append("occlusion")
    if frame_brightness < 70:
        causes.append("low light")
    return " + ".join(causes) or "review"


def save_image(path, image_path, failure):
    # أخضر = الإجابة الصحيحة، أحمر = توقع الموديل
    image = cv2.imread(str(image_path))
    boxes = [(failure["gt"], (0, 255, 0)), (failure["pred"], (0, 0, 255))]
    boxes = [([int(v) for v in b[:4]], color) for b, color in boxes if b is not None]
    for (x1, y1, x2, y2), color in boxes:
        cv2.rectangle(image, (x1, y1), (x2, y2), color, 2)

    # نقص الصورة حوالين الجسم
    x1, y1 = min(b[0] for b, _ in boxes), min(b[1] for b, _ in boxes)
    x2, y2 = max(b[2] for b, _ in boxes), max(b[3] for b, _ in boxes)
    pad = max(80, x2 - x1, y2 - y1)
    crop = image[max(0, y1 - pad):y2 + pad, max(0, x1 - pad):x2 + pad]
    scale = 500 / max(crop.shape[:2])
    cv2.imwrite(str(path), cv2.resize(crop, None, fx=scale, fy=scale))


# ---------- 3. فحص فيديو واحد ----------
def check_video(sequence):
    gt = np.loadtxt(DATA / "annotations" / f"{sequence.name}.txt", delimiter=",", ndmin=2)
    images = sorted(sequence.glob("*.jpg"))[:args.max_frames]
    model = YOLO(args.model)       # موديل جديد لكل فيديو، عشان الـ IDs تبدأ من جديد
    counts, failures, last_id = Counter(), [], {}
    seconds = 0

    for number, image_path in enumerate(images, start=1):
        frame = cv2.imread(str(image_path))
        start = time.perf_counter()
        boxes = model.track(frame, persist=True, tracker="botsort.yaml", imgsz=args.imgsz,
                            conf=args.conf, iou=args.iou, classes=list(NAMES),
                            verbose=False)[0].boxes
        if number > 1:             # أول فريم بطيء، ما بنحسبه
            seconds += time.perf_counter() - start

        # التوقعات: x1, y1, x2, y2, id, class
        pred = np.zeros((0, 6))
        if boxes.id is not None:
            pred = np.column_stack([boxes.xyxy.cpu(), boxes.id.cpu(), boxes.cls.cpu()])

        # الإجابات: x1, y1, x2, y2, id, class, occlusion
        rows = gt[gt[:, 0] == number]
        good = (rows[:, 6] == 1) & np.isin(rows[:, 7], list(CLASS_MAP))
        corners = np.column_stack([rows[:, 2:4], rows[:, 2:4] + rows[:, 4:6]])
        ignored = corners[~good]
        classes = [CLASS_MAP[int(c)] for c in rows[good, 7]]
        truth = np.column_stack([corners[good], rows[good, 1], classes, rows[good, 9]])

        iou = overlap(truth, pred)
        same_class = iou * (truth[:, None, 5] == pred[None, :, 5])
        brightness = frame.mean()

        def add(kind, g=None, p=None, detail=""):
            counts[kind] += 1
            gt_row = None if g is None else truth[g]
            failures.append({
                "type": kind, "frame": number, "image": image_path,
                "gt": gt_row, "pred": None if p is None else pred[p],
                "cause": detail or guess_cause(gt_row, brightness)})

        # أ. توقعات صحيحة، وبنفحص إذا رقم الجسم تغيّر
        correct = match(same_class, 0.5)
        for g, p in correct:
            gt_id, new_id = int(truth[g, 4]), int(pred[p, 4])
            old_id = last_id.get(gt_id, new_id)
            if old_id != new_id:
                add("identity_error", g, p)
                failures[-1]["ids"] = f"{old_id} -> {new_id}"
            last_id[gt_id] = new_id
        counts["correct"] += len(correct)
        used_gt = {g for g, _ in correct}
        used_pred = {p for _, p in correct}

        # ب. بنتجاهل التوقعات اللي بمناطق VisDrone ما صنّفها
        if len(ignored) and len(pred):
            inside = (overlap(ignored, pred, over_b=True) >= 0.5).any(axis=0)
            used_pred |= set(np.flatnonzero(inside))

        # ج. لقى الجسم بس الصندوق مش مضبوط
        rest = same_class.copy()
        rest[list(used_gt)] = 0
        rest[:, list(used_pred)] = 0
        for g, p in match(rest, 0.1):
            add("inaccurate_box", g, p)
            used_gt.add(g)
            used_pred.add(p)

        # د. اللي ضل: أجسام ضاعت وتوقعات غلط
        for g in set(range(len(truth))) - used_gt:
            add("missed_detection", g)
        for p in set(range(len(pred))) - used_pred:
            wrong_class = len(truth) and iou[:, p].max() >= 0.5
            add("false_positive", p=p, detail="wrong class or duplicate" if wrong_class else "")

    counts["frames"] = len(images)
    counts["ms"] = seconds / max(len(images) - 1, 1) * 1000
    return counts, failures


# ---------- 4. اختيار حالات متنوعة ----------
def choose(failures, kind):
    # عشوائي بس ثابت، وبدون تكرار نفس الجسم أو نفس الفريم
    items = [f for f in failures if f["type"] == kind]
    random.Random(42).shuffle(items)
    chosen, objects, frames = [], set(), set()
    for f in items:
        if len(chosen) >= args.per_type:
            break
        key = int(f["gt"][4] if f["gt"] is not None else f["pred"][4])
        if key not in objects and f["frame"] not in frames:
            chosen.append(f)
            objects.add(key)
            frames.add(f["frame"])
    return chosen


def metrics(c):
    # الصندوق غير الدقيق بينحسب غلط بالـ precision وبالـ recall
    found = c["correct"] + c["inaccurate_box"] + c["false_positive"]
    real = c["correct"] + c["inaccurate_box"] + c["missed_detection"]
    return [round(100 * c["correct"] / max(found, 1), 2),
            round(100 * c["correct"] / max(real, 1), 2)]


# ---------- 5. التشغيل ----------
KINDS = ["false_positive", "missed_detection", "inaccurate_box", "identity_error"]
total, summary, cases = Counter(), [], []

for sequence in sorted(p for p in (DATA / "sequences").iterdir() if p.is_dir()):
    counts, failures = check_video(sequence)
    ms = counts.pop("ms")
    total.update(counts)
    total["ms_sum"] += ms * counts["frames"]
    summary.append([sequence.name, counts["frames"], *metrics(counts),
                    *[counts[k] for k in KINDS], round(ms, 1)])
    print(*summary[-1], flush=True)

    for kind in KINDS:
        for f in choose(failures, kind):
            name = f"{len(cases) + 1:03d}_{kind}.jpg"
            save_image(OUT / "images" / name, f["image"], f)
            row = f["gt"] if f["gt"] is not None else f["pred"]
            cases.append([len(cases) + 1, sequence.name, f["frame"], kind,
                          NAMES[int(row[5])], f.get("ids", ""), f["cause"], "", name])

if not summary:
    raise SystemExit(f"No videos found in {DATA}")

summary.append(["ALL", total["frames"], *metrics(total), *[total[k] for k in KINDS],
                round(total["ms_sum"] / total["frames"], 1)])

with open(OUT / "summary.csv", "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["video", "frames", "precision", "recall", *KINDS, "ms_per_frame"])
    w.writerows(summary)

with open(OUT / "failures.csv", "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["case", "video", "frame", "type", "class", "id_change",
                "auto_cause", "my_notes", "image"])
    w.writerows(cases)

print(*summary[-1])
print("Saved failure cases:", len(cases), dict(Counter(c[3] for c in cases)))
print("Results:", OUT)
