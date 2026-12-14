from collections import Counter
from pathlib import Path
import hashlib
import cv2

CLASS_NAMES = {
    0: "person",
    1: "car",
    2: "truck",
    3: "bus",
    4: "motorcycle",
    5: "bicycle",
}

IMG_EXTS = {".jpg", ".jpeg", ".png", ".webp"}


def validate_split(processed_dir: Path, split: str, seen_images):
    imgs_dir = processed_dir / "images" / split
    lbls_dir = processed_dir / "labels" / split

    images = sorted([p for p in imgs_dir.iterdir() if p.suffix.lower() in IMG_EXTS]) if imgs_dir.exists() else []
    labels = sorted([p for p in lbls_dir.iterdir() if p.suffix.lower() == ".txt"]) if lbls_dir.exists() else []

    img_stems = {p.stem for p in images}
    lbl_stems = {p.stem for p in labels}

    missing_labels = sorted(img_stems - lbl_stems)
    orphan_labels = sorted(lbl_stems - img_stems)        #Collect image files and anno, and compare their names



    for img_path in images:
        img = cv2.imread(str(img_path))

        if img is None:
            errors.append(f"Corrupted image: {img_path}")
            continue

        img_hash = hashlib.sha256(img_path.read_bytes()).hexdigest()

        if img_hash in seen_images:
            errors.append(f"Duplicate image: {img_path} and {seen_images[img_hash]}")
        else:
            seen_images[img_hash] = img_path    #Image integrity check and duplicate detection  




    errors = []
    class_counts = Counter()
    areas = []
    small = 0
    medium = 0
    large = 0

    for stem in missing_labels:
        errors.append(f"Missing label for image: {stem}")
    for stem in orphan_labels:
        errors.append(f"Orphan label without image: {stem}.txt") #Configuring error counters and statistics, and logging name errors



    for lbl_path in labels:
        content = lbl_path.read_text(encoding="utf-8").strip()
        if not content:
            errors.append(f"Empty label file: {lbl_path.name}")
            continue
        seen_boxes = set()
        for line_no, line in enumerate(content.splitlines(), start=1):
            parts = line.strip().split()
            if len(parts) != 5:
                errors.append(f"{lbl_path.name}:{line_no} -> expected 5 values, got {len(parts)}")
                continue

            try:
                cls_id = int(parts[0])
                xc, yc, w, h = map(float, parts[1:])
            except ValueError:
                errors.append(f"{lbl_path.name}:{line_no} -> non-numeric values")
                continue

            if cls_id not in CLASS_NAMES:
                errors.append(f"{lbl_path.name}:{line_no} -> invalid class_id {cls_id}")
                continue

            if not (0.0 <= xc <= 1.0 and 0.0 <= yc <= 1.0 and 0.0 < w <= 1.0 and 0.0 < h <= 1.0):
                errors.append(f"{lbl_path.name}:{line_no} -> out-of-range box ({xc}, {yc}, {w}, {h})")
                continue

            x_min = xc - w / 2
            x_max = xc + w / 2
            y_min = yc - h / 2
            y_max = yc + h / 2

            eps = 1e-6

            if x_min < -eps or y_min < -eps or x_max > 1 + eps or y_max > 1 + eps:
                errors.append(f"{lbl_path.name}:{line_no} -> Box outside image")
                continue
            box_key = (cls_id, xc, yc, w, h)

            if box_key in seen_boxes:
                errors.append(f"{lbl_path.name}:{line_no} -> Duplicate annotation")
                continue

            seen_boxes.add(box_key) #Validating every line and box within .txt files




            class_counts[cls_id] += 1
            areas.append(w * h)
            area = w * h
            if area < 0.01:
                small += 1
            elif area < 0.10:
                medium += 1
            else:
                large += 1

    avg_area = (sum(areas) / len(areas)) if areas else 0.0
    print(f"=== Split: {split} ===")
    print(f"Images: {len(images)} | Labels: {len(labels)} | Boxes: {len(areas)} | Avg Box Area: {avg_area:.4f}")
    print("Classes:", {CLASS_NAMES[k]: class_counts[k] for k in sorted(CLASS_NAMES)})
    print("Small Objects:", small)
    print("Medium Objects:", medium)
    print("Large Objects:", large)
    print(f"error_count: {len(errors)}")
    for err in errors[:10]:
        print("  [ERROR]", err)
    if len(errors) > 10:
        print(f"  ... and {len(errors) - 10} more errors")
    print()


def main():
    processed_dir = Path("datasets/processed")
    seen_images = {}

    for split in ["train", "val", "test"]:
        validate_split(processed_dir, split, seen_images)

if __name__ == "__main__":
    main()