from ultralytics import YOLO
from pathlib import Path
from collections import Counter
import cv2
import random
import shutil
import yaml
import time

random.seed(42)

source = Path("datasets/processed").resolve()
output = Path("datasets/targeted").resolve()

target_classes = [2, 3, 4, 5]

data_file = output / "data.yaml"

if not data_file.exists():

    shutil.copytree(
        source / "images/train",
        output / "images/train",
        dirs_exist_ok=True
    )

    shutil.copytree(
        source / "labels/train",
        output / "labels/train",
        dirs_exist_ok=True
    )

    original_counts = Counter()
    augmented_counts = Counter()

    augmented_images = 0

    for img_path in sorted((source / "images/train").glob("*.jpg")):

        label_path = source / "labels/train" / f"{img_path.stem}.txt"

        labels = []

        with open(label_path, "r") as f:

            for line in f:
                cls, x, y, w, h = map(float, line.split())

                labels.append([int(cls), x, y, w, h])

                original_counts[int(cls)] += 1

        # Check if the image contains a minority class

        if not any(label[0] in target_classes for label in labels):
            continue

        img = cv2.imread(str(img_path))

        if img is None:
            raise RuntimeError(f"Cannot read image: {img_path}")

        # Horizontal Flip

        augmented_img = cv2.flip(img, 1)

        # Brightness Adjustment

        brightness = random.uniform(0.8, 1.2)

        augmented_img = cv2.convertScaleAbs(
            augmented_img,
            alpha=brightness,
            beta=0
        )

        # Update bounding boxes after flipping

        new_labels = []

        for cls, x, y, w, h in labels:

            x = 1 - x

            new_labels.append(
                f"{cls} {x:.6f} {y:.6f} {w:.6f} {h:.6f}"
            )

            augmented_counts[cls] += 1

        # Save augmented image and labels

        img_name = f"aug_{img_path.name}"
        label_name = f"aug_{img_path.stem}.txt"

        saved = cv2.imwrite(
            str(output / "images/train" / img_name),
            augmented_img
        )

        if not saved:
            raise RuntimeError(f"Cannot save image: {img_name}")

        (output / "labels/train" / label_name).write_text(
            "\n".join(new_labels)
        )

        augmented_images += 1

    # Create YAML file

    with open("datasets/data.yaml", "r") as f:
        data = yaml.safe_load(f)

    data["path"] = str(output)
    data["train"] = "images/train"
    data["val"] = str(source / "images/val")
    data["test"] = str(source / "images/test")

    with open(data_file, "w") as f:
        yaml.safe_dump(data, f)

    # Print dataset statistics

    print("Original images:", 1750)
    print("Augmented images:", augmented_images)
    print("Total training images:", 1750 + augmented_images)

    print("\nClass Distribution Before and After:")

    for cls_id, name in data["names"].items():

        before = original_counts[cls_id]
        after = before + augmented_counts[cls_id]

        print(name, "Before:", before, "After:", after)

else:
    print("Targeted dataset already prepared")

#==============================
print("================ YOLOv8n =================")

model = YOLO("yolov8n.pt")

start = time.perf_counter()

results = model.train(
    data="datasets/targeted/data.yaml",
    epochs=15, imgsz=640, batch=8, workers=0, device=0,
    seed=42, optimizer="AdamW", lr0=0.001,
    weight_decay=0.0005, patience=30,

    hsv_h=0.0, hsv_s=0.0, hsv_v=0.0,
    degrees=0.0, translate=0.0, scale=0.0,
    shear=0.0, perspective=0.0, flipud=0.0,
    fliplr=0.0, mosaic=0.0, mixup=0.0,
    cutmix=0.0, copy_paste=0.0, bgr=0.0,
    augmentations=[],

    name="E3_2_YOLOv8n"
)

end = time.perf_counter()

print("Training Time:", (end - start) / 60, "minutes")


# Evaluation

best_path = model.trainer.best

print("Best Model:", best_path)

model = YOLO(str(best_path))

metrics = model.val(
    data="datasets/targeted/data.yaml",
    split="val",
    imgsz=640, batch=8, workers=0,
    device=0, conf=0.001, iou=0.7,
    name="E3_2_Evaluation_YOLOv8n"
)

print("Precision:", metrics.box.mp)
print("Recall:", metrics.box.mr)
print("F1:", metrics.box.f1.mean())
print("mAP@50:", metrics.box.map50)
print("mAP@50-95:", metrics.box.map)
print("Latency:", metrics.speed["inference"], "ms/image")

print("AP per class:")

for i, cls_id in enumerate(metrics.box.ap_class_index):
    print(model.names[int(cls_id)], metrics.box.ap[i])


#===========================================

print("================ YOLO26n =================")

model = YOLO("yolo26n.pt")

start = time.perf_counter()

results = model.train(
    data="datasets/targeted/data.yaml",
    epochs=15, imgsz=640, batch=8, workers=0, device=0,
    seed=42, optimizer="AdamW", lr0=0.001,
    weight_decay=0.0005, patience=30,

    hsv_h=0.0, hsv_s=0.0, hsv_v=0.0,
    degrees=0.0, translate=0.0, scale=0.0,
    shear=0.0, perspective=0.0, flipud=0.0,
    fliplr=0.0, mosaic=0.0, mixup=0.0,
    cutmix=0.0, copy_paste=0.0, bgr=0.0,
    augmentations=[],

    name="E3_2_YOLO26n"
)

end = time.perf_counter()

print("Training Time:", (end - start) / 60, "minutes")


# Evaluation

best_path = model.trainer.best

print("Best Model:", best_path)

model = YOLO(str(best_path))

metrics = model.val(
    data="datasets/targeted/data.yaml",
    split="val",
    imgsz=640, batch=8, workers=0,
    device=0, conf=0.001, iou=0.7,
    name="E3_2_Evaluation_YOLO26n"
)

print("Precision:", metrics.box.mp)
print("Recall:", metrics.box.mr)
print("F1:", metrics.box.f1.mean())
print("mAP@50:", metrics.box.map50)
print("mAP@50-95:", metrics.box.map)
print("Latency:", metrics.speed["inference"], "ms/image")

print("AP per class:")

for i, cls_id in enumerate(metrics.box.ap_class_index):
    print(model.names[int(cls_id)], metrics.box.ap[i])