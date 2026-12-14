import cv2
import random
from pathlib import Path
from validate_dataset import CLASS_NAMES

random.seed(42)

base_dir = Path("datasets/processed")
output_dir = Path("datasets/annotation_review")

samples = {
    "train": 25,
    "val": 15,
    "test": 10
}

for split, count in samples.items():
    images = sorted((base_dir / "images" / split).glob("*.jpg"))
    selected = random.sample(images, count)

    save_dir = output_dir / split
    save_dir.mkdir(parents=True, exist_ok=True)

    for img_path in selected:

        img = cv2.imread(str(img_path))
        H, W = img.shape[:2]

        label_path = base_dir / "labels" / split / f"{img_path.stem}.txt"

        with open(label_path, "r") as f:
            for line in f:
                cls, x, y, w, h = map(float, line.split())

                x_min = int((x - w / 2) * W)
                y_min = int((y - h / 2) * H)
                x_max = int((x + w / 2) * W)
                y_max = int((y + h / 2) * H)

                cv2.rectangle(img, (x_min, y_min),
                              (x_max, y_max), (0, 255, 0), 2)

                cv2.putText(img, CLASS_NAMES[int(cls)],
                            (x_min, max(15, y_min - 5)),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.5, (0, 255, 0), 2)

        cv2.imwrite(str(save_dir / img_path.name), img)

    print(f"{split}: {len(selected)} images saved")