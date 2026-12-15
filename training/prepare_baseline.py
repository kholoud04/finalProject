from pathlib import Path
from ultralytics import YOLO
import shutil
import yaml

source = Path("datasets/processed")
output = Path("datasets/baseline")

class_mapping = {
    0: 0,
    1: 2,
    2: 7,
    3: 5,
    4: 3,
    5: 1
}

shutil.copytree(
    source / "images/val",
    output / "images/val",
    dirs_exist_ok=True
)

labels_dir = output / "labels/val"
labels_dir.mkdir(parents=True, exist_ok=True)

for label in (source / "labels/val").glob("*.txt"):
    lines = []

    for line in label.read_text().splitlines():
        parts = line.split()

        if not parts:
            continue

        parts[0] = str(class_mapping[int(parts[0])])
        lines.append(" ".join(parts))

    (labels_dir / label.name).write_text("\n".join(lines))

model = YOLO("yolov8n.pt")

data = {
    "path": str(output.resolve()),
    "train": None,
    "val": "images/val",
    "nc": 80,
    "names": model.names
}

with open(output / "data.yaml", "w") as f:
    yaml.safe_dump(data, f)

print("Baseline dataset is ready")