from pathlib import Path
from ultralytics import YOLO
import shutil
import yaml

source = Path("datasets/processed")
output = Path("datasets/baseline")

class_mapping = {0: 0, 1: 2, 2: 7, 3: 5, 4: 3, 5: 1}

for split in ["train", "val", "test"]:

    shutil.copytree(source / "images" / split,  output / "images" / split, dirs_exist_ok=True)

    labels_dir = output / "labels" / split
    labels_dir.mkdir(parents=True, exist_ok=True)

    for label in (source / "labels" / split).glob("*.txt"):

        lines = []
        for line in label.read_text().splitlines():

            parts = line.split()

            if not parts:
                continue

            parts[0] = str(class_mapping[int(parts[0])])
            lines.append(" ".join(parts))

        (labels_dir / label.name).write_text("\n".join(lines))

model = YOLO("yolo26n.pt")

data = {"path": str(output.resolve()), "train": "images/train", "val": "images/val", "test": "images/test", "nc": len(model.names), "names": model.names}

with open(output / "data.yaml", "w") as f:
    yaml.safe_dump(data, f)

print("Baseline dataset is ready")