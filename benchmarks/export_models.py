from ultralytics import YOLO
from pathlib import Path
import yaml

root = Path("datasets/baseline")

with open(root / "data.yaml") as f:
    data = yaml.safe_load(f)

data["val"] = "images/train"

with open(root / "calibration.yaml", "w") as f:
    yaml.safe_dump(data, f)

model = YOLO("yolo26n.pt")

model.export(
    format="onnx",
    quantize=8,
    data="datasets/baseline/calibration.yaml",
    fraction=0.2,
    imgsz=640,
    batch=1,
    dynamic=False,
    simplify=False,
    opset=17,
    device="cpu"
)


