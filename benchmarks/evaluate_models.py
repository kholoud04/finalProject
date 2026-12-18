from ultralytics import YOLO
import os

#model_path = "yolo26n.pt"
#model_path = "yolo26n.onnx"
#model_path = "yolo26n_fp16.onnx"
#model_path = "yolo26n_fp16.onnx"
model_path = "yolo26n_int8.onnx"

model = YOLO(model_path)

metrics = model.val(
    data="datasets/baseline/data.yaml",
    split="test",
    imgsz=640,
    batch=1,
    workers=0,
    device=0,
    conf=0.001,
    iou=0.7,
    rect=False,
    classes=[0, 1, 2, 3, 5, 7],
    plots=False,
)

print("Model Size:", os.path.getsize(model_path) / 1024**2, "MiB")
print("Precision:", metrics.box.mp)
print("Recall:", metrics.box.mr)
print("mAP@50:", metrics.box.map50)
print("mAP@50-95:", metrics.box.map)

