from ultralytics import YOLO

import torch
device = 0 if torch.cuda.is_available() else "cpu"

models = ["yolov8n.pt"]

for model_name in models:

    model = YOLO(model_name)

    metrics = model.val(data="datasets/baseline/data.yaml", split="val", imgsz=640, batch=8, workers=0, classes=[0, 2, 7, 5, 3, 1],
                         conf=0.001, iou=0.7, plots=True, project="runs/baseline", name=model_name.split(".")[0])

    print("Model:", model_name)
    print("Precision:", metrics.box.mp)
    print("Recall:", metrics.box.mr)
    print("F1:", metrics.box.f1.mean())
    print("mAP@50:", metrics.box.map50)
    print("mAP@50-95:", metrics.box.map)
    print("Latency:", metrics.speed["inference"], "ms/image")
    print("AP per class:")
    for i, cls_id in enumerate(metrics.box.ap_class_index):
        print(model.names[int(cls_id)], metrics.box.ap[i])


print("==============================================================")


models = ["yolo26n.pt"]

for model_name in models:

    model = YOLO(model_name)

    metrics = model.val(data="datasets/baseline/data.yaml", split="val", imgsz=640, batch=8, workers=0, classes=[0, 2, 7, 5, 3, 1],
                         conf=0.001, iou=0.7, plots=True, project="runs/baseline", name=model_name.split(".")[0])

    print("Model:", model_name)
    print("Precision:", metrics.box.mp)
    print("Recall:", metrics.box.mr)
    print("F1:", metrics.box.f1.mean())
    print("mAP@50:", metrics.box.map50)
    print("mAP@50-95:", metrics.box.map)
    print("Latency:", metrics.speed["inference"], "ms/image")
    print("AP per class:")
    for i, cls_id in enumerate(metrics.box.ap_class_index):
        print(model.names[int(cls_id)], metrics.box.ap[i])







