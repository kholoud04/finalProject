from ultralytics import YOLO


model = YOLO("runs/detect/E4_1_YOLOv8n/weights/best.pt")
metrics = model.val(data="datasets/data.yaml", split="test", imgsz=640, batch=8, workers=0, device=0, conf=0.001, iou=0.7, plots=True, name="Final_Test_YOLOv8n")
print("Precision:", metrics.box.mp)
print("Recall:", metrics.box.mr)
print("F1:", metrics.box.f1.mean())
print("mAP@50:", metrics.box.map50)
print("mAP@50-95:", metrics.box.map)
print("Latency:", metrics.speed["inference"])
print("AP per class:")
for i, cls_id in enumerate(metrics.box.ap_class_index):
    print(model.names[int(cls_id)], metrics.box.ap[i])

print("================================================================")



model = YOLO("runs/detect/E4_1_YOLO26n/weights/best.pt")
metrics = model.val(data="datasets/data.yaml", split="test", imgsz=640, batch=8, workers=0, device=0, conf=0.001, iou=0.7, plots=True, name="Final_Test_YOLO26n")
print("Precision:", metrics.box.mp)
print("Recall:", metrics.box.mr)
print("F1:", metrics.box.f1.mean())
print("mAP@50:", metrics.box.map50)
print("mAP@50-95:", metrics.box.map)
print("Latency:", metrics.speed["inference"])
print("AP per class:")
for i, cls_id in enumerate(metrics.box.ap_class_index):
    print(model.names[int(cls_id)], metrics.box.ap[i])



