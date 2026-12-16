from ultralytics import YOLO
import time

# model = YOLO("yolov8n.pt")

# start = time.perf_counter()

# results = model.train(data="datasets/data.yaml", epochs=15, imgsz=640, batch=8, workers=0, device=0, 
#                       seed=42, optimizer="AdamW", lr0=0.0005, weight_decay=0.0005, patience=30,

#                 hsv_h=0.015, hsv_s=0.7, hsv_v=0.4, degrees=0.0, translate=0.1, scale=0.5, shear=0.0, perspective=0.0, flipud=0.0
#                 ,fliplr=0.5, mosaic=1.0, mixup=0.0, cutmix=0.0, copy_paste=0.0, bgr=0.0, augmentations=[], name="E4_1_YOLOv8n")

# end = time.perf_counter()

# print("Training Time:", (end - start) / 60, "minutes")

model = YOLO("runs/detect/E4_1_YOLOv8n/weights/best.pt")
# best_path = model.trainer.best
# model = YOLO(str(best_path))

metrics = model.val(data="datasets/data.yaml", imgsz=640, batch=8, workers=0, device=0, conf=0.001, iou=0.7)

print("Precision:", metrics.box.mp)
print("Recall:", metrics.box.mr)
print("F1:", metrics.box.f1.mean())
print("mAP@50:", metrics.box.map50)
print("mAP@50-95:", metrics.box.map)
print("Latency:", metrics.speed["inference"])

for i, cls_id in enumerate(metrics.box.ap_class_index):
    print(model.names[int(cls_id)], metrics.box.ap[i])

print("================================================================")

# model = YOLO("yolo26n.pt")

# start = time.perf_counter()

# results = model.train(data="datasets/data.yaml", epochs=15, imgsz=640, batch=8, workers=0, device=0, 
#                       seed=42, optimizer="AdamW", lr0=0.0005, weight_decay=0.0005, patience=30,

#                 hsv_h=0.015, hsv_s=0.7, hsv_v=0.4, degrees=0.0, translate=0.1, scale=0.5, shear=0.0, perspective=0.0, flipud=0.0
#                 ,fliplr=0.5, mosaic=1.0, mixup=0.0, cutmix=0.0, copy_paste=0.0, bgr=0.0, augmentations=[], name="E4_1_YOLO26n")

# end = time.perf_counter()

# print("Training Time:", (end - start) / 60, "minutes")



### model = YOLO("runs/detect/E4_1_YOLO26n-3/weights/best.pt")
# best_path = model.trainer.best
# print("Best Model:", best_path)
# model = YOLO(str(best_path))

# metrics = model.val(data="datasets/data.yaml", imgsz=640, batch=8, workers=0, device=0, conf=0.001, iou=0.7)

# print("Precision:", metrics.box.mp)
# print("Recall:", metrics.box.mr)
# print("F1:", metrics.box.f1.mean())
# print("mAP@50:", metrics.box.map50)
# print("mAP@50-95:", metrics.box.map)
# print("Latency:", metrics.speed["inference"])

# for i, cls_id in enumerate(metrics.box.ap_class_index):
#     print(model.names[int(cls_id)], metrics.box.ap[i])


