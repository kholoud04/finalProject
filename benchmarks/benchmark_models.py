from ultralytics import YOLO
from pathlib import Path
import numpy as np
import torch
import cv2
import time
import resource
import sys

model_path = sys.argv[1]

def gpu_used():
    free, total = torch.cuda.mem_get_info(0)
    return (total - free) / 1024**2

gpu_before = gpu_used()

model = YOLO(model_path)

images = sorted(
    Path("datasets/baseline/images/test").glob("*.jpg")
)

settings = dict(
    imgsz=640,
    batch=1,
    device=0,
    conf=0.001,
    iou=0.7,
    rect=False,
    classes=[0, 1, 2, 3, 5, 7],
    verbose=False
)

if "fp16" in model_path:
    settings["quantize"] = 16

# Warm-up

sample = cv2.imread(str(images[0]))

for _ in range(10):
    model.predict(sample, **settings)

torch.cuda.synchronize()

# Benchmark

latencies = []
peak_gpu = gpu_used()

for image in images:

    frame = cv2.imread(str(image))

    torch.cuda.synchronize()
    start = time.perf_counter()

    model.predict(frame, **settings)

    torch.cuda.synchronize()
    end = time.perf_counter()

    latencies.append((end - start) * 1000)

    peak_gpu = max(peak_gpu, gpu_used())

mean = np.mean(latencies)

print("Model:", model_path)
print("Images:", len(images))
print("Mean Latency:", mean, "ms")
print("P95 Latency:", np.percentile(latencies, 95), "ms")
print("Throughput:", 1000 / mean, "FPS")
print("Peak RAM:", resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024, "MiB")
print("Approx GPU Memory:", max(0, peak_gpu - gpu_before), "MiB")