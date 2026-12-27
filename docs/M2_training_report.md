
# Module 2 — Detection Training and Evaluation

## 1. Objective

The objective was to compare YOLOv8n and YOLO26n through baseline evaluation, fine-tuning, data augmentation, and hyperparameter tuning using the custom six-class dataset.

## 2. Training Environment and Configuration

| Parameter | Configuration |
|---|---|
| GPU | NVIDIA RTX 2050 (4 GB) |
| Environment | WSL2 Ubuntu, Python, PyTorch, and Ultralytics |
| Training images | 1,750 |
| Validation images | 375 |
| Test images | 375 |
| Epochs | 15 |
| Batch size | 8 |
| Image resolution | 640 × 640 |
| Optimizer | AdamW |
| Learning rate | 0.001 |
| Weight decay | 0.0005 |
| Patience | 30 |
| Seed | 42 |

## 3. Experiment E1 — Pretrained Baseline

Both pretrained models were evaluated without additional training.

| Metric | YOLOv8n | YOLO26n |
|---|---:|---:|
| Precision | 67.02% | 69.92% |
| Recall | 55.11% | 60.42% |
| F1 | 60.15% | 64.39% |
| mAP@50 | 61.03% | 66.94% |
| mAP@50–95 | 41.80% | 46.49% |
| Latency | 8.73 ms | 8.19 ms |

YOLO26n achieved the highest baseline accuracy.

## 4. Experiment E2 — Without Augmentation

Both models were fine-tuned without data augmentation.

| Metric | YOLOv8n | YOLO26n |
|---|---:|---:|
| Precision | 54.45% | 62.11% |
| Recall | 38.60% | 41.80% |
| F1 | 44.76% | 49.14% |
| mAP@50 | 39.73% | 46.63% |
| mAP@50–95 | 23.13% | 28.79% |
| Latency | 9.89 ms | 8.00 ms |
| Training time | 15.83 min | 20.59 min |

Both models performed worse than the baseline, possibly due to limited training data, class imbalance, and changes to the detection head.

## 5. Experiment E3.1 — General Augmentation

HSV adjustments, translation, scaling, horizontal flipping, and Mosaic augmentation were applied.

| Metric | YOLOv8n | YOLO26n |
|---|---:|---:|
| Precision | 54.82% | 56.39% |
| Recall | 42.67% | 49.40% |
| F1 | 47.65% | 52.61% |
| mAP@50 | 45.18% | 51.64% |
| mAP@50–95 | 28.28% | 32.93% |
| Latency | 8.73 ms | 8.34 ms |
| Training time | 19.15 min | 20.97 min |

General augmentation improved both models compared with E2.

## 6. Experiment E3.2 — Targeted Augmentation

Horizontal flipping and brightness adjustment were applied to images containing minority classes.

| Dataset statistics | Value |
|---|---|
| Added images | 348 |
| Total training images | 2,098 |
| Total annotations | Increased from 8,190 to 10,937 |
| Minority-class annotations | Increased from 810 to 1,620 |
| Minority-class representation | Increased from 9.89% to 14.81% |

| Metric | YOLOv8n | YOLO26n |
|---|---:|---:|
| Precision | 54.29% | 64.26% |
| Recall | 41.38% | 43.80% |
| F1 | 46.76% | 51.94% |
| mAP@50 | 41.27% | 48.05% |
| mAP@50–95 | 23.69% | 30.91% |
| Latency | 8.21 ms | 7.61 ms |
| Training time | 17.08 min | 21.55 min |

Targeted augmentation improved class representation but did not outperform general augmentation. Image-level augmentation also increased majority-class annotations.

## 7. Experiment E4.1 — Learning Rate Tuning

The learning rate was reduced from 0.001 to 0.0005 with general augmentation.

| Metric | YOLOv8n | YOLO26n |
|---|---:|---:|
| Precision | 65.60% | 72.42% |
| Recall | 46.07% | 50.90% |
| F1 | 53.32% | 59.46% |
| mAP@50 | 50.66% | 59.62% |
| mAP@50–95 | 31.96% | 39.28% |
| Latency | 8.10 ms | 11.24 ms |
| Training time | 16.54 min | 19.91 min |

Reducing the learning rate improved YOLO26n mAP@50–95 by 6.35 percentage points compared with E3.1.

## 8. Experiment E4.2 — Weight Decay Tuning

Weight decay was increased from 0.0005 to 0.001 using YOLO26n.

| Metric | YOLO26n |
|---|---:|
| Precision | 63.19% |
| Recall | 48.19% |
| F1 | 54.33% |
| mAP@50 | 52.85% |
| mAP@50–95 | 34.65% |
| Latency | 13.98 ms |
| Training time | 20.73 min |

Increasing weight decay reduced accuracy. Therefore, 0.0005 was retained.

## 9. Selected Hyperparameters

| Hyperparameter | Selected value |
|---|---|
| Learning rate | 0.0005 |
| Weight decay | 0.0005 |
| Augmentation | General augmentation |
| Batch size | 8 |
| Image resolution | 640 × 640 |
| Epochs | 15 |
| Optimizer | AdamW |
| Patience | 30 |
| Seed | 42 |

## 10. Final Test Evaluation

The best fine-tuned models from E4.1 were evaluated on 375 previously unseen test images containing 1,714 annotated objects.

### Overall Performance

| Metric | YOLOv8n | YOLO26n |
|---|---:|---:|
| Precision | 55.26% | 71.12% |
| Recall | 51.98% | 47.95% |
| F1 | 52.64% | 56.20% |
| mAP@50 | 52.09% | 56.76% |
| mAP@50–95 | 34.07% | 38.72% |
| Latency | 8.91 ms | 7.65 ms |

### AP@50–95 per Class

| Class | YOLOv8n | YOLO26n |
|---|---:|---:|
| Person | 46.11% | 48.50% |
| Car | 25.83% | 28.06% |
| Truck | 27.50% | 29.91% |
| Bus | 55.01% | 61.79% |
| Motorcycle | 37.28% | 38.76% |
| Bicycle | 12.67% | 25.33% |

## 11. Final Model Selection

YOLO26n E1 achieved the highest overall validation mAP@50–95 (46.49%).

YOLO26n E4.1 achieved the best fine-tuned validation mAP@50–95 (39.28%) and test mAP@50–95 (38.72%).

The pretrained YOLO26n (E1) was selected for subsequent modules because it achieved higher accuracy than the best fine-tuned model and performed better on aerial video.

Selected weights: `yolo26n.pt`

Best fine-tuned weights (not used in later modules): `runs/detect/E4_1_YOLO26n/weights/best.pt`

## 12. Problems and Limitations

- Limited GPU memory prevented completing larger batch size and resolution experiments.
- Early stopping parameters were not systematically compared.
- Slow image access through the mounted Windows drive.
- Class imbalance, small objects, occlusion, and annotation quality issues.
- Limited training epochs and hyperparameter exploration.
- Object-level augmentation and optional hard-example mining (E5) were not implemented.
- The pretrained baseline was not evaluated on the final test set.
- AP per class for intermediate experiments is retained in the evaluation results.

## 13. Conclusion

YOLO26n demonstrated better overall detection accuracy than YOLOv8n. General augmentation and reducing the learning rate provided the best fine-tuning improvements. However, fine-tuning did not outperform the pretrained baseline on validation data. The selected fine-tuned YOLO26n achieved 38.72% test mAP@50–95 and 7.65 ms inference latency per image, excluding preprocessing and postprocessing.
