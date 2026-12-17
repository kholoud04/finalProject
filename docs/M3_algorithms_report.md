# Module 3 — Detection Algorithms

## 1. Objective
The objective was to implement fundamental object detection algorithms from scratch using Python and NumPy and verify their correctness against established implementations using unit tests.

## 2. Implementation
All algorithms were implemented in `algorithms/detection_algorithms.py`, and their unit tests were implemented in `algorithms/test_algorithms.py`.

External libraries were used for verification rather than implementing the core algorithms.

## 3. Intersection over Union (IoU)
IoU was implemented by calculating the intersection area divided by the union area of two bounding boxes.

The implementation was tested using identical, non-overlapping, and partially overlapping bounding boxes.

Results:
- Custom IoU: 0.6806722689.
- Torchvision IoU: 0.6806722879.
- All three tests passed.

The small numerical difference was caused by floating-point precision.

## 4. Non-Maximum Suppression (NMS)
NMS was implemented by sorting bounding boxes according to confidence scores and suppressing overlapping boxes using an IoU threshold of 0.5.

Results:
- Input bounding boxes: 3.
- Custom NMS output: [0, 2].
- Torchvision NMS output: [0, 2].
- Test passed.

## 5. Letterboxing
Letterboxing was implemented using NumPy to resize images while preserving their aspect ratio and adding gray padding with a pixel value of 114.

Nearest-neighbor interpolation was used in both the custom and reference implementations.

Results:
- Input resolution: 1280 × 640.
- Output resolution: 640 × 640.
- Reference implementation: Ultralytics LetterBox.
- Output pixels matched the reference.
- Test passed.

## 6. Bounding Box Conversion
Four coordinate conversion functions were implemented:
- XYXY to XYWH.
- XYWH to XYXY.
- XYXY to normalized YOLO coordinates.
- Normalized YOLO coordinates to XYXY.

The results were verified against Torchvision box_convert with appropriate coordinate normalization.

Example:
- XYXY: [100, 100, 200, 200].
- XYWH: [100, 100, 100, 100].
- Normalized YOLO: [0.234375, 0.234375, 0.15625, 0.15625].

All four conversion tests passed.

## 7. Precision and Recall
A confidence-ranked, one-to-one matching algorithm was implemented to prevent multiple predictions from matching the same ground-truth object.

The test included three ground-truth objects and four predictions.

Results:
- True Positives: 2, False Positives: 2, False Negatives: 1.
- Precision: 50%.
- Recall: 66.67%.

The matching results were verified manually, and the calculated metrics matched Scikit-learn.

## 8. Average Precision (AP)
AP was implemented using cumulative TP and FP values to calculate precision and recall across confidence thresholds.

The non-interpolated integration convention was selected: AP = sum of recall increments multiplied by their corresponding precision values.

Results:
- Custom AP: 0.5.
- Adjusted Scikit-learn reference AP: 0.5.
- Test passed.

The reference result was adjusted to account for undetected ground-truth objects. This convention differs from COCO AP evaluation.

## 9. Soft-NMS (Advanced)
Linear Soft-NMS was implemented to reduce confidence scores instead of immediately suppressing overlapping bounding boxes.

Results:
- IoU threshold: 0.5, Minimum confidence: 0.1.
- Custom output: [0, 2, 1].
- OpenCV reference output: [0, 2, 1].
- Updated confidence scores: [0.95, 0.75, 0.1615].
- Test passed.

## 10. Real Image Testing
A real image (000000000139.jpg) from the COCO validation subset was used.
- Original resolution: 640 × 426.
- Letterbox resolution: 640 × 640.
- IoU between the ground-truth box and an artificially shifted box: 90.48%.
- NMS reduced two bounding boxes to one.

The image and ground-truth annotation were real, while the additional bounding box and confidence scores were generated for controlled testing.

## 11. Problems and Limitations
- Incorrect placement of unittest.main() initially prevented some tests from running.
- Disabling the IoU function caused an NMS dependency error.
- A tensor conversion performance warning was resolved using NumPy arrays.
- Precision, recall, and AP currently operate on a single image and class.
- Tests cover selected cases rather than every possible input.
- Real model predictions were not used in this module.

## 12. Conclusion
All seven algorithms, including advanced Soft-NMS, were successfully implemented.

The final execution completed 13 tests in 0.409 seconds with zero failures or errors. The results matched the selected reference implementations within numerical tolerance.

The implemented algorithms provide a foundation for subsequent tracking and video processing modules.