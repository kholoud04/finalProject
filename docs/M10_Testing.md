# Module 10: Testing and Failure Analysis

## 1. Objective
Test the video tracking system under difficult conditions, find where it fails, explain the likely causes, and measure the effect of one improvement.

## 2. Videos Evaluated
Seven labelled VisDrone sequences were used for failure analysis (first 100 frames of each). Three videos created from existing videos were processed in full by `main.py`.

| Video | Condition |
|---|---|
| uav0000086_00000_v | Moving camera, people |
| uav0000117_02622_v | Low light |
| uav0000137_00458_v | Crowded scene |
| uav0000182_00000_v | Small and distant objects |
| uav0000268_05773_v | Occlusion, 3840 x 2160 |
| uav0000305_00000_v | Top-down traffic, 1904 x 1071 |
| uav0000339_00001_v | Street traffic with sun glare |
| empty.mp4 | Empty scene (cropped from a drone video) |
| blur.mp4 | Motion blur (7 frames averaged) |
| long.mp4 | Long duration (one clip repeated 18 times) |

A corrupted file was also tested (Section 6).

## 3. Failure Cases
`benchmarks/find_failures.py` ran YOLO26n (`yolo26n.pt`) with BoT-SORT (confidence 0.15, IoU 0.5) and compared the results with the VisDrone labels. At image size 640, 68 cases were sampled and categorized automatically (`outputs/failures_640/failures.csv`). Fifteen were then examined individually.

| Category | Meaning | Cases |
|---|---|---:|
| Missed detection | A labelled object has no matching detection | 21 |
| False positive | A detection has no matching labelled object of the same class | 18 |
| Inaccurate box | Correct class, but IoU with the label is between 0.1 and 0.5 | 14 |
| Identity error | The same object receives a different track ID | 15 |

Causes found in the 15 examined cases (case number in brackets):

- **Missed detections:** small and distant person (4), person in low light and a crowd (15), small motorcycle with low contrast (39), distant car hidden by a bridge barrier (48).
- **False positives:** bicycle detected as a motorcycle (25), jeep detected as a truck (37), advertising banner detected as a bus (46).
- **Inaccurate boxes:** two overlapping people in low light (18), two overlapping people (30), partly hidden car (42), rider and bicycle in one box in low light (64).
- **Identity errors (probable causes, judged from single images):** players close together, ID 69 to 93 (10); low light, 30 to 76 (21); occlusion, 26 to 90 (33); class change between truck and car, 79 to 3 (44).

Examples (green: label, red: prediction):

| Missed (48) | False positive (46) | Inaccurate box (42) | Identity error (21) |
|---|---|---|---|
| ![Hidden car](../outputs/failures_640/images/048_missed_detection.jpg) | ![Banner as bus](../outputs/failures_640/images/046_false_positive.jpg) | ![Partial box](../outputs/failures_640/images/042_inaccurate_box.jpg) | ![ID changed](../outputs/failures_640/images/021_identity_error.jpg) |

## 4. Improvement: Larger Image Size
Many missed objects were small or far away, so the image size was increased from 640 to 960. The model, tracker, thresholds and frames were unchanged.

| Measure (700 frames) | Before (640) | After (960) |
|---|---:|---:|
| Recall | 19.15% | 29.72% |
| Precision | 88.32% | 85.95% |
| Missed detections | 24,378 | 20,955 |
| False positives | 578 | 1,075 |
| Inaccurate boxes | 192 | 402 |
| Identity errors | 39 | 69 |

Recall increased by 10.57 percentage points, with 3,423 fewer missed detections. The cost was a 2.37-point drop in precision and more errors of the other types. In a short timing run (20 frames per video), the time per frame was similar: 66.9 ms at 640 and 65.9 ms at 960.

## 5. Application Tests
Settings: ONNX FP16 model, BoT-SORT, image size 640, confidence 0.15.

| Video | Frames processed | Objects counted | Throughput |
|---|---|---:|---:|
| Empty scene | 240 of 240 | 0 | 23.99 FPS |
| Motion blur | 464 of 464 | 80 | 13.80 FPS |
| Long duration | 7,758 of 7,758 | 234 | 21.64 FPS |

- **Empty scene:** one false detection (scrap on the ground detected as a person) lasted 5 frames and was removed by the 10-frame minimum filter.
- **Motion blur:** compared with the Module 9 run of the original video, recall fell from 29.6% to 24.4%, precision from 88.8% to 87.4%, detections per frame from 15.9 to 13.5, and average track length from 74.7 to 53.9 frames. The count rose from 72 to 80, which suggests that lost people were counted again with new IDs.
- **Long duration (5 min 10 s):** no visible slowdown in sampled frames. The count was 13 objects per repetition, because IDs changed each time the clip restarted.

## 6. Software Tests
| Test | Result |
|---|---|
| Critical algorithms (IoU, NMS, Soft-NMS, letterbox, coordinate conversion, precision, recall, AP) | 12 of 13 passed, 1 not run (`test_real_image`) |
| Tracker (Kalman filter, association, track lifecycle) | 4 of 4 passed |
| Invalid input (text file renamed to .mp4) | Passed: "Cannot read video" |
| Frame ordering (long video CSV) | Passed: no frame out of order |
| Output writing (empty and long videos) | Passed: 240 and 7,758 frames, same as the input |
| Termination with Ctrl+C | Passed: 16 frames processed, all 16 saved |

## 7. Limitations
- Only the first 100 frames of each VisDrone sequence were used in the failure analysis.
- The empty, blurred and long videos were created from existing videos, not recorded under those conditions.
- Recall is still low at 960, and some VisDrone labels are missing. In case 13 the model correctly found an unlabelled person, so it was not counted among the 15.
- The improvement was measured with the PyTorch model. The application still uses the ONNX model, which is fixed at 640 and must be exported again to use 960.
- In the blur comparison, each blurred frame was matched to the labels of the middle of the seven averaged frames.
- `test_real_image` was not run, because it overwrites image files in the project.

## 8. Conclusion
The application completed all three videos, rejected a corrupted file and stopped safely. The main weakness is missed detections, especially small, distant, hidden, blurred or poorly lit objects. Image size 960 found clearly more objects, with a small loss of precision and more errors of the other types.
