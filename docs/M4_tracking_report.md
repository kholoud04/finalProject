
# Module 4: Multi-Object Tracking

## 1. Objective

Implement a custom SORT-style tracker and compare it with ByteTrack and BoT-SORT on aerial video sequences.

## 2. Implementation

- **`custom_tracker.py`:** Kalman motion prediction, IoU-based association using the Hungarian algorithm, unique IDs, track confirmation and deletion.
- **`test_tracker.py`:** Four unit tests covering initialization, motion prediction, association and track lifecycle. All four passed.
- **`run_tracker.py`:** Custom tracker and annotated video output.
- **`compare_trackers.py`:** ByteTrack and BoT-SORT video processing.
- **`create_video.py`:** Conversion of ordered image frames to video.
- **`export_tracks.py`:** Exports predicted boxes, identities, confidence scores and classes.
- **`evaluate_tracking.py`:** Calculates tracking metrics with TrackEval.

### Custom SORT Settings

- `max_age = 30`
- `min_hits = 3`
- IoU threshold = 0.3

The tracker retains unmatched tracks temporarily, but only outputs confirmed tracks matched in the current frame.

## 3. Experimental Setup

The pretrained YOLO26n detector was used after the fine-tuned model showed weak detection on the initial overhead traffic video.

All three trackers used the same detector, input resolution (960), confidence threshold (0.15), GPU and six target classes.

ByteTrack and BoT-SORT used their respective default tracker configuration files. Their internal association and filtering differ, so identical detection inputs were not independently verified.

Two labeled sequences from the VisDrone2019 MOT validation set were evaluated:

- `uav0000086_00000_v` (464 frames).
- The second sequence in sorted directory order.

Original frames were used for accuracy evaluation.

VisDrone classes were mapped to YOLO classes, including merging pedestrian/people into person and van into car.

Ignored or out-of-scope annotations were excluded and overlapping predictions were filtered using a custom ignore-region rule.

This is a project-specific evaluation, not an official VisDrone leaderboard result.

## 4. Tracking Evaluation

HOTA, MOTA and IDF1 are percentages (higher is better); ID switches and fragmentations are counts (lower is better).

| Sequence | Tracker | HOTA (%) | MOTA (%) | IDF1 (%) | ID Switches | Fragmentations |
|---|---|---:|---:|---:|---:|---:|
| 1 | Custom SORT | 35.40 | 35.36 | 45.28 | 107 | 446 |
| 1 | ByteTrack | 33.04 | 33.10 | 41.44 | 62 | 198 |
| 1 | BoT-SORT | 33.93 | 33.80 | 42.96 | 57 | 207 |
| 2 | Custom SORT | 33.54 | 27.48 | 38.18 | 177 | 440 |
| 2 | ByteTrack | 28.21 | 23.18 | 31.16 | 132 | 215 |
| 2 | BoT-SORT | 35.04 | 27.00 | 42.25 | 38 | 219 |

## 5. Processing Speed

All three trackers processed the same 464-frame video in this experiment.

| Tracker | Total Time (s) | Processing FPS |
|---|---:|---:|
| Custom SORT | 45.63 | 10.17 |
| ByteTrack | 32.68 | 14.20 |
| BoT-SORT | 30.37 | 15.28 |

These are end-to-end timings, including detection, tracking and video output.

Differences in implementation, logging and initialization may affect timing; this is not an isolated tracker-only benchmark.

## 6. Failure Analysis

The initial overhead traffic video showed missed detections and low-confidence or incorrect classifications.

Switching to pretrained YOLO26n and increasing inference resolution improved visible detection, but small and crowded objects remained challenging.

Custom SORT produced substantially more ID switches and fragmentations than the built-in trackers.

Missed detections, temporary occlusion, class changes and limited IoU-based association are plausible contributors; their individual effects were not isolated experimentally.

## 7. Conclusion

- **Custom SORT:** Achieved the highest MOTA on both sequences and the highest HOTA and IDF1 on the first.
- **BoT-SORT:** Achieved the highest HOTA and IDF1 on the second, the fewest ID switches on both, and the highest measured end-to-end FPS.
- **ByteTrack:** Had the fewest fragmentations on both sequences.

BoT-SORT is selected for subsequent modules because identity stability and processing speed are important for video applications.

The findings are limited to the tested sequences and settings.
