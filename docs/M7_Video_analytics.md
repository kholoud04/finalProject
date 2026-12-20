Module 7: Video Analytics
1. Objective
Extend the video application with object counting, regions of interest, line crossing, movement direction, dwell time, trajectories and event logging, and analyze the errors caused by ID switches.
2. Implementation
All features are implemented in main.py and use the track IDs produced by the tracker.
- Unique and per-class counting: each track ID is counted once, after it appears in at least 10 frames (--min-frames).
- Movement direction: compares the first and last of up to 30 recent box centers. Output is left, right, up, down or still, in image coordinates.
- Region of interest: one rectangle set with --roi X1 Y1 X2 Y2.
- Dwell time: number of frames in which the bottom center of the box is inside the region, divided by the video FPS. Repeated visits are added together.
- Line crossing: one line set with --line X1 Y1 X2 Y2. A crossing is recorded when the bottom center moves from one side to the other through the line segment.
- Event logging: counted, roi_enter, roi_exit and line_cross events are saved to a CSV file with frame, time, track ID, class and detail.
3. Preventing Duplicate Counts
- Each track ID is counted only once.
- IDs seen in fewer than 10 frames are excluded from the final counts and the event log.
- Each ID is counted only once for line crossing.
These rules prevent repeated counts of the same ID. They cannot prevent duplicates when one person receives a new ID.
4. Experimental Setup
The first VisDrone2019 MOT validation sequence (uav0000086_00000_v, 464 frames, 1344 x 756, 25 FPS) was processed with YOLO26n ONNX FP16, BoT-SORT, image size 640, confidence 0.15 and IoU threshold 0.5.

Command used:
python main.py --source datasets/visdrone_video.mp4 --model yolo26n_fp16.onnx --tracker botsort --conf 0.15 --iou 0.5 --imgsz 640 --save-video --roi 500 300 1100 650 --line 700 250 700 700
5. Results
| Measure | Result |
|---|---|
| Track IDs before filtering | 99 |
| Unique objects counted | 72 (all person) |
| Objects in ROI | 39 |
| Longest dwell time | 12.9 s (ID 32) |
| Line crossings | 3 in, 5 out |
| Logged events | 72 counted, 43 roi_enter, 9 roi_exit, 8 line_cross |

The event totals agree with the counters: 72 counted events and 8 line-crossing events.
6. ID Switch Error Analysis
The saved tracks were compared with the VisDrone ground truth. Pedestrian and people annotations were merged into person, and boxes were matched one-to-one in each frame with a minimum IoU of 0.5. This is a project-specific analysis, not an official benchmark result.

| Measure | Result |
|---|---|
| Ground-truth person identities | 79 |
| Detection recall | 29.7% |
| Detection precision | 88.8% |
| ID switches | 71 |
| Counted IDs | 72 |
| Distinct people behind the counted IDs | 31 |
| Duplicate IDs | 36 |
| Counted IDs not matched to any person | 5 |
| People not represented in the count | 48 |

The count of 72 is close to 79, but this is a coincidence of two opposite errors: duplicate IDs increase the count and missed people reduce it. For example, one person present in all 464 frames received six counted IDs: 5, 55, 118, 150, 362 and 478.

In 67 of the 71 switches, the person was unmatched for at least one frame before the new ID appeared, which suggests that missed detections are a major contributor.

Effect on the analytics, using ground-truth identities with at least 10 frames:
|       Measure             | Application | Ground truth |
|                           |             |              |
|  Identities in ROI        |     39      |              |
| Mean dwell time           |    2.4 s    |    13.5 s    |
| Line crossings (in / out) | 3 / 5       |     3 / 8    |

A new ID restarts the dwell time, so one long visit is divided into several short ones. The person mainly tracked as ID 32 was inside the region for 18.6 s according to the ground truth, but the application reported 12.9 s. Also, 34 of the 43 region entries had no exit event; in 28 of these, the ID was last seen before the final five frames.
7. Effect of the Minimum Frame Rule
| Minimum frames | Counted IDs |
|                |             |
|       1        |      99     |
|       5        |      81     |
|       10       |      72     |
|       25       |      57     |
|       50       |      38     |

A higher value removes short tracks but can also remove real people. The total count alone cannot show which value is best.
8. Limitations
- Small and distant people are often missed.
- The camera moves while the region and line are fixed on the screen, so camera motion can create direction, region and line events for stationary people.
- One rectangular region and one line are supported per run.
- If an ID disappears inside the region, no exit event is logged.
- Results are from one video with people only, so per-class counting was not tested with several classes.
- Physical speed and distance are outside the scope because they require camera calibration.
9. Conclusion
All required analytics features were implemented and their events were logged. The ground-truth comparison showed that the unique count is not reliable as a number of real people in this crowded aerial video, because of missed detections and ID changes. Region and dwell-time results are affected by the same errors. The analytics are expected to be more reliable with a fixed camera and larger, clearly visible objects, but this was not tested.