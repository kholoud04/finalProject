
# Module 6: Video Processing Application

## 1. Objective

Provide a configurable command-line application that processes a local video with a selected model, tracker, thresholds and output options, and saves an annotated video and structured results.

## 2. Implementation

The application is implemented in `main.py` using argparse, OpenCV and Ultralytics.

- **Input validation:** Checks the video and model paths, the confidence and IoU ranges, and that the first frame can be read.
- **Detection and tracking:** Runs the selected model and tracker on each frame, keeping track identities between frames.
- **Visualization:** Draws bounding boxes, class labels, confidence, track IDs, trajectories, processing FPS and latency.
- **Output:** Saves a CSV file and, when requested, an annotated MP4 video.
- **Control:** Optional display window with start, pause and quit keys, and graceful termination.

## 3. Command-Line Options

| Option | Description | Default |
|---|---|---|
| `--source` | Input video path | Required |
| `--model` | Model path | Required |
| `--tracker` | botsort or bytetrack | botsort |
| `--conf` | Confidence threshold | 0.15 |
| `--iou` | NMS IoU threshold | 0.5 |
| `--imgsz` | Inference image size | 640 |
| `--output-dir` | Output folder | outputs |
| `--save-video` | Save the annotated video | Off |
| `--show` | Open the display window | Off |

Default values are read from `configs/default.yaml`; command-line options override them.

**Command used:**

```bash
python main.py --source datasets/visdrone_video.mp4 --model yolo26n_fp16.onnx --tracker botsort --conf 0.15 --iou 0.5 --imgsz 640 --save-video
```

## 4. Experimental Setup

The ONNX FP16 model was used because it was selected in Module 5, and BoT-SORT because it was selected in Module 4.

The test video contains 464 frames at 1344 x 756 and 25 FPS. The same six target classes as in the previous modules were used. The application was run in WSL2.

The confidence threshold was set to 0.15 after a visual comparison with 0.4. The lower value detected more small and distant people in the inspected frame, but higher track ID numbers also appeared, indicating that more tracks were created.

## 5. Visualization and Measurements

- **Trajectories:** Connect the last 30 recorded box centers of each track. They show movement in image coordinates, so camera motion can also produce a trajectory for a stationary person.
- **Latency:** The time of the detection and tracking call for one frame.
- **Processing FPS:** A rolling average over the last 30 frames, including inference, drawing, video writing and reading the next frame. It is separate from the playback FPS of the video.

## 6. Output Files

- `<video>_<tracker>.mp4`: Annotated video with the source resolution and playback FPS.
- `<video>_<tracker>.csv`: One row per tracked object per frame, with the following columns:
  - frame
  - track_id
  - class
  - confidence
  - x1
  - y1
  - x2
  - y2

Running the same video and tracker again overwrites the previous files.

## 7. Testing Results

| Test | Result |
|---|---|
| Full video | Status: finished, 464 frames processed |
| Ctrl+C during processing | Status: stopped by Ctrl+C, 85 frames processed |
| Output of an interrupted run | 196 readable video frames, matching 196 frames in the CSV |
| Output video properties | 1344 x 756 at 25 FPS, same as the source |
| Display window | Opened and showed the start screen |
| Wrong video path | Clear error message, the program exits |
| S / P / Q keys | Start, pause/resume and quit worked |

At the end of the full run, processing FPS was approximately 18.8 and the displayed latency values were between 33.8 and 44.4 ms.

These are observations from the last frames of a single run, not an average over the whole video or a controlled benchmark.

## 8. Problems and Solutions

The display window initially failed in WSL because the `libSM` and `libICE` system libraries were missing.

Installing `libsm6` and `libice6` solved the problem.

The window is optional, so the application can also run without a display.

## 9. Portability

Input, model and output locations are provided from the command line.

The processing device is not fixed in the code and is selected automatically by Ultralytics.

CPU-only execution was not tested.

## 10. Limitations

- The exported ONNX model has a fixed 640 x 640 input, so another image size requires a new export.
- Small and distant people were still missed in the inspected frame.
- The custom SORT tracker from Module 4 is not available in this application.
- The target classes are fixed in the code.
- The display window should be closed with the Q key rather than the window close button.

## 11. Conclusion

The application processed the complete test video and produced an annotated video and structured tracking results while preserving the source resolution and playback FPS.

Processing was slower than the 25 FPS playback rate in the observed run, so real-time processing was not achieved with these settings.

Results are limited to the tested video, hardware and settings.
