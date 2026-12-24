
# Module 8: Graphical Interface

## 1. Objective

Provide a browser interface for the video application that supports video selection, model and tracker selection, threshold configuration, start/stop controls, result visualization and report export.

## 2. Implementation

The interface is implemented in `gui/app.py` using Streamlit. It does not duplicate the processing code: it runs `main.py` as a separate process with the selected options.

- **Start:** Creates a new output folder and launches `main.py`.
- **Progress:** Reads the frame number, FPS and latency from the process log.
- **Live preview:** `main.py` saves every third annotated frame as `live.jpg`, and the interface refreshes it about every 0.3 seconds.
- **Stop:** Sends an interrupt signal (the same as Ctrl+C), so `main.py` closes its files and saves the partial results.
- **Results:** The output video is converted to H.264 with FFmpeg so that the browser can play it.

The only change to `main.py` was saving the preview image.

## 3. Interface Options

| Option | Description | Default |
|---|---|---|
| Upload video | MP4 or AVI file, up to 200 MB | - |
| Choose a video | MP4 files in the datasets folder | First file |
| Model | YOLO26n ONNX FP16, FP32, INT8, YOLO26n or YOLOv8n PyTorch | ONNX FP16 |
| Tracker | botsort or bytetrack | botsort |
| Confidence | Detection threshold | 0.15 |
| IoU | NMS IoU threshold | 0.5 |
| Min frames | Frames required before an ID is counted | 10 |
| ROI / Line | Optional coordinates X1 Y1 X2 Y2 | Empty |

Settings are disabled while a video is being processed.

**Command used:**

```bash
streamlit run gui/app.py
```

## 4. Result Visualization and Export

During processing, the page shows a progress bar, frame number, FPS, latency and the annotated preview.

After processing, it shows the annotated video, a summary, a chart of objects per class and the event table.

The following results can be downloaded:

- Summary (TXT).
- Events (CSV).
- Tracks (CSV).
- Annotated video (MP4).

Each run is saved in its own folder, `outputs/run_<date>_<time>`, so earlier results are not overwritten.

## 5. Measurements

- **Latency:** The time of the detection and tracking call for one frame. It excludes drawing, saving and reading.
- **FPS:** A rolling average over the last 30 frames and includes drawing, saving the video and preview, and reading the next frame.

## 6. Testing Results

| Test | Result |
|---|---|
| Full run, 464 frames, with ROI and line | Finished: 72 unique objects, 39 in ROI, 3 in and 5 out |
| Comparison with Module 7 | Same counts, longest dwell time and event totals |
| Stop during processing | Stopped by Ctrl+C after 104 frames, with 26 counted objects |
| Stop while libraries were loading | Stopped with no results, because no frame had been processed |
| Uploaded traffic video, 270 frames, ByteTrack | Finished: 5 cars and 2 persons counted |
| Same traffic video with a high confidence threshold | Finished with no counted objects |

At the end of the full run, processing FPS was 11.0 and latency was 54.3 ms.

These are observations from the end of a single run, not a controlled benchmark.

## 7. Problems and Solutions

- **Browser playback:** The output video uses the mp4v codec, which browsers may not play. It is converted to H.264.
- **Results hidden after Stop:** The interface first treated a stopped run as failed because of its exit code. It now checks that the final summary and event file were written.
- **Preview read error:** The interface sometimes read `live.jpg` while it was being replaced. The error is now handled and the image appears at the next refresh.

## 8. Limitations

- The live preview shows selected frames and is not smooth playback.
- Stop ends the run. Pause and resume are not available in the interface.
- ROI and line coordinates are typed manually and must fit the video resolution.
- The Stop button was tested in WSL2 only and is not expected to work when the interface runs directly on Windows.
- Many vehicles in the aerial traffic video were not detected, so the count is not the real number of vehicles.
- The fine-tuned model is not listed because the class filter in `main.py` uses COCO class IDs, which would exclude its motorcycle class.
- The custom SORT tracker from Module 4 is not available.

## 9. Conclusion

The interface provides all the required controls and reproduced the Module 7 results on the same video and settings.

It makes the application usable without the command line and keeps the results of interrupted runs.

Counting accuracy still depends on the detector and tracker, as discussed in Module 7.
