
# Module 9: Software Architecture

## 1. Objective

Build a sequential video pipeline, implement a multithreaded version with bounded queues, and compare throughput, latency, RAM usage and total processing time.

## 2. Sequential Version

`main.py` processes one frame at a time: read, preprocess, detect, track, analyze, draw and save.

The next frame is read only after the current one is finished.

## 3. Multithreaded Version

`main_threaded.py` uses three threads connected by two bounded queues:

```text
Reader -> Read Queue -> Detection, Tracking and Analytics
       -> Write Queue -> Drawing and Recording
```

- **Reader thread:** Reads the video frames.
- **Main thread:** Runs preprocessing, detection, tracking and analytics. Preprocessing is done inside the Ultralytics track call.
- **Writer thread:** Draws the results and saves the video and CSV file.

## 4. Design Decisions

| Requirement | Solution |
|---|---|
| Frame order | One thread per stage and first-in, first-out queues |
| Process all frames | No frame skipping |
| Queue overflow | A full queue makes the previous stage wait; no frame is dropped |
| Memory management | Each queue holds at most 8 frames (`--queue-size`) |
| Synchronization | Thread-safe queues and a shared stop event; `None` marks the end of the video |
| Exceptions | An error in any thread is stored and stops the pipeline |
| Graceful shutdown | On Ctrl+C, queued results are saved before the files are closed |

## 5. Experimental Setup

Both versions processed the same video (464 frames, 1344 x 756, 25 FPS) with YOLO26n ONNX FP16, BoT-SORT, image size 640, confidence 0.15, IoU 0.5 and the same ROI and line.

The runs were done in WSL2, one after the other. RAM was measured with `/usr/bin/time`.

Processing time excludes model loading.

The sequential timer starts after the first frame, while the threaded version runs the model once on a blank image before its timer starts.

## 6. Results

| Measure | Sequential | Multithreaded |
|---|---:|---:|
| Processing time | 38.67 s | 24.29 s |
| Throughput | 11.97 FPS | 19.10 FPS |
| Total time including loading | 81.15 s | 60.37 s |
| Mean detection and tracking latency | 45.4 ms | 45.5 ms |
| Read-to-saved latency | about 84 ms (estimated) | 563.8 ms |
| Peak RAM | 2456 MiB | 2481 MiB |

Both versions gave the same results:

- 72 unique objects.
- 39 in ROI.
- 3 in and 5 out.
- The same event totals.

## 7. Discussion

- **Throughput:** Was about 1.6 times higher because reading, drawing and saving run at the same time as detection.
- **Detection and tracking latency:** Did not change, because the model itself is not faster.
- **Read-to-saved latency:** Each frame takes longer from reading to saving because it waits in the queues. This is the cost of the higher throughput.
- **Peak RAM:** Increased by about 25 MiB (1%), since the queues are bounded.

## 8. Shutdown and Error Testing

| Test | Result |
|---|---|
| Ctrl+C during processing | 63 frames processed, and all 63 were in the video |
| Simulated error in the writer thread | The pipeline stopped, reported the error and closed the files |

## 9. Limitations

- The comparison uses a single run of each version, and timing varies between runs.
- The sequential read-to-saved latency is estimated from its throughput.
- The threaded version is suited to recorded video. The queue waiting time would be a disadvantage for live use.
- The slowest stage depends on the video resolution, as shown in Section 11.

## 10. Conclusion

On the 1344 x 756 video, the multithreaded version produced the same results in about 37% less processing time, with a small increase in RAM. It was also faster on the large video, but gave no benefit on the small one.

The trade-off is a longer delay for each individual frame.

## 11. Performance Profiling

`main.py` uses Python's `cProfile` to create a performance report for each video.

Functions are grouped into simple steps to show which one takes the most time.

| Step | Small video (640x320, 240 frames) | Large video (2688x1512, 233 frames) |
|---|---:|---:|
| AI detection | **4.9 s** | 9.8 s |
| Saving results | 1.4 s | **17.7 s** |
| Tracking | 1.0 s | 4.6 s |
| Reading video | 0.2 s | 1.6 s |

Times are approximate. Startup and small tasks are not shown.

### Sequential and Multithreaded Results by Video Size

| Version | Small video (640x320, 240 frames) | Large video (2688x1512, 233 frames) |
|---|---:|---:|
| Sequential | **9.62 s** | 47.39 s |
| Multithreaded | 10.84 s | **29.04 s** |
| Change | About 13% slower | About 1.6 times faster |

Bold values show the faster version.
Object counts were the same in both versions. Multithreading helped when saving took a large part of the time. For the small video, saving was already fast, so there was no benefit. These are single runs, so small differences may be normal variation.

### Bottleneck

It depends on the video resolution.

AI detection was the slowest step for the small video, and saving results was the slowest for the large one.

Frames are saved at their original size, while the model always uses a 640-pixel input.

### Solution

`main_threaded.py` saves results in a separate thread, so the model does not have to wait for each frame to be saved.
