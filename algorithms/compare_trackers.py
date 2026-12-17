from ultralytics import YOLO
import time

video_path = "datasets/visdrone_video.mp4"

for tracker in ["bytetrack.yaml", "botsort.yaml"]:

    model = YOLO("yolo26n.pt")

    start = time.perf_counter()
    frame_count = 0

    results = model.track(
        source=video_path,
        tracker=tracker,
        stream=True,
        persist=True,
        imgsz=960,
        conf=0.15,
        classes=[0, 1, 2, 3, 5, 7],
        device=0,
        save=True,
        verbose=False,
        project="outputs",
        name=tracker.replace(".yaml", "")
    )

    for result in results:
        frame_count += 1

    total_time = time.perf_counter() - start

    print("Tracker:", tracker)
    print("Total Frames:", frame_count)
    print("Processing Time:", total_time)
    print("Processing FPS:", frame_count / total_time)
    print("========================================")