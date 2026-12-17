from ultralytics import YOLO
from custom_tracker import CustomSORT
from pathlib import Path
import cv2
import numpy as np
import csv

sequences = Path(
    "datasets/VisDrone2019-MOT-val/VisDrone2019-MOT-val/sequences"
)

sequence = sorted(p for p in sequences.iterdir() if p.is_dir())[1]
images = sorted(sequence.glob("*.jpg"))

output = Path("outputs/tracking_predictions_2")
output.mkdir(parents=True, exist_ok=True)

settings = dict(
    imgsz=960,
    conf=0.15,
    classes=[0, 1, 2, 3, 5, 7],
    device=0,
    verbose=False
)

for name in ["custom_sort", "bytetrack", "botsort"]:

    model = YOLO("yolo26n.pt")

    if name == "custom_sort":
        tracker = CustomSORT(
            max_age=30,
            min_hits=3,
            iou_threshold=0.3
        )

    with open(output / f"{name}.txt", "w") as f:

        writer = csv.writer(f)

        for frame_id, image in enumerate(images, start=1):

            frame = cv2.imread(str(image))

            if name == "custom_sort":

                result = model.predict(frame, **settings)[0]

                detections = np.column_stack((
                    result.boxes.xyxy.cpu().numpy(),
                    result.boxes.conf.cpu().numpy(),
                    result.boxes.cls.cpu().numpy()
                ))

                tracks = tracker.update(detections)

                for track in tracks:

                    x1, y1, x2, y2 = track["box"]

                    writer.writerow([
                        frame_id,
                        track["track_id"],
                        x1, y1,
                        x2 - x1, y2 - y1,
                        track["confidence"],
                        track["class_id"]
                    ])

            else:

                result = model.track(
                    frame,
                    persist=True,
                    tracker=f"{name}.yaml",
                    **settings
                )[0]

                if result.boxes.id is None:
                    continue

                for box in result.boxes:

                    x1, y1, x2, y2 = box.xyxy[0].tolist()

                    writer.writerow([
                        frame_id,
                        int(box.id.item()),
                        x1, y1,
                        x2 - x1, y2 - y1,
                        box.conf.item(),
                        int(box.cls.item())
                    ])

    print(name, "saved successfully")