#Converting VisDrone frames into a video
import cv2
from pathlib import Path

sequences = Path("datasets/VisDrone2019-MOT-val/VisDrone2019-MOT-val/sequences")

sequence = sorted(p for p in sequences.iterdir() if p.is_dir())[0]

images = sorted(sequence.glob("*.jpg"))

frame = cv2.imread(str(images[0]))
h, w = frame.shape[:2]

writer = cv2.VideoWriter(
    "datasets/visdrone_video.mp4",
    cv2.VideoWriter_fourcc(*"mp4v"),
    25,
    (w, h)
)

for image in images:
    frame = cv2.imread(str(image))
    writer.write(frame)

writer.release()

print("Sequence:", sequence.name)
print("Total Frames:", len(images))
print("Video saved successfully")