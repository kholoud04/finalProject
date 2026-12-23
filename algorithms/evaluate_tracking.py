from pathlib import Path
import numpy as np
from trackeval.metrics import HOTA, CLEAR, Identity            #MOTA, ID Switches, Fragmentations     #IDF1 


sequences = Path(
    "datasets/VisDrone2019-MOT-val/VisDrone2019-MOT-val/sequences"
)

sequence = sorted(p for p in sequences.iterdir() if p.is_dir())[1]

gt_path = sequences.parent / "annotations" / f"{sequence.name}.txt"

pred_dir = Path("outputs/tracking_predictions_2")

total_frames = len(list(sequence.glob("*.jpg")))



gt = np.loadtxt(gt_path, delimiter=",", ndmin=2)



# VisDrone classes -> Pretrained YOLO classes

class_map = {
    1: 0,    # pedestrian
    2: 0,    # people
    3: 1,    # bicycle
    4: 2,    # car
    5: 2,    # van
    6: 7,    # truck
    9: 5,    # bus
    10: 3    # motorcycle
}


def overlap(a, b, ioa=False):

    left = np.maximum(a[:, None, :2], b[None, :, :2])

    right = np.minimum(
        a[:, None, :2] + a[:, None, 2:],
        b[None, :, :2] + b[None, :, 2:]
    )

    intersection = np.maximum(right - left, 0).prod(axis=2)

    area_a = a[:, 2] * a[:, 3]
    area_b = b[:, 2] * b[:, 3]

    if ioa:
        denominator = area_b[None, :]
    else:
        denominator = (
            area_a[:, None] + area_b[None, :] - intersection
        )

    return np.divide(
        intersection, denominator,
        out=np.zeros_like(intersection),
        where=denominator > 0
    )


for name in ["custom_sort", "bytetrack", "botsort"]:

    pred = np.loadtxt(
        pred_dir / f"{name}.txt",
        delimiter=",",
        ndmin=2
    )

    gt_ids = []
    tracker_ids = []
    similarities = []

    for frame in range(1, total_frames + 1):

        g = gt[gt[:, 0] == frame]
        p = pred[pred[:, 0] == frame]

        valid = (g[:, 6] == 1) & np.isin(
            g[:, 7], list(class_map)
        )

        ignored = g[~valid]
        g = g[valid]

        gt_classes = np.array([
            class_map[int(c)] for c in g[:, 7]
        ])

        sim = overlap(g[:, 2:6], p[:, 2:6])

        # Match objects of the same class only

        sim *= gt_classes[:, None] == p[None, :, 7]

        # Remove predictions in ignored regions

        if len(ignored) and len(p):

            ignored_mask = (
                overlap(ignored[:, 2:6], p[:, 2:6], ioa=True)
                >= 0.5
            ).any(axis=0)

            valid_match = (sim >= 0.5).any(axis=0)

            keep = ~ignored_mask | valid_match

            p = p[keep]
            sim = sim[:, keep]

        gt_ids.append(g[:, 1].astype(int))
        tracker_ids.append(p[:, 1].astype(int))
        similarities.append(sim)

    unique_gt = np.unique(np.concatenate(gt_ids))
    unique_pred = np.unique(np.concatenate(tracker_ids))

    data = {
        "num_timesteps": total_frames,
        "num_gt_ids": len(unique_gt),
        "num_tracker_ids": len(unique_pred),
        "num_gt_dets": sum(map(len, gt_ids)),
        "num_tracker_dets": sum(map(len, tracker_ids)),
        "gt_ids": [
            np.searchsorted(unique_gt, ids) for ids in gt_ids
        ],
        "tracker_ids": [
            np.searchsorted(unique_pred, ids) for ids in tracker_ids
        ],
        "similarity_scores": similarities
    }

    hota = HOTA().eval_sequence(data)

    clear = CLEAR({
        "THRESHOLD": 0.5,
        "PRINT_CONFIG": False
    }).eval_sequence(data)

    identity = Identity({
        "THRESHOLD": 0.5,
        "PRINT_CONFIG": False
    }).eval_sequence(data)

    print("==========", name, "==========")
    print("HOTA:", np.mean(hota["HOTA"]) * 100)
    print("MOTA:", clear["MOTA"] * 100)
    print("IDF1:", identity["IDF1"] * 100)
    print("ID Switches:", clear["IDSW"])
    print("Fragmentations:", clear["Frag"])
    print()