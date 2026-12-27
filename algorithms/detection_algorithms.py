import numpy as np
##"IoU==================================================================")

def calculate_iou(box1, box2):

    box1 = np.array(box1, dtype=float)
    box2 = np.array(box2, dtype=float)

    w = max(0, min(box1[2], box2[2]) - max(box1[0], box2[0]))
    h = max(0, min(box1[3], box2[3]) - max(box1[1], box2[1]))

    intersection = w * h

    area1 = (box1[2] - box1[0]) * (box1[3] - box1[1])
    area2 = (box2[2] - box2[0]) * (box2[3] - box2[1])

    union = area1 + area2 - intersection

    if union == 0:
        return 0.0

    return intersection / union

##"NMS====================================================================")


def calculate_nms(boxes, scores, threshold=0.5):

    boxes = np.array(boxes, dtype=float)
    scores = np.array(scores, dtype=float)

    indices = np.argsort(scores)[::-1]

    keep = []

    while len(indices) > 0:

        current = indices[0]
        keep.append(int(current))

        remaining = []

        for i in indices[1:]:

            iou = calculate_iou(boxes[current], boxes[i])

            if iou <= threshold:
                remaining.append(i)

        indices = remaining

    return keep

##"letterBoxing====================================================================")
##Change the image size

def letterbox(image, new_shape=(640, 640)):

    h, w = image.shape[:2]
    new_h, new_w = new_shape

    scale = min(new_w / w, new_h / h)

    resized_w = max(1, round(w * scale))
    resized_h = max(1, round(h * scale))

    # Resize using Nearest Neighbor
    x = np.arange(resized_w) * w // resized_w
    y = np.arange(resized_h) * h // resized_h

    resized = image[y[:, None], x]

    # Calculate padding
    top = (new_h - resized_h) // 2
    left = (new_w - resized_w) // 2

    # Create background
    output = np.full(
        (new_h, new_w, image.shape[2]),
        114,
        dtype=image.dtype
    )

    # Place resized image inside the background
    output[top:top + resized_h, left:left + resized_w] = resized

    return output

##Box conversion==========================================================


def xyxy_to_xywh(box):
    x1, y1, x2, y2 = box

    w = x2 - x1
    h = y2 - y1

    return np.array([x1, y1, w, h])


def xywh_to_xyxy(box):
    x, y, w, h = box

    return np.array([x, y, x + w, y + h])


def xyxy_to_normalized(box, W, H):
    x1, y1, x2, y2 = box

    cx = (x1 + x2) / 2
    cy = (y1 + y2) / 2

    w = x2 - x1
    h = y2 - y1

    return np.array([cx/W, cy/H, w/W, h/H])


def normalized_to_xyxy(box, W, H):
    cx, cy, w, h = box

    x1 = (cx - w/2) * W
    y1 = (cy - h/2) * H
    x2 = (cx + w/2) * W
    y2 = (cy + h/2) * H

    return np.array([x1, y1, x2, y2])


#Precision / recall==================================================

#Comparing the boxes predicted by the model with the real boxes
def match_predictions(boxes, scores, ground_truth, threshold=0.5):

    indices = np.argsort(-np.array(scores))

    matched = set()
    tp = []
    fp = []

    for i in indices:

        best_iou = 0
        best_gt = -1

        for j in range(len(ground_truth)):

            if j in matched:
                continue

            iou = calculate_iou(boxes[i], ground_truth[j])

            if iou > best_iou:
                best_iou = iou
                best_gt = j

        if best_iou >= threshold and best_gt != -1:

            matched.add(best_gt)
            tp.append(1)
            fp.append(0)

        else:
            tp.append(0)
            fp.append(1)

    return np.array(tp), np.array(fp)

#TP FP FN
def calculate_precision_recall(boxes, scores, ground_truth,
                               threshold=0.5):

    tp, fp = match_predictions(
        boxes, scores, ground_truth, threshold
    )

    TP = np.sum(tp)
    FP = np.sum(fp)
    FN = len(ground_truth) - TP

    precision = TP / (TP + FP) if TP + FP > 0 else 0
    recall = TP / (TP + FN) if TP + FN > 0 else 0

    return precision, recall


#AP=====================================================================


def calculate_ap(boxes, scores, ground_truth, threshold=0.5):

    tp, fp = match_predictions(
        boxes, scores, ground_truth, threshold
    )

    if len(ground_truth) == 0 or len(tp) == 0:
        return 0.0

    cumulative_tp = np.cumsum(tp)
    cumulative_fp = np.cumsum(fp)

    precision = cumulative_tp / (cumulative_tp + cumulative_fp)
    recall = cumulative_tp / len(ground_truth)

    # Group predictions with equal confidence
    sorted_scores = np.sort(scores)[::-1]

    indices = np.append(
        np.where(np.diff(sorted_scores) != 0)[0],
        len(scores) - 1
    )

    precision = precision[indices]
    recall = recall[indices]

    recall = np.concatenate(([0], recall))

    ap = np.sum(np.diff(recall) * precision)

    return ap


#Soft-NMS =====================================================================


def calculate_soft_nms(boxes, scores, threshold=0.5,
                       score_threshold=0.1):

    boxes = np.array(boxes, dtype=float)
    scores = np.array(scores, dtype=float).copy()

    indices = list(range(len(boxes)))

    keep = []
    updated_scores = []

    while len(indices) > 0:

        current = max(indices, key=lambda i: scores[i])

        if scores[current] < score_threshold:
            break

        keep.append(current)
        updated_scores.append(scores[current])

        indices.remove(current)

        for i in indices:

            iou = calculate_iou(boxes[current], boxes[i])

            if iou > threshold:
                scores[i] = scores[i] * (1 - iou)

    return keep, updated_scores