from scipy.optimize import linear_sum_assignment   #Hungarian algorithm
from detection_algorithms import calculate_iou

import numpy as np

# Estimating and correcting the object's position
class KalmanFilter:

    def __init__(self, box):

        x1, y1, x2, y2 = box

        cx = (x1 + x2) / 2
        cy = (y1 + y2) / 2
        w = x2 - x1
        h = y2 - y1

        # State vector
        self.x = np.array([
            cx, cy, w, h, 0, 0, 0, 0
        ], dtype=float)

        # State transition matrix
        self.F = np.eye(8)
        self.F[:4, 4:] = np.eye(4)

        # Measurement matrix
        self.H = np.zeros((4, 8))
        self.H[:, :4] = np.eye(4)

        # Initial uncertainty
        self.P = np.diag([10]*4 + [100]*4).astype(float)

        # Process noise
        self.Q = np.eye(8)

        # Measurement noise
        self.R = np.eye(4) * 4


    def predict(self):

        self.x = self.F @ self.x

        self.P = self.F @ self.P @ self.F.T + self.Q

        return self.get_box()


    def update(self, box):

        x1, y1, x2, y2 = box

        z = np.array([
            (x1 + x2) / 2,
            (y1 + y2) / 2,
            x2 - x1,
            y2 - y1
        ])

        y = z - self.H @ self.x

        S = self.H @ self.P @ self.H.T + self.R

        K = np.linalg.solve(S, self.H @ self.P).T   # Kalman Gain

        self.x = self.x + K @ y  #It effectively corrects the body's condition.

        I = np.eye(8)

        A = I - K @ self.H

        self.P = A @ self.P @ A.T + K @ self.R @ K.T

        return self.get_box()   #Body position after correction


    def get_box(self):   #from [cx, cy, w, h]  to  [x1, y1, x2, y2]

        cx, cy, w, h = self.x[:4]

        w = max(1, w)
        h = max(1, h)

        return np.array([
            cx - w / 2,
            cy - h / 2,
            cx + w / 2,
            cy + h / 2
        ])


#Determining which detection belongs to which track
#IoU + Hungarian
def associate_detections(track_boxes, detection_boxes,   #الصناديق المتوقعة من Kalman     #	الصناديق المكتشفة من YOLO
                         threshold=0.3,
                         track_classes=None,  #	أنواع الأجسام القديمة
                         detection_classes=None): #أنواع الأجسام المكتشفة
    n_tracks = len(track_boxes)
    n_detections = len(detection_boxes)

    if n_tracks == 0 or n_detections == 0:
        return [], list(range(n_tracks)), list(range(n_detections))

    iou_matrix = np.zeros((n_tracks, n_detections))

    for i in range(n_tracks):

        for j in range(n_detections):

            iou_matrix[i, j] = calculate_iou(
                track_boxes[i], detection_boxes[j]
            )

    # Convert IoU into matching cost
    cost_matrix = 1 - iou_matrix



    # Reject invalid matches
    valid = iou_matrix >= threshold
    if track_classes is not None and detection_classes is not None:
        valid &= (
            np.array(track_classes)[:, None] ==
            np.array(detection_classes)[None, :]
        )
    cost_matrix[~valid] = min(n_tracks, n_detections) + 1



    rows, cols = linear_sum_assignment(cost_matrix)

    matches = []

    for i, j in zip(rows, cols):

        if valid[i, j]:
            matches.append((int(i), int(j)))

    matched_tracks = {i for i, j in matches}
    matched_detections = {j for i, j in matches}

    unmatched_tracks = [
        i for i in range(n_tracks)
        if i not in matched_tracks
    ]

    unmatched_detections = [
        j for j in range(n_detections)
        if j not in matched_detections
    ]

    return matches, unmatched_tracks, unmatched_detections


#Storing information for a single body
#KalmanFilter
class Track:

    def __init__(self, detection, track_id):

        self.track_id = track_id

        self.kf = KalmanFilter(detection[:4])

        self.confidence = float(detection[4])
        self.class_id = int(detection[5])

        self.age = 1        #عدد الفريمات منذ إنشاء الجسم
        self.hits = 1       #عدد الاكتشافات الناجحة للجسم
        self.missed = 0     #عدد الفريمات المتتالية التي فُقد فيها الجسم


    def predict(self):

        self.age += 1
        self.missed += 1

        return self.kf.predict()


    def update(self, detection):

        self.kf.update(detection[:4])

        self.confidence = float(detection[4])

        self.hits += 1
        self.missed = 0


#إدارة جميع الأجسام وتنظيم الخوارزميات السابقة
class CustomSORT:

    def __init__(self, max_age=30,
                 min_hits=3, iou_threshold=0.3):

        self.tracks = []

        self.next_id = 1

        self.max_age = max_age   #	الاحتفاظ بالجسم خلال 30 فريمًا مفقودًا متتاليًا
        self.min_hits = min_hits  #	اكتشاف الجسم بنجاح 3 مرات على الأقل قبل إظهاره
        self.iou_threshold = iou_threshold  #	أقل نسبة IoU مسموحة لربط جسمين


    def update(self, detections):

        # Predict existing track positions

        predicted_boxes = [
            track.predict() for track in self.tracks
        ]

        detection_boxes = [
            det[:4] for det in detections
        ]

        track_classes = [
            track.class_id for track in self.tracks
        ]

        detection_classes = [
            int(det[5]) for det in detections
        ]

        # Associate detections with existing tracks

        matches, unmatched_tracks, unmatched_detections = (
            associate_detections(
                predicted_boxes,
                detection_boxes,
                self.iou_threshold,
                track_classes,
                detection_classes
            )
        )

        # Update matched tracks

        for track_idx, det_idx in matches:

            self.tracks[track_idx].update(
                detections[det_idx]
            )

        # Initialize new tracks

        for det_idx in unmatched_detections:

            new_track = Track(
                detections[det_idx],
                self.next_id
            )

            self.tracks.append(new_track)

            self.next_id += 1

        # Delete expired tracks

        self.tracks = [
            track for track in self.tracks
            if track.missed <= self.max_age
        ]

        # Return confirmed and currently detected tracks

        results = []

        for track in self.tracks:

            if track.hits >= self.min_hits and track.missed == 0:

                results.append({
                    "track_id": track.track_id,
                    "box": track.kf.get_box(),
                    "class_id": track.class_id,
                    "confidence": track.confidence
                })

        return results