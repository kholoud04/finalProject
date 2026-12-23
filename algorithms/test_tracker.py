import unittest
import numpy as np
from custom_tracker import KalmanFilter
from custom_tracker import associate_detections
from custom_tracker import CustomSORT


# ================= Kalman Filter =================

class TestKalmanFilter(unittest.TestCase):

    def test_initialization(self):  #تأكد أن الصندوق الذي يرجعه Kalman Filter بعد تهيئته يطابق الصندوق الذي أعطيناه إياه

        box = [100, 100, 200, 200]

        kf = KalmanFilter(box)

        np.testing.assert_allclose(kf.get_box(), box)


    def test_motion_prediction(self):

        kf = KalmanFilter([100, 100, 200, 200])

        kf.predict()
        kf.update([110, 100, 210, 200])

        kf.predict()
        kf.update([120, 100, 220, 200])

        predicted_box = kf.predict()

        expected_box = [130, 100, 230, 200]

        print("Predicted Box:", predicted_box)
        print("Expected Box:", expected_box)

        np.testing.assert_allclose(
            predicted_box, expected_box, atol=3
        )


# ================= Association =================

class TestAssociation(unittest.TestCase):  #IoU وHungarian Assignment

    def test_association(self):

        track_boxes = [
            [100, 100, 200, 200],
            [300, 300, 400, 400],
            [500, 500, 600, 600]
        ]

        detection_boxes = [
            [310, 300, 410, 400],
            [110, 100, 210, 200],
            [700, 700, 800, 800]
        ]

        matches, unmatched_tracks, unmatched_detections = (
            associate_detections(
                track_boxes, detection_boxes
            )
        )

        print("Matches:", matches)
        print("Unmatched Tracks:", unmatched_tracks)
        print("Unmatched Detections:", unmatched_detections)

        self.assertEqual(matches, [(0, 1), (1, 0)])
        self.assertEqual(unmatched_tracks, [2])
        self.assertEqual(unmatched_detections, [2])


# ================= Custom SORT =================

class TestCustomSORT(unittest.TestCase):

    def test_tracking(self):

        tracker = CustomSORT(
            max_age=2,
            min_hits=2,
            iou_threshold=0.3
        )

        frame1 = [
            [100, 100, 200, 200, 0.95, 1]
        ]

        frame2 = [
            [110, 100, 210, 200, 0.92, 1]
        ]

        result1 = tracker.update(frame1)
        result2 = tracker.update(frame2)

        self.assertEqual(len(result1), 0)
        self.assertEqual(result2[0]["track_id"], 1)

        print("Frame 2 ID:", result2[0]["track_id"])

        # Missing detection
        tracker.update([])

        # Object appears again
        frame4 = [
            [130, 100, 230, 200, 0.90, 1]
        ]

        result4 = tracker.update(frame4)

        print("Frame 4 ID:", result4[0]["track_id"])

        self.assertEqual(result4[0]["track_id"], 1)

        # Object disappears permanently
        for _ in range(3):
            tracker.update([])

        self.assertEqual(len(tracker.tracks), 0)

        print("Expired track deleted successfully")


# ================= Run All Tests =================

if __name__ == "__main__":
    unittest.main(verbosity=2)