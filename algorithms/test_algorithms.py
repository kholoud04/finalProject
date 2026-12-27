import unittest
import torch
from pathlib import Path

##"IoU==================================================================")
from torchvision.ops import box_iou
from detection_algorithms import calculate_iou

class TestIoU(unittest.TestCase):

    #تداخل جزئي
    def test_iou(self):

        box1 = [100, 100, 200, 200]
        box2 = [110, 110, 210, 210]

        my_iou = calculate_iou(box1, box2)

        reference_iou = box_iou(
            torch.tensor([box1], dtype=torch.float32),
            torch.tensor([box2], dtype=torch.float32)
        ).item()

        print("My IoU:", my_iou)
        print("Reference IoU:", reference_iou)

            #بتتأكد إن قيمتين متساويتين تقريباً
        self.assertAlmostEqual(my_iou, reference_iou, places=6)
    #تطابق كامل
    def test_identical(self):
        self.assertAlmostEqual(
            calculate_iou([0, 0, 100, 100], [0, 0, 100, 100]),
            1.0
        )
    #عدم وجود تداخل
    def test_no_overlap(self):
        self.assertAlmostEqual(
            calculate_iou([0, 0, 100, 100], [200, 200, 300, 300]),
            0.0
        )


##"NMS====================================================================")


from torchvision.ops import nms
from detection_algorithms import calculate_nms

class TestNMS(unittest.TestCase):

    def test_nms(self):

        boxes = [
            [100, 100, 200, 200],
            [105, 105, 195, 195],
            [300, 300, 400, 400]
        ]

        scores = [0.95, 0.85, 0.75]

        my_nms = calculate_nms(boxes, scores, 0.5)

        reference_nms = nms(
            torch.tensor(boxes, dtype=torch.float32),
            torch.tensor(scores, dtype=torch.float32),
            0.5
        ).tolist()

        print("My NMS:", my_nms)
        print("Reference NMS:", reference_nms)

        self.assertEqual(my_nms, reference_nms)



##"letterBoxing====================================================================")


import numpy as np
import cv2
from ultralytics.data.augment import LetterBox
from detection_algorithms import letterbox


class TestLetterbox(unittest.TestCase):

    def test_letterbox(self):

        image = np.random.default_rng(42).integers(
            0, 256, (640, 1280, 3), dtype=np.uint8
        )

        my_image = letterbox(image, (640, 640))

        reference = LetterBox(
            new_shape=(640, 640),
            auto=False,
            interpolation=cv2.INTER_NEAREST
        )

        reference_image = reference(image=image)

        print("My Shape:", my_image.shape)
        print("Reference Shape:", reference_image.shape)

        self.assertEqual(my_image.shape, (640, 640, 3))

        np.testing.assert_array_equal(
            my_image, reference_image
        )


##Box conversion================================================================



from torchvision.ops import box_convert

from detection_algorithms import (
    xyxy_to_xywh,
    xywh_to_xyxy,
    xyxy_to_normalized,
    normalized_to_xyxy
)

class TestBoxConversion(unittest.TestCase):

    def test_xyxy_to_xywh(self):
        box = [100, 100, 200, 200]

        my_box = xyxy_to_xywh(box)

        reference = box_convert(
            torch.tensor([box], dtype=torch.float32),
            "xyxy", "xywh"
        )[0].numpy()

        print("My XYWH:", my_box)
        print("Reference XYWH:", reference)

        np.testing.assert_allclose(my_box, reference)


    def test_xywh_to_xyxy(self):
        box = [100, 100, 100, 100]

        my_box = xywh_to_xyxy(box)

        reference = box_convert(
            torch.tensor([box], dtype=torch.float32),
            "xywh", "xyxy"
        )[0].numpy()

        np.testing.assert_allclose(my_box, reference)


    def test_normalized(self):
        box = [100, 100, 200, 200]
        W, H = 640, 640

        my_box = xyxy_to_normalized(box, W, H)

        reference = box_convert(
            torch.tensor([box], dtype=torch.float32),
            "xyxy", "cxcywh"
        )[0].numpy()

        reference = reference / np.array([W, H, W, H])

        print("My Normalized:", my_box)
        print("Reference Normalized:", reference)

        np.testing.assert_allclose(my_box, reference)


    def test_normalized_to_xyxy(self):
        box = [0.234375, 0.234375, 0.15625, 0.15625]

        my_box = normalized_to_xyxy(box, 640, 640)

        pixels = np.array(box) * 640

        reference = box_convert(
            torch.tensor(np.array([pixels]), dtype=torch.float32),
            "cxcywh", "xyxy"
        )[0].numpy()

        np.testing.assert_allclose(my_box, reference)

#Precision / recall==================================================
from sklearn.metrics import precision_score, recall_score

from detection_algorithms import (
    match_predictions,
    calculate_precision_recall
)

class TestPrecisionRecall(unittest.TestCase):

    def test_precision_recall(self):

        ground_truth = [
            [100, 100, 200, 200],
            [300, 300, 400, 400],
            [700, 700, 800, 800]
        ]

        boxes = [
            [100, 100, 200, 200],
            [105, 105, 195, 195],
            [500, 500, 600, 600],
            [300, 300, 400, 400]
        ]

        scores = [0.95, 0.85, 0.80, 0.70]

        tp, fp = match_predictions(
            boxes, scores, ground_truth
        )

        np.testing.assert_array_equal(tp, [1, 0, 0, 1])
        np.testing.assert_array_equal(fp, [0, 1, 1, 0])

        precision, recall = calculate_precision_recall(
            boxes, scores, ground_truth
        )

        y_true = [1, 0, 0, 1, 1]
        y_pred = [1, 1, 1, 1, 0]

        reference_p = precision_score(y_true, y_pred)
        reference_r = recall_score(y_true, y_pred)

        print("My Precision:", precision)
        print("Reference Precision:", reference_p)

        print("My Recall:", recall)
        print("Reference Recall:", reference_r)

        self.assertAlmostEqual(precision, reference_p)
        self.assertAlmostEqual(recall, reference_r)

#AP==========================================================================

from sklearn.metrics import average_precision_score
from detection_algorithms import calculate_ap


class TestAveragePrecision(unittest.TestCase):

    def test_ap(self):

        ground_truth = [
            [100, 100, 200, 200],
            [300, 300, 400, 400],
            [700, 700, 800, 800]
        ]

        boxes = [
            [100, 100, 200, 200],
            [105, 105, 195, 195],
            [500, 500, 600, 600],
            [300, 300, 400, 400]
        ]

        scores = [0.95, 0.85, 0.80, 0.70]

        my_ap = calculate_ap(
            boxes, scores, ground_truth
        )

        y_true = [1, 0, 0, 1]

        reference_ap = average_precision_score(
            y_true, scores
        )

        reference_ap *= sum(y_true) / len(ground_truth)

        print("My AP:", my_ap)
        print("Reference AP:", reference_ap)

        self.assertAlmostEqual(my_ap, reference_ap)
        self.assertAlmostEqual(my_ap, 0.5)


#Soft-NMS ==================================================================

from detection_algorithms import calculate_soft_nms


class TestSoftNMS(unittest.TestCase):

    def test_soft_nms(self):

        boxes = [
            [100, 100, 200, 200],
            [105, 105, 195, 195],
            [300, 300, 400, 400]
        ]

        scores = [0.95, 0.85, 0.75]

        my_keep, my_scores = calculate_soft_nms(
            boxes, scores, 0.5, 0.1
        )

        # OpenCV requires XYWH format
        boxes_xywh = [
            xyxy_to_xywh(box).tolist()
            for box in boxes
        ]

        ref_scores, ref_keep = cv2.dnn.softNMSBoxes(
            boxes_xywh,
            scores,
            score_threshold=0.1,
            nms_threshold=0.5,
            method=cv2.dnn.SOFT_NMSMETHOD_SOFTNMS_LINEAR
        )

        print("My Soft-NMS:", my_keep)
        print("Reference Soft-NMS:", ref_keep.tolist())

        print("My Scores:", my_scores)
        print("Reference Scores:", ref_scores)

        self.assertEqual(my_keep, ref_keep.tolist())

        np.testing.assert_allclose(
            my_scores, ref_scores, atol=1e-6
        )




#=============================================================
class TestRealImage(unittest.TestCase):

    def test_real_image(self):

        images_dir = Path("datasets/processed/images/val")
        labels_dir = Path("datasets/processed/labels/val")

        image_path = next(images_dir.glob("*.jpg"))
        label_path = labels_dir / (image_path.stem + ".txt")

        image = cv2.imread(str(image_path))

        H, W = image.shape[:2]

        print("Image:", image_path.name)
        print("Original Shape:", image.shape)

        # Letterboxing
        resized = letterbox(image, (640, 640))

        print("Letterbox Shape:", resized.shape)

        cv2.imwrite("algorithms/letterbox_result.jpg", resized)

        # Read Ground Truth
        with open(label_path, "r") as f:
            cls, x, y, w, h = map(float, f.readline().split())

        # Box Conversion
        box1 = normalized_to_xyxy([x, y, w, h], W, H)

        print("Original YOLO Box:", [x, y, w, h])
        print("XYXY Box:", box1)

        # Create a slightly shifted box for testing
        shift = (box1[2] - box1[0]) * 0.05

        box2 = box1 + [shift, 0, shift, 0]

        # IoU
        iou = calculate_iou(box1, box2)

        print("IoU:", iou)

        # NMS
        boxes = [box1, box2]
        scores = [0.95, 0.80]

        keep = calculate_nms(boxes, scores, 0.5)

        print("Before NMS:", len(boxes))
        print("After NMS:", len(keep))

        # Draw boxes before NMS
        before = image.copy()

        for box in boxes:
            x1, y1, x2, y2 = map(int, box)

            cv2.rectangle(
                before, (x1, y1), (x2, y2),
                (0, 0, 255), 2
            )

        cv2.imwrite("algorithms/before_nms.jpg", before)

        # Draw boxes after NMS
        after = image.copy()

        for i in keep:
            x1, y1, x2, y2 = map(int, boxes[i])

            cv2.rectangle(
                after, (x1, y1), (x2, y2),
                (0, 255, 0), 2
            )

        cv2.imwrite("algorithms/after_nms.jpg", after)

        self.assertEqual(resized.shape, (640, 640, 3))
        self.assertEqual(keep, [0])





if __name__ == "__main__":
    unittest.main()
