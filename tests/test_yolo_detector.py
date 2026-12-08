from __future__ import annotations

import sys
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from PIL import Image

from src.inference.schemas import BoundingBox
from src.inference.yolo_detector import YoloDetector


class _Values:
    def __init__(self, values: list[float]) -> None:
        self.values = values

    def tolist(self) -> list[float]:
        return self.values


class _Scalar:
    def __init__(self, value: float) -> None:
        self.value = value

    def item(self) -> float:
        return self.value


def _box(coords: list[float], confidence: float) -> SimpleNamespace:
    return SimpleNamespace(xyxy=[_Values(coords)], conf=[_Scalar(confidence)])


class YoloDetectorTests(unittest.TestCase):
    def test_converts_and_sorts_ultralytics_detections(self) -> None:
        predict_calls: list[dict[str, object]] = []
        fake_model = SimpleNamespace()

        def predict(**kwargs: object) -> list[SimpleNamespace]:
            predict_calls.append(kwargs)
            return [
                SimpleNamespace(
                    boxes=[
                        _box([1.2, 2.7, 30.4, 41.6], 0.61),
                        _box([5.8, 7.1, 50.2, 60.9], 0.93),
                    ]
                )
            ]

        fake_model.predict = predict
        fake_module = SimpleNamespace(YOLO=lambda path: fake_model)
        with patch.dict(sys.modules, {"ultralytics": fake_module}):
            detector = YoloDetector("best.pt", device="cpu", conf=0.05, iou=0.4)
            image = Image.new("RGB", (100, 80), "white")
            detections = detector.detect(image, confidence_threshold=0.25)

        self.assertEqual([item.confidence for item in detections], [0.93, 0.61])
        self.assertEqual(detections[0].bbox, BoundingBox(6, 7, 50, 61))
        self.assertEqual(detections[1].bbox, BoundingBox(1, 3, 30, 42))
        self.assertEqual(predict_calls[0]["source"], image)
        self.assertEqual(predict_calls[0]["conf"], 0.25)
        self.assertEqual(predict_calls[0]["iou"], 0.4)
        self.assertEqual(predict_calls[0]["device"], "cpu")

    def test_empty_ultralytics_result_returns_no_detections(self) -> None:
        fake_model = SimpleNamespace(
            predict=lambda **kwargs: [SimpleNamespace(boxes=[])]
        )
        fake_module = SimpleNamespace(YOLO=lambda path: fake_model)
        with patch.dict(sys.modules, {"ultralytics": fake_module}):
            detector = YoloDetector("best.pt", conf=0.25)
            detections = detector.detect(Image.new("RGB", (10, 10)), 0.05)

        self.assertEqual(detections, [])


if __name__ == "__main__":
    unittest.main()
