from __future__ import annotations

import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

from PIL import Image

from src.inference.demo_components import create_sample_image
from src.inference.factory import create_pipeline
from src.inference.schemas import BoundingBox, InferenceOptions, InferenceStatus, RectificationMode


class BoundingBoxTests(unittest.TestCase):
    def test_clamp_keeps_box_inside_image(self) -> None:
        box = BoundingBox(-3, -5, 120, 90).clamp(100, 80)
        self.assertEqual(box, BoundingBox(0, 0, 100, 80))


class PipelineTests(unittest.TestCase):
    def test_demo_sample_completes_pipeline(self) -> None:
        response = create_pipeline().run(create_sample_image())
        self.assertEqual(response.status, InferenceStatus.OK)
        self.assertTrue(response.plates)
        self.assertEqual(response.backend, "demo-heuristic")
        self.assertIsNotNone(response.annotated_image)

    def test_all_rectification_modes_are_supported(self) -> None:
        pipeline = create_pipeline()
        image = Image.new("RGB", (400, 240), "white")
        for mode in RectificationMode:
            response = pipeline.run(image, InferenceOptions(rectification=mode))
            self.assertNotEqual(response.status, InferenceStatus.ERROR, mode)

    def test_detect_backend_requires_both_weight_files(self) -> None:
        with self.assertRaisesRegex(ValueError, "checkpoint"):
            create_pipeline("detect", detector_weights=Path("detector.pt"))
        with self.assertRaisesRegex(ValueError, "detector_weights"):
            create_pipeline("detect", checkpoint=Path("recognizer.pt"))

    @patch("src.inference.yolo_detector.YoloDetector")
    @patch("src.inference.real_backend.TorchRecognizer")
    @patch("src.inference.real_backend.STNRectifier")
    @patch("src.inference.real_backend.load_recognizer")
    def test_detect_backend_connects_yolo_stn_and_lprnet(
        self,
        load_recognizer: MagicMock,
        rectifier_class: MagicMock,
        recognizer_class: MagicMock,
        detector_class: MagicMock,
    ) -> None:
        model = object()
        detector = object()
        rectifier = object()
        recognizer = object()
        load_recognizer.return_value = (model, object())
        detector_class.return_value = detector
        rectifier_class.return_value = rectifier
        recognizer_class.return_value = recognizer

        pipeline = create_pipeline(
            "detect",
            checkpoint=Path("recognizer.pt"),
            detector_weights=Path("detector.pt"),
        )

        self.assertEqual(pipeline.backend_name, "detect-yolov8")
        self.assertIs(pipeline.detector, detector)
        self.assertIs(pipeline.rectifier, rectifier)
        self.assertIs(pipeline.recognizer, recognizer)
        detector_class.assert_called_once_with(Path("detector.pt"), device="cpu")
        rectifier_class.assert_called_once()
        recognizer_class.assert_called_once()


if __name__ == "__main__":
    unittest.main()
