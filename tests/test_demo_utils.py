from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from unittest import mock

import cv2
import numpy as np
from PIL import Image

from src.inference.schemas import (
    BoundingBox,
    Detection,
    InferenceResponse,
    InferenceStatus,
    PlateResult,
    Recognition,
)
from ui.demo_utils import (
    append_history_csv,
    case_gallery,
    history_to_csv,
    read_history_csv,
    response_history_rows,
    sample_video_frames,
)


def _response(*, with_plate: bool = True) -> InferenceResponse:
    plates = []
    if with_plate:
        plates.append(
            PlateResult(
                detection=Detection(BoundingBox(1, 2, 30, 20), confidence=0.9),
                recognition=Recognition(text="皖A12345", confidence=0.8),
                timing_ms={"rectify": 2.0, "recognize": 3.0},
                raw_plate=Image.new("RGB", (20, 10)),
                rectified_plate=Image.new("RGB", (20, 10)),
            )
        )
    return InferenceResponse(
        status=InferenceStatus.OK if with_plate else InferenceStatus.NO_PLATE,
        backend="test",
        message="ok" if with_plate else "none",
        timing_ms={"detect": 1.0, "total": 6.0},
        plates=plates,
    )


class HistoryTests(unittest.TestCase):
    def test_response_rows_include_stage_metrics(self) -> None:
        rows = response_history_rows(
            _response(),
            source="sample.jpg",
            input_type="single",
            recorded_at="2026-12-02T10:00:00+08:00",
        )
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["plate_text"], "皖A12345")
        self.assertEqual(rows[0]["recognition_confidence"], 0.8)
        self.assertEqual(rows[0]["total_ms"], 6.0)

    def test_no_plate_response_still_has_one_history_row(self) -> None:
        rows = response_history_rows(
            _response(with_plate=False), source="empty.jpg", input_type="batch"
        )
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["status"], "no_plate")
        self.assertEqual(rows[0]["plate_text"], "")

    def test_history_csv_roundtrip(self) -> None:
        rows = response_history_rows(
            _response(), source="sample.jpg", input_type="single"
        )
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "history.csv"
            append_history_csv(path, rows)
            append_history_csv(path, rows)
            loaded = read_history_csv(path)
        self.assertEqual(len(loaded), 2)
        self.assertEqual(loaded[0]["source"], "sample.jpg")
        self.assertTrue(history_to_csv(loaded).startswith(b"\xef\xbb\xbf"))


class GalleryTests(unittest.TestCase):
    def test_groups_case_stages_by_prefix(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for name in ("failure_1_original.png", "failure_1_result.png"):
                (root / name).write_bytes(b"png")
            gallery = case_gallery(root)
        self.assertEqual(len(gallery), 1)
        self.assertEqual(gallery[0]["name"], "failure_1")
        self.assertIn("original", gallery[0])
        self.assertIn("result", gallery[0])


class VideoTests(unittest.TestCase):
    def test_bad_sampling_options_raise(self) -> None:
        with self.assertRaises(ValueError):
            sample_video_frames(b"", suffix=".mp4", every_n=0)
        with self.assertRaises(ValueError):
            sample_video_frames(b"", suffix=".mp4", max_frames=0)

    def test_samples_real_video_frames(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "tiny.avi"
            writer = cv2.VideoWriter(
                str(path), cv2.VideoWriter_fourcc(*"MJPG"), 10.0, (32, 24)
            )
            for index in range(6):
                frame = np.full((24, 32, 3), index * 20, dtype=np.uint8)
                writer.write(frame)
            writer.release()
            payload = path.read_bytes()

        frames = sample_video_frames(
            payload, suffix=".avi", every_n=2, max_frames=2
        )
        self.assertEqual([frame.index for frame in frames], [0, 2])
        self.assertEqual(frames[0].image.mode, "RGB")
        self.assertEqual(frames[0].image.size, (32, 24))

    def test_releases_capture_when_decode_raises(self) -> None:
        capture = mock.Mock()
        capture.isOpened.return_value = True
        capture.get.return_value = 10.0
        capture.read.side_effect = RuntimeError("decode failed")
        with mock.patch.object(cv2, "VideoCapture", return_value=capture):
            with self.assertRaisesRegex(RuntimeError, "decode failed"):
                sample_video_frames(b"not-a-video", suffix=".mp4")
        capture.release.assert_called_once_with()


if __name__ == "__main__":
    unittest.main()
