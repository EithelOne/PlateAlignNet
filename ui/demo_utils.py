from __future__ import annotations

import csv
import io
import os
import tempfile
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Iterable
from zoneinfo import ZoneInfo

from PIL import Image

from src.inference.schemas import InferenceResponse


HISTORY_FIELDS = [
    "recorded_at",
    "input_type",
    "source",
    "status",
    "backend",
    "plate_index",
    "plate_text",
    "detection_confidence",
    "recognition_confidence",
    "detect_ms",
    "rectify_ms",
    "recognize_ms",
    "total_ms",
    "message",
]


@dataclass(frozen=True)
class VideoFrame:
    index: int
    timestamp_s: float
    image: Image.Image


def response_history_rows(
    response: InferenceResponse,
    *,
    source: str,
    input_type: str,
    recorded_at: str | None = None,
) -> list[dict[str, object]]:
    """将一次推理结果展平成可导出的历史记录。"""
    recorded_at = recorded_at or datetime.now(ZoneInfo("Asia/Shanghai")).isoformat(
        timespec="seconds"
    )
    common: dict[str, object] = {
        "recorded_at": recorded_at,
        "input_type": input_type,
        "source": source,
        "status": response.status.value,
        "backend": response.backend,
        "detect_ms": round(float(response.timing_ms.get("detect", 0.0)), 3),
        "total_ms": round(float(response.timing_ms.get("total", 0.0)), 3),
        "message": response.message,
    }
    if not response.plates:
        return [
            {
                **common,
                "plate_index": "",
                "plate_text": "",
                "detection_confidence": "",
                "recognition_confidence": "",
                "rectify_ms": "",
                "recognize_ms": "",
            }
        ]

    rows: list[dict[str, object]] = []
    for index, plate in enumerate(response.plates, start=1):
        rows.append(
            {
                **common,
                "plate_index": index,
                "plate_text": plate.recognition.text,
                "detection_confidence": round(plate.detection.confidence, 4),
                "recognition_confidence": round(plate.recognition.confidence, 4),
                "rectify_ms": round(float(plate.timing_ms.get("rectify", 0.0)), 3),
                "recognize_ms": round(float(plate.timing_ms.get("recognize", 0.0)), 3),
            }
        )
    return rows


def history_to_csv(rows: Iterable[dict[str, object]]) -> bytes:
    """生成 Excel 可直接打开的 UTF-8 BOM CSV。"""
    buffer = io.StringIO(newline="")
    writer = csv.DictWriter(buffer, fieldnames=HISTORY_FIELDS, extrasaction="ignore")
    writer.writeheader()
    writer.writerows(rows)
    return ("\ufeff" + buffer.getvalue()).encode("utf-8")


def append_history_csv(path: Path, rows: Iterable[dict[str, object]]) -> None:
    """追加持久化演示历史，首次写入时自动建表头。"""
    records = list(rows)
    if not records:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    write_header = not path.exists() or path.stat().st_size == 0
    with path.open("a", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=HISTORY_FIELDS, extrasaction="ignore")
        if write_header:
            writer.writeheader()
        writer.writerows(records)


def read_history_csv(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        return []
    with path.open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def sample_video_frames(
    payload: bytes,
    *,
    suffix: str,
    every_n: int = 1,
    max_frames: int = 60,
) -> list[VideoFrame]:
    """从上传视频中按间隔读取 RGB 帧，避免长视频一次占满内存。"""
    if every_n < 1:
        raise ValueError("every_n 必须大于等于 1")
    if max_frames < 1:
        raise ValueError("max_frames 必须大于等于 1")

    try:
        import cv2
    except ImportError as exc:  # pragma: no cover - 由环境依赖决定
        raise RuntimeError("视频处理需要 OpenCV（opencv-python）") from exc

    temp_path = ""
    capture = None
    try:
        with tempfile.NamedTemporaryFile(suffix=suffix or ".mp4", delete=False) as handle:
            handle.write(payload)
            temp_path = handle.name

        capture = cv2.VideoCapture(temp_path)
        if not capture.isOpened():
            raise ValueError("无法读取上传的视频文件")
        fps = float(capture.get(cv2.CAP_PROP_FPS))
        fps = fps if fps > 0 else 0.0
        selected: list[VideoFrame] = []
        frame_index = 0
        while len(selected) < max_frames:
            ok, frame = capture.read()
            if not ok:
                break
            if frame_index % every_n == 0:
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                timestamp_s = frame_index / fps if fps else 0.0
                selected.append(
                    VideoFrame(
                        index=frame_index,
                        timestamp_s=timestamp_s,
                        image=Image.fromarray(rgb),
                    )
                )
            frame_index += 1
        return selected
    finally:
        if capture is not None:
            capture.release()
        if temp_path:
            try:
                os.unlink(temp_path)
            except FileNotFoundError:
                pass


def case_gallery(case_dir: Path) -> list[dict[str, object]]:
    """按 failure_1 / success_1 等前缀聚合案例图。"""
    groups: dict[str, dict[str, Path]] = {}
    for path in sorted(case_dir.glob("*.png")):
        parts = path.stem.rsplit("_", 1)
        if len(parts) != 2:
            continue
        key, stage = parts
        groups.setdefault(key, {})[stage] = path
    return [
        {"name": name, **stages}
        for name, stages in sorted(groups.items())
    ]
