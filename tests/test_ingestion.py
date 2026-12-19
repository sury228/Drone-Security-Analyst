"""Unit tests for simulated JSON loading and OpenCV video keyframe extraction."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from src.config import BASE_DIR
from src.ingestion import extract_video_keyframes, load_simulated_scenario
from src.vision import detect_objects_yolo


def test_load_default_scenario() -> None:
    """Default 24h security fixture loads with valid telemetry and descriptions."""
    path = BASE_DIR / "data" / "samples" / "default_24h_security.json"
    frames = load_simulated_scenario(path)

    assert len(frames) == 8
    assert frames[2].telemetry.timestamp == "12:00"
    assert frames[2].telemetry.zone == "garage"
    assert frames[6].telemetry.timestamp == "00:01"


def test_extract_video_keyframes_with_synthetic_mp4(tmp_path: Path) -> None:
    """OpenCV keyframe extractor returns JPEG bytes paired with incremented timestamps."""
    video_path = tmp_path / "synthetic.mp4"
    writer = cv2.VideoWriter(
        str(video_path),
        cv2.VideoWriter_fourcc(*"mp4v"),
        4.0,
        (160, 120),
    )
    for idx in range(12):
        img = np.full((120, 160, 3), fill_value=(idx * 20) % 255, dtype=np.uint8)
        writer.write(img)
    writer.release()

    video_bytes = video_path.read_bytes()
    extracted = extract_video_keyframes(
        video_bytes=video_bytes,
        session_id="test_vid",
        sample_interval_sec=1.0,
        max_frames=5,
        start_time_hhmm="23:59",
        default_zone="main_gate",
    )

    assert len(extracted) >= 2
    assert all(f.image_bytes is not None and len(f.image_bytes) > 0 for f in extracted)
    assert extracted[0].telemetry.zone == "main_gate"
    assert extracted[0].telemetry.timestamp == "23:59"


def test_yolo_falls_back_when_optional_dependency_is_unavailable(
    monkeypatch: object,
) -> None:
    """YOLO failures must not prevent video-frame processing."""
    image_path = BASE_DIR / "data" / "samples" / "images" / "delivery_gate.jpg"
    image_bytes = image_path.read_bytes()

    def unavailable_model(_: str) -> object:
        raise RuntimeError("optional YOLO dependency unavailable")

    monkeypatch.setattr("src.vision._load_yolo_model", unavailable_model)  # type: ignore[attr-defined]

    detected, annotated = detect_objects_yolo(image_bytes)

    assert detected == []
    assert annotated == image_bytes
