"""Real-time YOLOv8n object detection wrapper for drone frames."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Literal, Optional

import cv2
import numpy as np

from src.config import BASE_DIR
from src.schemas import DetectedObject

DEFAULT_WEIGHTS = BASE_DIR / "models" / "yolov8n.pt"

_COCO_CATEGORY_MAP: dict[str, Literal["vehicle", "person", "package", "animal", "other"]] = {
    "person": "person",
    "bicycle": "vehicle",
    "car": "vehicle",
    "motorcycle": "vehicle",
    "bus": "vehicle",
    "train": "vehicle",
    "truck": "vehicle",
    "boat": "vehicle",
    "bird": "animal",
    "cat": "animal",
    "dog": "animal",
    "horse": "animal",
    "sheep": "animal",
    "cow": "animal",
    "backpack": "package",
    "suitcase": "package",
    "handbag": "package",
    "box": "package",
}


@lru_cache(maxsize=1)
def _load_yolo_model(weights_path_str: str):
    """Load and cache the YOLOv8n model once per process."""
    try:
        from ultralytics import YOLO
    except ImportError as exc:
        raise RuntimeError(
            "YOLO is optional; install ultralytics only in an environment "
            "that supports it."
        ) from exc

    return YOLO(weights_path_str)


def detect_objects_yolo(
    image_bytes: bytes,
    conf_threshold: float = 0.25,
    weights_path: Optional[Path] = None,
) -> tuple[list[DetectedObject], bytes]:
    """Run YOLOv8n on raw image bytes and return (detected_objects, annotated_jpeg_bytes)."""
    arr = np.frombuffer(image_bytes, dtype=np.uint8)
    bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if bgr is None:
        return [], image_bytes

    resolved_weights = weights_path or DEFAULT_WEIGHTS
    if not resolved_weights.exists():
        # Fall back to standard name only if already cached locally
        resolved_weights = Path("yolov8n.pt")
    if not resolved_weights.exists():
        return [], image_bytes

    try:
        model = _load_yolo_model(str(resolved_weights))
        results = model.predict(source=bgr, conf=conf_threshold, verbose=False)
    except (RuntimeError, OSError, ImportError):
        return [], image_bytes
    if not results:
        return [], image_bytes

    res = results[0]
    detected: list[DetectedObject] = []
    names = res.names or {}

    if res.boxes is not None:
        for box in res.boxes:
            cls_id = int(box.cls[0].item())
            conf = float(box.conf[0].item())
            raw_label = str(names.get(cls_id, f"class_{cls_id}")).lower()
            category = _COCO_CATEGORY_MAP.get(raw_label, "other")
            detected.append(
                DetectedObject(
                    label=raw_label.title(),
                    category=category,
                    attributes=["yolo_detected"],
                    confidence=round(min(1.0, max(0.0, conf)), 2),
                )
            )

    annotated_bgr = res.plot()
    ok, encoded = cv2.imencode(".jpg", annotated_bgr)
    annotated_bytes = encoded.tobytes() if ok else image_bytes
    return detected, annotated_bytes
