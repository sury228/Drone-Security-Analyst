"""Ingestion utilities for simulated scenarios, custom frames, and MP4 videos."""

from __future__ import annotations

import json
import tempfile
from pathlib import Path
from typing import Any

import cv2

from src.schemas import FrameInput, TelemetryFrame


def normalize_zone(zone: str) -> str:
    """Normalize a zone label to lowercase snake_case."""
    return zone.strip().lower().replace(" ", "_")


def format_zone_display(zone: str) -> str:
    """Format a snake_case zone label for human-readable display."""
    return zone.replace("_", " ").strip()


def parse_hour(timestamp: str) -> int:
    """Extract the 24-hour integer hour from 'HH:MM' or ISO-8601 timestamp strings."""
    cleaned = timestamp.strip()
    if "T" in cleaned:
        cleaned = cleaned.split("T", maxsplit=1)[1]
    hh = cleaned.split(":", maxsplit=1)[0]
    try:
        hour = int(hh)
        return max(0, min(23, hour))
    except ValueError:
        return 12


def load_simulated_scenario(
    json_path: Path, session_id: str | None = None
) -> list[FrameInput]:
    """Load a simulated scenario JSON file into validated FrameInput records."""
    raw: dict[str, Any] = json.loads(json_path.read_text(encoding="utf-8"))
    resolved_session = session_id or raw.get("session_id") or json_path.stem
    frames: list[FrameInput] = []

    for idx, item in enumerate(raw.get("frames", []), start=1):
        tel_raw = item.get("telemetry", {})
        telemetry = TelemetryFrame(
            timestamp=str(tel_raw.get("timestamp", "12:00")),
            zone=normalize_zone(str(tel_raw.get("zone", "main_gate"))),
            latitude=float(tel_raw.get("latitude", 18.5204)),
            longitude=float(tel_raw.get("longitude", 73.8567)),
            altitude_m=float(tel_raw.get("altitude_m", 10.0)),
            drone_status=tel_raw.get("drone_status", "docked"),
        )
        frames.append(
            FrameInput(
                frame_id=str(item.get("frame_id", f"frame_{idx:03d}")),
                session_id=resolved_session,
                telemetry=telemetry,
                frame_description=item.get("frame_description"),
                source_type="simulated",
            )
        )
    return frames


def list_sample_scenarios(samples_dir: Path) -> dict[str, Path]:
    """Discover available JSON scenario files in the samples directory."""
    if not samples_dir.exists():
        return {}
    return {
        p.stem.replace("_", " ").title(): p
        for p in sorted(samples_dir.glob("*.json"))
        if not p.name.endswith("_cache.json")
    }


def build_custom_frame(
    frame_description: str,
    timestamp: str,
    zone: str,
    altitude_m: float = 12.0,
    drone_status: str = "patrolling",
    session_id: str = "custom_session",
    frame_index: int = 1,
    image_bytes: bytes | None = None,
) -> FrameInput:
    """Construct a single validated FrameInput from custom dashboard inputs."""
    telemetry = TelemetryFrame(
        timestamp=timestamp.strip() or "12:00",
        zone=normalize_zone(zone or "main_gate"),
        altitude_m=altitude_m,
        drone_status=drone_status,  # type: ignore[arg-type]
    )
    return FrameInput(
        frame_id=f"custom_{frame_index:03d}",
        session_id=session_id,
        telemetry=telemetry,
        frame_description=frame_description.strip() or None,
        image_bytes=image_bytes,
        source_type="custom",
    )


def extract_video_keyframes(
    video_bytes: bytes,
    session_id: str = "video_session",
    sample_interval_sec: float = 2.0,
    max_frames: int = 12,
    start_time_hhmm: str = "12:00",
    default_zone: str = "main_gate",
    altitude_m: float = 15.0,
) -> list[FrameInput]:
    """Extract JPEG keyframes from an uploaded video and pair with simulated telemetry."""
    with tempfile.NamedTemporaryFile(suffix=".mp4", delete=False) as tmp:
        tmp.write(video_bytes)
        tmp_path = Path(tmp.name)

    frames: list[FrameInput] = []
    try:
        cap = cv2.VideoCapture(str(tmp_path))
        if not cap.isOpened():
            return frames

        fps = cap.get(cv2.CAP_PROP_FPS) or 24.0
        frame_step = max(1, int(round(fps * max(0.5, sample_interval_sec))))
        base_hour, base_min = _split_hhmm(start_time_hhmm)

        frame_idx = 0
        saved_count = 0
        while saved_count < max_frames:
            ret, frame = cap.read()
            if not ret:
                break
            if frame_idx % frame_step == 0:
                ok, encoded = cv2.imencode(".jpg", frame)
                if ok:
                    elapsed_sec = int(frame_idx / fps)
                    total_mins = base_hour * 60 + base_min + (elapsed_sec // 60)
                    hh = (total_mins // 60) % 24
                    mm = total_mins % 60
                    timestamp_str = f"{hh:02d}:{mm:02d}"

                    saved_count += 1
                    frames.append(
                        FrameInput(
                            frame_id=f"vid_{saved_count:03d}",
                            session_id=session_id,
                            telemetry=TelemetryFrame(
                                timestamp=timestamp_str,
                                zone=normalize_zone(default_zone),
                                altitude_m=altitude_m,
                                drone_status="patrolling",
                            ),
                            frame_description=(
                                f"Video keyframe {saved_count} at t+{elapsed_sec}s"
                            ),
                            image_bytes=encoded.tobytes(),
                            source_type="video",
                        )
                    )
            frame_idx += 1
        cap.release()
    finally:
        tmp_path.unlink(missing_ok=True)

    return frames


def capture_stream_frames(
    source: str | int,
    session_id: str = "live_stream",
    num_frames: int = 3,
    interval_sec: float = 1.5,
    zone: str = "auto_detect",
    altitude_m: float = 12.0,
    tz_name: str = "Asia/Kolkata",
) -> list[FrameInput]:
    """Capture frames from a webcam index (e.g. 0) or RTSP/HTTP security camera URL."""
    import time
    from datetime import datetime
    from zoneinfo import ZoneInfo

    resolved_src: str | int = int(source) if isinstance(source, str) and source.strip().isdigit() else source
    cap = cv2.VideoCapture(resolved_src)
    # On Windows, fallback to DirectShow or Media Foundation for laptop webcams
    if not cap.isOpened() and isinstance(resolved_src, int):
        cap.release()
        for backend in (cv2.CAP_DSHOW, cv2.CAP_MSMF):
            cap = cv2.VideoCapture(resolved_src, backend)
            if cap.isOpened():
                break
            cap.release()
    if not cap.isOpened():
        return []

    frames: list[FrameInput] = []
    try:
        for idx in range(1, max(1, num_frames) + 1):
            ret, bgr = cap.read()
            if not ret:
                break
            ok, enc = cv2.imencode(".jpg", bgr)
            if ok:
                ts = datetime.now(ZoneInfo(tz_name)).strftime("%H:%M:%S")
                z_norm = normalize_zone(zone)
                hint = (
                    f"Live camera frame {idx} captured at {ts}."
                    + (
                        " Identify the actual scene/location from the image instead of assuming main gate."
                        if z_norm == "auto_detect"
                        else ""
                    )
                )
                frames.append(
                    FrameInput(
                        frame_id=f"live_{idx:03d}",
                        session_id=session_id,
                        telemetry=TelemetryFrame(
                            timestamp=ts,
                            zone=z_norm,
                            altitude_m=altitude_m,
                            drone_status="patrolling",
                        ),
                        frame_description=hint,
                        image_bytes=enc.tobytes(),
                        source_type="video",
                    )
                )
            if idx < num_frames:
                time.sleep(max(0.1, interval_sec))
    finally:
        cap.release()
    return frames


def _split_hhmm(hhmm: str) -> tuple[int, int]:
    """Parse HH:MM string safely into (hour, minute)."""
    parts = hhmm.strip().split(":")
    try:
        h = max(0, min(23, int(parts[0])))
        m = max(0, min(59, int(parts[1]))) if len(parts) > 1 else 0
        return h, m
    except ValueError:
        return 12, 0
