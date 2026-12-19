"""Simple, real-working Drone Security Analyst dashboard.

3-Step Flow:
1. Ingestion: Attach drone telemetry (JSON/form) + video/image (auto video duration OR live timezone).
2. Understanding: YOLOv8n (object boxes) + Gemini API (context & activity) — no hardcoded alerts here.
3. Custom Alert Rules & Time-Bound Explorer: User defines rules in the dashboard; filter frames by video duration or real-time clock, plus grounded Q&A.
"""

from __future__ import annotations

from dataclasses import replace
from datetime import datetime
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import cv2
import pandas as pd
import streamlit as st

from src.config import BASE_DIR, AppConfig, load_config
from src.indexer import FrameIndexer
from src.ingestion import capture_stream_frames, normalize_zone, parse_hour
from src.llm_client import LLMClient
from src.notifier import send_telegram_alert
from src.pipeline import run_monitoring_session
from src.qa import SecurityQA
from src.schemas import FrameInput, TelemetryFrame
from src.vision import detect_objects_yolo

st.set_page_config(
    page_title="Drone Security Analyst",
    page_icon="🛸",
    layout="wide",
    initial_sidebar_state="expanded",
)

IMAGES_DIR = BASE_DIR / "data" / "samples" / "images"

REAL_EXAMPLES: list[dict[str, object]] = [
    {
        "frame_id": "ex_001",
        "file": "delivery_gate.jpg",
        "timestamp": "09:30",
        "zone": "main_gate",
        "altitude_m": 14.0,
        "hint": "White delivery van stopped at main gate with courier holding a package.",
    },
    {
        "frame_id": "ex_002",
        "file": "truck_garage.jpg",
        "timestamp": "12:00",
        "zone": "garage",
        "altitude_m": 12.0,
        "hint": "Blue Ford F150 pickup truck parked in front of the garage.",
    },
    {
        "frame_id": "ex_003",
        "file": "midnight_gate_person.jpg",
        "timestamp": "00:01",
        "zone": "main_gate",
        "altitude_m": 11.5,
        "hint": "Person in dark hoodie near main gate at midnight.",
    },
]


def _get_video_duration_and_frames(
    video_bytes: bytes,
    session_id: str,
    sample_interval_sec: float,
    max_frames: int,
    zone: str,
    altitude_m: float,
    use_realtime_clock: bool,
    tz_name: str,
    start_hhmm: str,
) -> tuple[list[FrameInput], float]:
    """Extract keyframes from video bytes and return (frames, duration_seconds)."""
    import tempfile

    with tempfile.NamedTemporaryFile(suffix=".mp4", delete=False) as tmp:
        tmp.write(video_bytes)
        tmp_path = Path(tmp.name)

    frames: list[FrameInput] = []
    duration_sec = 0.0
    try:
        cap = cv2.VideoCapture(str(tmp_path))
        if not cap.isOpened():
            return [], 0.0

        fps = cap.get(cv2.CAP_PROP_FPS) or 24.0
        total_frames = cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0.0
        duration_sec = round(total_frames / fps, 1) if fps > 0 else 0.0
        step = max(1, int(round(fps * max(0.5, sample_interval_sec))))

        if use_realtime_clock:
            now = datetime.now(ZoneInfo(tz_name))
            base_min = now.hour * 60 + now.minute
        else:
            parts = start_hhmm.strip().split(":")
            base_h = int(parts[0]) if parts and parts[0].isdigit() else 0
            base_m = int(parts[1]) if len(parts) > 1 and parts[1].isdigit() else 0
            base_min = base_h * 60 + base_m

        idx = 0
        count = 0
        while count < max_frames:
            ret, bgr = cap.read()
            if not ret:
                break
            if idx % step == 0:
                ok, enc = cv2.imencode(".jpg", bgr)
                if ok:
                    elapsed_sec = round(idx / fps, 1)
                    if use_realtime_clock:
                        now = datetime.now(ZoneInfo(tz_name))
                        ts = now.strftime("%H:%M:%S")
                    else:
                        ts = f"{elapsed_sec:.1f}s"
                    count += 1
                    frames.append(
                        FrameInput(
                            frame_id=f"vid_{count:03d}",
                            session_id=session_id,
                            telemetry=TelemetryFrame(
                                timestamp=ts,
                                zone=normalize_zone(zone),
                                altitude_m=altitude_m,
                                drone_status="patrolling",
                            ),
                            frame_description=(
                                f"Video frame {count} at {elapsed_sec:.1f}s of {duration_sec:.1f}s. "
                                f"{'Identify the actual scene/location from the image (e.g., highway, road, parking lot, gate, driveway) instead of assuming main gate.' if normalize_zone(zone) == 'auto_detect' else ''}"
                            ).strip(),
                            image_bytes=enc.tobytes(),
                            source_type="video",
                        )
                    )
            idx += 1
        cap.release()
    finally:
        tmp_path.unlink(missing_ok=True)
    return frames, duration_sec


def _build_example_frames() -> list[FrameInput]:
    frames: list[FrameInput] = []
    for ex in REAL_EXAMPLES:
        p = IMAGES_DIR / str(ex["file"])
        frames.append(
            FrameInput(
                frame_id=str(ex["frame_id"]),
                session_id="real_demo",
                telemetry=TelemetryFrame(
                    timestamp=str(ex["timestamp"]),
                    zone=str(ex["zone"]),
                    altitude_m=float(ex["altitude_m"]),
                    drone_status="hovering",
                ),
                frame_description=str(ex["hint"]),
                image_bytes=p.read_bytes() if p.exists() else None,
                source_type="video",
            )
        )
    return frames


def _run_step2_understanding(
    frames: list[FrameInput],
    cfg: AppConfig,
    indexer: FrameIndexer,
    use_yolo: bool,
    yolo_conf: float,
) -> tuple[str, dict[str, bytes], dict[str, list[str]]]:
    """Step 2: Run YOLOv8n + Gemini API to detect objects and understand context."""
    annotated: dict[str, bytes] = {}
    yolo_labels: dict[str, list[str]] = {}
    enriched: list[FrameInput] = []

    for f in frames:
        hint = f.frame_description or ""
        if use_yolo and f.image_bytes:
            objs, ann_bytes = detect_objects_yolo(f.image_bytes, conf_threshold=yolo_conf)
            annotated[f.frame_id] = ann_bytes
            lbls = [f"{o.label} ({int(o.confidence * 100)}%)" for o in objs]
            yolo_labels[f.frame_id] = lbls
            if objs:
                hint = f"{hint} | YOLOv8n detected: {', '.join(lbls)}".strip(" |")
        elif f.image_bytes:
            annotated[f.frame_id] = f.image_bytes
        enriched.append(f.model_copy(update={"frame_description": hint}))

    res = run_monitoring_session(enriched, cfg, indexer=indexer)
    return res.session_id, annotated, yolo_labels


def _evaluate_custom_rules(
    frames: list[Any], rules: list[dict[str, Any]]
) -> list[dict[str, str]]:
    """Evaluate user-defined alert rules dynamically against detected frames."""
    triggered: list[dict[str, str]] = []
    for f in frames:
        blob = (
            f"{f.formatted_log} {f.description} "
            f"{' '.join(o.label for o in f.objects)}"
        ).lower()
        hr = parse_hour(f.timestamp)
        for r in rules:
            target = str(r.get("object", "")).strip().lower()
            zone_req = str(r.get("zone", "any")).strip().lower()
            start_h = int(r.get("start_hour", 0))
            end_h = int(r.get("end_hour", 23))

            obj_match = (not target) or (target in blob)
            zone_match = (zone_req == "any") or (zone_req == f.zone.lower())
            # Video offset timestamps like "4.0s" do not represent a clock hour, so don't filter by hour
            if str(f.timestamp).strip().endswith("s") and ":" not in str(f.timestamp):
                time_match = True
            else:
                hr = parse_hour(f.timestamp)
                if start_h <= end_h:
                    time_match = start_h <= hr <= end_h
                else:
                    time_match = hr >= start_h or hr <= end_h

            if obj_match and zone_match and time_match:
                triggered.append(
                    {
                        "name": str(r.get("name", "Custom Alert")),
                        "frame_id": f.frame_id,
                        "timestamp": f.timestamp,
                        "zone": f.zone,
                        "message": f.formatted_log,
                        "severity": str(r.get("severity", "HIGH")),
                    }
                )
    return triggered


def _init_state(cfg: AppConfig, indexer: FrameIndexer) -> None:
    if "custom_rules" not in st.session_state:
        st.session_state["custom_rules"] = []
    if "qa_history" not in st.session_state:
        st.session_state["qa_history"] = []
    if "video_duration_sec" not in st.session_state:
        st.session_state["video_duration_sec"] = 0.0
    if "active_session_id" not in st.session_state:
        seed_cfg = replace(cfg, app_mode="cached")
        sid, ann, ymap = _run_step2_understanding(
            _build_example_frames(), seed_cfg, indexer, use_yolo=True, yolo_conf=0.25
        )
        st.session_state["active_session_id"] = sid
        st.session_state["annotated_images"] = ann
        st.session_state["yolo_labels"] = ymap


def main() -> None:
    base_cfg = load_config()
    st.title("🛸 Drone Security Analyst")
    st.caption(
        "**Step 1:** Telemetry + Video Ingestion  →  **Step 2:** YOLOv8n + Gemini Context  →  "
        "**Step 3:** Custom Alert Rules & Time-Bound Explorer"
    )

    with st.sidebar:
        st.header("Step 1 · Ingestion & Time")
        source = st.radio(
            "Input Source",
            [
                "3 Real Examples",
                "Upload Video (.mp4) + Telemetry",
                "Upload Image (.jpg/.png)",
                "Live Camera / RTSP Stream",
            ],
        )
        time_mode = st.radio(
            "Time Mode",
            ["Video Duration / Offset", "Real-Time Drone Clock (Live TZ)"],
        )
        tz_name = st.selectbox("Timezone", ["Asia/Kolkata", "UTC", "America/New_York"])
        use_rt = time_mode == "Real-Time Drone Clock (Live TZ)"

        st.divider()
        st.header("Step 2 · Detection Engine")
        mode_labels = {
            "hybrid": "Hybrid (YOLOv8n + Gemini API + Fallback)",
            "live": "Live (YOLOv8n + Gemini API)",
            "cached": "Offline (YOLOv8n + Local)",
        }
        mode_keys = list(mode_labels.keys())
        default_idx = mode_keys.index(base_cfg.app_mode) if base_cfg.app_mode in mode_keys else 0
        selected_mode = st.selectbox(
            "Model Mode", mode_keys, index=default_idx, format_func=lambda k: mode_labels[k]
        )
        use_yolo = st.toggle("Run YOLOv8n Boxes", value=True)
        yolo_conf = st.slider("YOLO Confidence", 0.15, 0.80, 0.25, 0.05)

        cfg = replace(base_cfg, app_mode=selected_mode)  # type: ignore[arg-type]
        indexer = FrameIndexer(cfg.sqlite_db_path)
        _init_state(cfg, indexer)

        st.divider()
        if source == "3 Real Examples":
            if st.button("Run 3 Real Examples", type="primary", use_container_width=True):
                with st.spinner("Running YOLOv8n + Gemini understanding..."):
                    sid, ann, ymap = _run_step2_understanding(
                        _build_example_frames(), cfg, indexer, use_yolo, yolo_conf
                    )
                    st.session_state["active_session_id"] = sid
                    st.session_state["annotated_images"] = ann
                    st.session_state["yolo_labels"] = ymap
                    st.session_state["video_duration_sec"] = 0.0
                    st.session_state["qa_history"] = []
                st.rerun()

        elif source == "Upload Video (.mp4) + Telemetry":
            up_vid = st.file_uploader("Upload Video", type=["mp4", "mov", "avi"])
            up_tel = st.file_uploader("Optional Telemetry JSON", type=["json"])
            v_zone = st.selectbox("Zone / Location", ["auto_detect", "highway", "main_gate", "garage", "driveway", "perimeter"])
            v_alt = st.number_input("Altitude (m)", 0.0, 200.0, 14.0)
            v_start = st.text_input("Start Time (HH:MM)", value="00:00", disabled=use_rt)
            v_interval = st.slider("Sample Every (sec)", 1.0, 5.0, 2.0, 0.5)
            v_max = st.slider("Max Frames", 2, 12, 6)
            if up_vid and st.button("Ingest & Analyze Video", type="primary", use_container_width=True):
                with st.spinner("Extracting frames & running YOLOv8n + Gemini..."):
                    vid_bytes = up_vid.read()
                    frames, dur = _get_video_duration_and_frames(
                        video_bytes=vid_bytes,
                        session_id=f"vid_{Path(up_vid.name).stem}",
                        sample_interval_sec=v_interval,
                        max_frames=v_max,
                        zone=v_zone,
                        altitude_m=float(v_alt),
                        use_realtime_clock=use_rt,
                        tz_name=tz_name,
                        start_hhmm=v_start,
                    )
                    if up_tel and frames:
                        import json

                        tel_data = json.loads(up_tel.read().decode("utf-8"))
                        if isinstance(tel_data, list):
                            for i, f in enumerate(frames):
                                if i < len(tel_data):
                                    t = tel_data[i]
                                    f.telemetry.zone = normalize_zone(str(t.get("zone", f.telemetry.zone)))
                                    f.telemetry.altitude_m = float(t.get("altitude_m", f.telemetry.altitude_m))
                                    if t.get("timestamp"):
                                        f.telemetry.timestamp = str(t["timestamp"])
                    if frames:
                        sid, ann, ymap = _run_step2_understanding(
                            frames, cfg, indexer, use_yolo, yolo_conf
                        )
                        st.session_state["active_session_id"] = sid
                        st.session_state["annotated_images"] = ann
                        st.session_state["yolo_labels"] = ymap
                        st.session_state["video_duration_sec"] = dur
                        st.session_state["qa_history"] = []
                        st.rerun()
                    else:
                        st.error("Could not decode frames from this video.")

        elif source == "Live Camera / RTSP Stream":
            cam_mode = st.radio(
                "Camera Mode",
                [
                    "Real-Time Continuous YOLO Feed",
                    "Laptop Webcam (Browser)",
                    "Local OpenCV / RTSP URL (Burst)",
                ],
                horizontal=False,
            )
            l_zone = st.selectbox(
                "Zone / Location",
                ["auto_detect", "highway", "main_gate", "garage", "driveway", "perimeter"],
            )
            l_alt = st.number_input("Altitude (m)", 0.0, 200.0, 12.0)

            if cam_mode == "Real-Time Continuous YOLO Feed":
                rt_src = st.text_input(
                    "Camera Source (0 for Laptop Webcam or RTSP URL)",
                    value="0",
                    key="rt_cam_src",
                )
                rt_duration = st.slider("Max Live Duration (sec)", 5, 120, 30, 5)
                rt_target = st.text_input(
                    "Alert Object (optional, e.g. person, truck, or any)",
                    value="person",
                    key="rt_alert_obj",
                )
                rt_cooldown = st.slider("Telegram Cooldown (sec)", 10, 120, 30, 5)
                rt_send_tg = st.checkbox(
                    "Auto-Send Telegram Alert on Match",
                    value=cfg.has_telegram,
                    disabled=not cfg.has_telegram,
                )
                start_rt = st.button("Start Live YOLO Detection", type="primary", use_container_width=True)
                if start_rt:
                    st.session_state["run_rt_yolo"] = {
                        "source": rt_src.strip() or "0",
                        "duration": rt_duration,
                        "target": rt_target.strip().lower(),
                        "cooldown": rt_cooldown,
                        "send_tg": rt_send_tg,
                        "zone": l_zone,
                        "alt": float(l_alt),
                    }
                    st.rerun()

            elif cam_mode == "Laptop Webcam (Browser)":
                cam_snap = st.camera_input("Laptop Camera Live Preview")
                if cam_snap and st.button("Analyze Camera Capture", type="primary", use_container_width=True):
                    ts = datetime.now(ZoneInfo(tz_name)).strftime("%H:%M:%S")
                    z_norm = normalize_zone(l_zone)
                    hint = (
                        f"Live laptop camera capture at {ts}."
                        + (
                            " Identify the actual scene/location from the image instead of assuming main gate."
                            if z_norm == "auto_detect"
                            else ""
                        )
                    )
                    frame = FrameInput(
                        frame_id="cam_001",
                        session_id="laptop_webcam",
                        telemetry=TelemetryFrame(
                            timestamp=ts,
                            zone=z_norm,
                            altitude_m=float(l_alt),
                            drone_status="hovering",
                        ),
                        frame_description=hint,
                        image_bytes=cam_snap.getvalue(),
                        source_type="video",
                    )
                    with st.spinner("Running YOLOv8n + Gemini on webcam frame..."):
                        sid, ann, ymap = _run_step2_understanding(
                            [frame], cfg, indexer, use_yolo, yolo_conf
                        )
                        st.session_state["active_session_id"] = sid
                        st.session_state["annotated_images"] = ann
                        st.session_state["yolo_labels"] = ymap
                        st.session_state["video_duration_sec"] = 0.0
                        st.session_state["qa_history"] = []
                    st.rerun()
            else:
                stream_src = st.text_input(
                    "Camera Source (0 for Laptop Webcam or RTSP/HTTP URL)",
                    value="0",
                    help="Use 0 for local webcam, or paste rtsp://user:pass@ip:554/stream",
                )
                l_count = st.slider("Frames to Capture", 1, 10, 3)
                l_interval = st.slider("Interval (sec)", 0.5, 5.0, 1.5, 0.5)
                if st.button("Capture & Analyze Live Stream", type="primary", use_container_width=True):
                    with st.spinner("Connecting to live stream & running YOLOv8n + Gemini..."):
                        live_frames = capture_stream_frames(
                            source=stream_src.strip() or "0",
                            session_id="live_camera_stream",
                            num_frames=l_count,
                            interval_sec=l_interval,
                            zone=l_zone,
                            altitude_m=float(l_alt),
                            tz_name=tz_name,
                        )
                        if live_frames:
                            sid, ann, ymap = _run_step2_understanding(
                                live_frames, cfg, indexer, use_yolo, yolo_conf
                            )
                            st.session_state["active_session_id"] = sid
                            st.session_state["annotated_images"] = ann
                            st.session_state["yolo_labels"] = ymap
                            st.session_state["video_duration_sec"] = 0.0
                            st.session_state["qa_history"] = []
                            st.rerun()
                        else:
                            st.error(
                                "Could not open camera/RTSP stream. Try 'Laptop Webcam (Browser)' mode, check camera permissions, or verify the RTSP URL."
                            )

        else:
            up_img = st.file_uploader("Upload Image", type=["jpg", "jpeg", "png"])
            i_zone = st.selectbox("Zone / Location", ["auto_detect", "highway", "main_gate", "garage", "driveway", "perimeter"])
            i_alt = st.number_input("Altitude (m)", 0.0, 200.0, 12.0)
            i_time = (
                datetime.now(ZoneInfo(tz_name)).strftime("%H:%M")
                if use_rt
                else st.text_input("Timestamp (HH:MM)", value="12:00")
            )
            i_hint = st.text_input("Optional Context Note", placeholder="e.g., Gate check")
            if up_img and st.button("Analyze Image", type="primary", use_container_width=True):
                frame = FrameInput(
                    frame_id="img_001",
                    session_id=f"img_{Path(up_img.name).stem}",
                    telemetry=TelemetryFrame(
                        timestamp=i_time,
                        zone=normalize_zone(i_zone),
                        altitude_m=float(i_alt),
                        drone_status="hovering",
                    ),
                    frame_description=i_hint.strip() or f"Uploaded frame: {up_img.name}",
                    image_bytes=up_img.read(),
                    source_type="custom",
                )
                with st.spinner("Running YOLOv8n + Gemini..."):
                    sid, ann, ymap = _run_step2_understanding(
                        [frame], cfg, indexer, use_yolo, yolo_conf
                    )
                    st.session_state["active_session_id"] = sid
                    st.session_state["annotated_images"] = ann
                    st.session_state["yolo_labels"] = ymap
                    st.session_state["video_duration_sec"] = 0.0
                    st.session_state["qa_history"] = []
                st.rerun()

    # Load active session
    active_sid = str(st.session_state.get("active_session_id", "real_demo"))

    # Inline Real-Time Continuous YOLOv8n Feed (only runs when explicitly started from Live tab)
    rt_req = st.session_state.pop("run_rt_yolo", None)
    if rt_req:
        import time as _time

        st.subheader("🔴 Live Real-Time YOLOv8n Stream")
        status_ph = st.empty()
        frame_ph = st.empty()
        stop_note = st.caption("Stream auto-stops after max duration and saves detected keyframes to the index.")

        raw_src = rt_req["source"]
        resolved_src: str | int = int(raw_src) if raw_src.isdigit() else raw_src
        cap = cv2.VideoCapture(resolved_src)
        if not cap.isOpened() and isinstance(resolved_src, int):
            cap.release()
            for backend in (cv2.CAP_DSHOW, cv2.CAP_MSMF):
                cap = cv2.VideoCapture(resolved_src, backend)
                if cap.isOpened():
                    break
                cap.release()

        if not cap.isOpened():
            st.error("Could not open camera/RTSP stream. Close other apps using the camera or verify the RTSP URL.")
        else:
            start_t = _time.time()
            last_tg_t = 0.0
            captured_events: list[FrameInput] = []
            saved_ann: dict[str, bytes] = {}
            saved_labels: dict[str, list[str]] = {}
            event_idx = 0
            try:
                while _time.time() - start_t < float(rt_req["duration"]):
                    ok_ret, bgr = cap.read()
                    if not ok_ret:
                        status_ph.warning("Stream frame read ended.")
                        break
                    ok_enc, enc = cv2.imencode(".jpg", bgr)
                    if not ok_enc:
                        continue
                    objs, ann_bytes = detect_objects_yolo(enc.tobytes(), conf_threshold=yolo_conf)
                    lbls = [f"{o.label} ({int(o.confidence * 100)}%)" for o in objs]
                    ts = datetime.now(ZoneInfo(tz_name)).strftime("%H:%M:%S")
                    elapsed = _time.time() - start_t
                    remaining = max(0, int(rt_req["duration"] - elapsed))

                    frame_ph.image(ann_bytes, caption=f"LIVE @ {ts} ({tz_name}) | {remaining}s left", use_container_width=True)
                    status_ph.info(
                        f"**Live Detections:** {', '.join(lbls) if lbls else 'No objects detected'}"
                    )

                    target = rt_req["target"]
                    matched_obj = any(
                        (not target or target == "any" or target in o.label.lower())
                        for o in objs
                    )
                    if matched_obj and event_idx < 10 and (
                        event_idx == 0 or (_time.time() - start_t) >= event_idx * 2.0
                    ):
                        event_idx += 1
                        fid = f"rt_{event_idx:03d}"
                        captured_events.append(
                            FrameInput(
                                frame_id=fid,
                                session_id="realtime_live_stream",
                                telemetry=TelemetryFrame(
                                    timestamp=ts,
                                    zone=normalize_zone(rt_req["zone"]),
                                    altitude_m=rt_req["alt"],
                                    drone_status="patrolling",
                                ),
                                frame_description=f"Real-time YOLO detection: {', '.join(lbls)}",
                                image_bytes=enc.tobytes(),
                                source_type="video",
                            )
                        )
                        saved_ann[fid] = ann_bytes
                        saved_labels[fid] = lbls

                    if rt_req["send_tg"] and matched_obj and (_time.time() - last_tg_t >= rt_req["cooldown"]):
                        last_tg_t = _time.time()
                        send_telegram_alert(
                            cfg,
                            f"🔴 LIVE ALERT @ {ts} ({rt_req['zone']})\nDetected: {', '.join(lbls)}",
                            image_bytes=ann_bytes,
                        )
            finally:
                cap.release()
                stop_note.empty()

            if captured_events:
                with st.spinner("Indexing captured live events into SQLite..."):
                    res = run_monitoring_session(captured_events, replace(cfg, app_mode="cached"), indexer=indexer)
                    st.session_state["active_session_id"] = res.session_id
                    st.session_state["annotated_images"] = saved_ann
                    st.session_state["yolo_labels"] = saved_labels
                    st.session_state["video_duration_sec"] = 0.0
                    st.session_state["qa_history"] = []
                active_sid = res.session_id
                st.success(f"Live session ended. Saved {len(captured_events)} detected event frame(s).")
            else:
                st.info("Live session ended. No matching objects were captured.")

    summary = indexer.get_session_summary(active_sid)
    frames = indexer.query_frames(active_sid)
    ann_map: dict[str, bytes] = st.session_state.get("annotated_images", {})
    yolo_map: dict[str, list[str]] = st.session_state.get("yolo_labels", {})
    vid_dur: float = float(st.session_state.get("video_duration_sec", 0.0))

    if summary:
        st.info(f"**AI Summary:** {summary.one_sentence_summary}")

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Frames Analyzed", len(frames))
    m2.metric("Unique Objects", len(summary.unique_objects) if summary else 0)
    m3.metric("YOLO Detections", sum(len(v) for v in yolo_map.values()))
    if vid_dur > 0:
        m4.metric("Video Duration", f"{vid_dur:.1f}s")
    else:
        m4.metric("Clock / TZ", f"{datetime.now(ZoneInfo(tz_name)).strftime('%H:%M')} ({tz_name})")

    tab_understand, tab_rules, tab_search = st.tabs(
        [
            "📸 Step 2: Understanding (YOLO + Gemini)",
            "🚨 Custom Alert Rules (User-Defined)",
            "🔍 Step 3: Time-Bound Index & Q&A",
        ]
    )

    with tab_understand:
        st.caption(
            "Pipeline: **YOLOv8n** detects objects → **Gemini VLM** receives frame + YOLO labels + "
            "telemetry + whole-day memory (`RollingContext`) → writes context note & stores in SQLite."
        )
        if summary and summary.repeat_entities:
            repeats_str = ", ".join(
                f"**{k.title()}** ({v}x)" for k, v in summary.repeat_entities.items()
            )
            st.warning(f"🔁 **Repeat Sightings Remembered Across Session:** {repeats_str}")

        if frames:
            cols = st.columns(min(3, len(frames)))
            for i, f in enumerate(frames):
                with cols[i % len(cols)]:
                    if ann_map.get(f.frame_id):
                        st.image(ann_map[f.frame_id], use_container_width=True)
                    st.markdown(f"**{f.frame_id} · {f.timestamp} · `{f.zone}`**")
                    st.markdown(f"📝 **Context Note:** {f.formatted_log}")
                    if yolo_map.get(f.frame_id):
                        st.caption(f"🎯 YOLO: {', '.join(yolo_map[f.frame_id])}")
                    st.caption(f"Objects stored: {', '.join(o.label for o in f.objects) or 'None'}")
        else:
            st.info("Upload a video/image or run the 3 real examples from the sidebar.")

    with tab_rules:
        st.subheader("Define Your Own Alert Rules")
        st.caption("Add rules like: *'Alert me if a person appears at main_gate between 23:00 and 05:00'*.")
        with st.form("add_rule_form", clear_on_submit=False):
            rc1, rc2, rc3 = st.columns(3)
            r_name = rc1.text_input("Rule Name", value="Midnight Person at Gate")
            r_obj = rc2.text_input("Object / Keyword", value="person")
            r_zone = rc3.selectbox("Zone", ["any", "main_gate", "garage", "driveway", "perimeter", "backyard"])
            rc4, rc5, rc6 = st.columns(3)
            r_start = rc4.number_input("Start Hour (0-23)", 0, 23, 0)
            r_end = rc5.number_input("End Hour (0-23)", 0, 23, 23)
            r_sev = rc6.selectbox("Severity", ["CRITICAL", "HIGH", "MEDIUM"])
            if st.form_submit_button("Add Alert Rule", type="primary"):
                st.session_state["custom_rules"].append(
                    {
                        "name": r_name.strip() or "Custom Alert",
                        "object": r_obj.strip(),
                        "zone": r_zone,
                        "start_hour": int(r_start),
                        "end_hour": int(r_end),
                        "severity": r_sev,
                    }
                )
                st.rerun()

        rules: list[dict[str, Any]] = st.session_state.get("custom_rules", [])
        if rules:
            st.write(f"**Active Rules ({len(rules)}):**")
            for idx, r in enumerate(rules):
                rc_info, rc_del = st.columns([5, 1])
                rc_info.markdown(
                    f"- **[{r['severity']}] {r['name']}** — if `{r['object'] or 'any object'}` in `{r['zone']}` "
                    f"between `{r['start_hour']:02d}:00` and `{r['end_hour']:02d}:00`"
                )
                if rc_del.button("Remove", key=f"del_rule_{idx}"):
                    st.session_state["custom_rules"].pop(idx)
                    st.rerun()

            if st.button("Clear All Rules"):
                st.session_state["custom_rules"] = []
                st.rerun()

            matches = _evaluate_custom_rules(frames, rules)
            st.divider()
            if matches:
                st.error(f"{len(matches)} Custom Alert(s) Matched!")
                for m in matches:
                    st.markdown(
                        f"**[{m['severity']}] {m['name']}** — `{m['frame_id']}` @ `{m['timestamp']}` "
                        f"(`{m['zone']}`): {m['message']}"
                    )
                if cfg.has_telegram:
                    if st.button("📨 Send Matched Alerts to Telegram (+ YOLO Photo)", type="primary"):
                        sent = 0
                        last_err = ""
                        for m in matches:
                            caption = (
                                f"🚨 [{m['severity']}] {m['name']}\n"
                                f"Frame: {m['frame_id']} | Time: {m['timestamp']} | Zone: {m['zone']}\n"
                                f"{m['message']}"
                            )
                            ok, detail = send_telegram_alert(
                                cfg,
                                caption,
                                image_bytes=ann_map.get(m["frame_id"]),
                            )
                            if ok:
                                sent += 1
                            else:
                                last_err = detail
                        if sent:
                            st.success(f"Sent {sent}/{len(matches)} alert(s) to Telegram!")
                        if last_err:
                            st.warning(last_err)
            else:
                st.success("No frames currently match your custom alert rules.")
        else:
            st.info("No custom alert rules added yet. Add one above whenever you want alerts.")

        st.divider()
        st.subheader("📲 Telegram Phone Alerts")
        if cfg.has_telegram:
            st.success("Telegram Bot Connected (`TELEGRAM_BOT_TOKEN` & `TELEGRAM_CHAT_ID` set).")
            if st.button("Send Test Alert to Telegram"):
                ok, detail = send_telegram_alert(
                    cfg,
                    "✅ Drone Security Analyst test alert — Telegram notifications are working!",
                )
                if ok:
                    st.success(detail)
                else:
                    st.error(detail)
        else:
            st.caption(
                "Add `TELEGRAM_BOT_TOKEN` and `TELEGRAM_CHAT_ID` in your `.env` file "
                "(create a bot via `@BotFather` in Telegram) to receive instant phone alerts with YOLO photos."
            )

    with tab_search:
        st.subheader("Time-Bound Frame Index & Search")
        s1, s2, s3, s4 = st.columns([2, 1.2, 1, 1])
        q = s1.text_input("Search indexed frames", placeholder="e.g., truck, person, gate")
        z = s2.selectbox("Zone Filter", ["All"] + sorted({f.zone for f in frames}))
        t_start = s3.text_input("Start Time (HH:MM)", placeholder="00:00")
        t_end = s4.text_input("End Time (HH:MM)", placeholder="23:59")

        if vid_dur > 0:
            sec_range = st.slider(
                "Video Duration Time-Bound Filter (seconds)",
                min_value=0.0,
                max_value=float(max(1.0, vid_dur)),
                value=(0.0, float(max(1.0, vid_dur))),
                step=0.5,
            )
        else:
            sec_range = None

        if q.strip():
            matched = indexer.semantic_search(active_sid, q, llm_client=LLMClient(cfg), top_k=20)
            if z != "All":
                matched = [m for m in matched if m.zone == z]
            if t_start.strip() or t_end.strip():
                from src.indexer import _time_in_range

                matched = [
                    m for m in matched
                    if _time_in_range(m.timestamp, t_start.strip() or None, t_end.strip() or None)
                ]
        else:
            matched = indexer.query_frames(
                active_sid,
                zone=None if z == "All" else z,
                start_time=t_start.strip() or None,
                end_time=t_end.strip() or None,
            )

        if sec_range is not None:
            import re as _re

            filtered_by_sec = []
            for m in matched:
                hit = _re.search(r"at (?:t\+)?(\d+(?:\.\d+)?)s", m.description)
                if hit:
                    t_sec = float(hit.group(1))
                    if sec_range[0] <= t_sec <= sec_range[1]:
                        filtered_by_sec.append(m)
                else:
                    filtered_by_sec.append(m)
            matched = filtered_by_sec

        st.caption(f"Showing {len(matched)} of {len(frames)} indexed frame(s).")
        if matched:
            st.dataframe(
                pd.DataFrame(
                    [
                        {
                            "Frame": m.frame_id,
                            "Time": m.timestamp,
                            "Zone": m.zone,
                            "Log": m.formatted_log,
                            "Objects": ", ".join(o.label for o in m.objects) or "None",
                        }
                        for m in matched
                    ]
                ),
                use_container_width=True,
                hide_index=True,
            )
        else:
            st.info("No frames match your current search / time-bound filter.")

        st.divider()
        st.subheader("Ask a Follow-Up Question")
        qc1, qc2, qc3 = st.columns(3)
        quick_q = None
        if qc1.button("What objects were detected?", use_container_width=True):
            quick_q = "What objects were detected?"
        if qc2.button("Where was the truck?", use_container_width=True):
            quick_q = "Where was the truck?"
        if qc3.button("Summarize midnight activity", use_container_width=True):
            quick_q = "Were there any midnight alerts or person sightings?"

        with st.form("qa_form", clear_on_submit=True):
            qa_in, qa_btn = st.columns([4, 1])
            typed_q = qa_in.text_input(
                "Ask a question",
                placeholder="e.g., What objects were detected? Where was the truck?",
                label_visibility="collapsed",
            )
            ask_clicked = qa_btn.form_submit_button("Ask Agent", type="primary", use_container_width=True)

        active_q = quick_q or (typed_q.strip() if ask_clicked and typed_q.strip() else None)
        if active_q:
            with st.spinner("Searching indexed frames & generating answer..."):
                qa = SecurityQA(indexer=indexer, llm_client=LLMClient(cfg))
                st.session_state["qa_history"].append(qa.answer(active_sid, active_q))

        for item in reversed(st.session_state["qa_history"]):
            with st.chat_message("user"):
                st.write(item.question)
            with st.chat_message("assistant"):
                st.write(item.answer)
                if item.cited_frame_ids:
                    st.caption(f"Cited: {', '.join(item.cited_frame_ids)}")


if __name__ == "__main__":
    main()
