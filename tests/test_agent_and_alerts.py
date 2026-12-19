"""Offline unit tests for DroneSecurityAgent, RollingContext, and AlertEngine."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Optional

from src.agent import DroneSecurityAgent, RollingContext
from src.alerts import AlertEngine
from src.config import AppConfig
from src.ingestion import build_custom_frame
from src.llm_client import LLMClient


def _offline_config(tmp_path: Path) -> AppConfig:
    return AppConfig(
        gemini_api_key="",
        gemini_model="gemini-3.8-flash",
        gemini_embedding_model="gemini-embedding-2",
        app_mode="cached",
        sqlite_db_path=tmp_path / "test.db",
        samples_dir=tmp_path,
    )


def test_truck_logged_correctly(tmp_path: Path) -> None:
    """Blue Ford F150 at garage 12:00 must be detected and logged cleanly."""
    agent = DroneSecurityAgent(LLMClient(_offline_config(tmp_path)))
    ctx = RollingContext()
    frame = build_custom_frame(
        frame_description="Blue Ford F150 pickup truck spotted parking near garage.",
        timestamp="12:00",
        zone="garage",
    )

    analysis = agent.analyze_frame(frame, ctx)

    assert "Blue Ford F150" in analysis.formatted_log
    assert "garage" in analysis.formatted_log
    assert "12:00" in analysis.formatted_log
    assert any(o.category == "vehicle" and "Ford F150" in o.label for o in analysis.objects)


def test_midnight_loitering_alert_raised(tmp_path: Path) -> None:
    """Person loitering at main gate at 00:01 must trigger a CRITICAL alert."""
    cfg = _offline_config(tmp_path)
    agent = DroneSecurityAgent(LLMClient(cfg))
    alerts_engine = AlertEngine.from_config(cfg)
    ctx = RollingContext()

    frame = build_custom_frame(
        frame_description="Unknown person in dark hoodie loitering near main gate at midnight.",
        timestamp="00:01",
        zone="main_gate",
    )
    analysis = agent.analyze_frame(frame, ctx)
    alerts = alerts_engine.evaluate(frame, analysis)

    assert len(alerts) == 1
    assert alerts[0].severity == "CRITICAL"
    assert alerts[0].message == "Person loitering at main gate, 00:01."
    assert alerts[0].recommendation


def test_daytime_person_no_midnight_alert(tmp_path: Path) -> None:
    """Single-frame daytime person checking mailbox should not trigger security alerts."""
    cfg = _offline_config(tmp_path)
    agent = DroneSecurityAgent(LLMClient(cfg))
    alerts_engine = AlertEngine.from_config(cfg)
    ctx = RollingContext()

    frame = build_custom_frame(
        frame_description="A person in a safety vest walking near main gate during daytime.",
        timestamp="14:10",
        zone="main_gate",
    )
    analysis = agent.analyze_frame(frame, ctx)
    alerts = alerts_engine.evaluate(frame, analysis)

    assert alerts == []


def test_repeat_vehicle_context_count(tmp_path: Path) -> None:
    """Rolling context must track repeat appearances of the same vehicle."""
    agent = DroneSecurityAgent(LLMClient(_offline_config(tmp_path)))
    ctx = RollingContext()

    f1 = build_custom_frame(
        frame_description="Blue Ford F150 spotted at garage.",
        timestamp="12:00",
        zone="garage",
        frame_index=1,
    )
    f2 = build_custom_frame(
        frame_description="Blue Ford F150 entered driveway again.",
        timestamp="17:45",
        zone="driveway",
        frame_index=2,
    )

    agent.analyze_frame(f1, ctx)
    a2 = agent.analyze_frame(f2, ctx)

    assert ctx.repeat_entities()["blue ford f150"] == 2
    assert "entry #2 today" in a2.formatted_log


def test_drone_altitude_safety_alert(tmp_path: Path) -> None:
    """Drone altitude exceeding safety ceiling must raise a SAFETY alert."""
    cfg = _offline_config(tmp_path)
    agent = DroneSecurityAgent(LLMClient(cfg))
    alerts_engine = AlertEngine.from_config(cfg)
    ctx = RollingContext()

    frame = build_custom_frame(
        frame_description="Clear perimeter lawn.",
        timestamp="15:00",
        zone="perimeter",
        altitude_m=135.0,
    )
    analysis = agent.analyze_frame(frame, ctx)
    alerts = alerts_engine.evaluate(frame, analysis)

    assert any(al.severity == "SAFETY" for al in alerts)


def test_mocked_live_llm_client_path(tmp_path: Path) -> None:
    """Verify agent consumes structured JSON responses from a live-like LLMClient."""

    class _MockLLMClient(LLMClient):
        def generate_structured(
            self,
            prompt: str,
            schema: Any,
            image_bytes: Optional[bytes] = None,
            max_retries: int = 2,
        ) -> Optional[dict[str, Any]]:
            return {
                "objects": [
                    {
                        "label": "Blue Ford F150",
                        "category": "vehicle",
                        "color": "blue",
                        "attributes": ["truck"],
                        "confidence": 0.98,
                    }
                ],
                "activity": "Pickup truck arriving at garage",
                "formatted_log": "Blue Ford F150 spotted at garage, 12:00.",
                "risk_level": "low",
                "reasoning": "Daytime authorized-looking arrival.",
                "recommended_action": "Log vehicle entry.",
            }

    agent = DroneSecurityAgent(_MockLLMClient(_offline_config(tmp_path)))
    ctx = RollingContext()
    frame = build_custom_frame(
        frame_description="Visual frame bytes",
        timestamp="12:00",
        zone="garage",
    )

    analysis = agent.analyze_frame(frame, ctx)

    assert analysis.used_fallback is False
    assert analysis.formatted_log == "Blue Ford F150 spotted at garage, 12:00."
    assert analysis.objects[0].confidence == 0.98
