"""Deterministic security and safety alert rule engine."""

from __future__ import annotations

from src.config import AppConfig
from src.ingestion import format_zone_display, parse_hour
from src.schemas import FrameAnalysis, FrameInput, SecurityAlert

SENSITIVE_ZONES = {"main_gate", "perimeter", "backyard", "garage"}


class AlertEngine:
    """Evaluates security and drone safety rules independently of LLM availability."""

    def __init__(
        self,
        night_start_hour: int = 23,
        night_end_hour: int = 5,
        loiter_dwell_threshold: int = 2,
        max_safe_altitude_m: float = 120.0,
    ) -> None:
        """Initialize configurable security and safety rule thresholds."""
        self.night_start_hour = night_start_hour
        self.night_end_hour = night_end_hour
        self.loiter_dwell_threshold = loiter_dwell_threshold
        self.max_safe_altitude_m = max_safe_altitude_m
        self._consecutive_person_frames: dict[str, int] = {}

    @classmethod
    def from_config(cls, config: AppConfig) -> "AlertEngine":
        """Instantiate AlertEngine using AppConfig defaults."""
        return cls(
            night_start_hour=config.night_start_hour,
            night_end_hour=config.night_end_hour,
            loiter_dwell_threshold=config.loiter_dwell_threshold,
            max_safe_altitude_m=config.max_safe_altitude_m,
        )

    def reset(self) -> None:
        """Clear stateful dwell counters for a fresh monitoring session."""
        self._consecutive_person_frames.clear()

    def is_night_hour(self, timestamp: str) -> bool:
        """Return True if timestamp falls within configured after-hours window."""
        hour = parse_hour(timestamp)
        if self.night_start_hour > self.night_end_hour:
            return hour >= self.night_start_hour or hour < self.night_end_hour
        return self.night_start_hour <= hour < self.night_end_hour

    def evaluate(
        self, frame: FrameInput, analysis: FrameAnalysis
    ) -> list[SecurityAlert]:
        """Evaluate all security and safety rules for the current frame."""
        alerts: list[SecurityAlert] = []
        ts = frame.telemetry.timestamp
        zone = frame.telemetry.zone
        zone_disp = format_zone_display(zone)
        is_night = self.is_night_hour(ts)
        has_person = any(obj.category == "person" for obj in analysis.objects)
        has_vehicle = any(obj.category == "vehicle" for obj in analysis.objects)
        activity_lower = f"{analysis.activity} {analysis.formatted_log}".lower()

        if has_person:
            self._consecutive_person_frames[zone] = (
                self._consecutive_person_frames.get(zone, 0) + 1
            )
        else:
            self._consecutive_person_frames[zone] = 0

        dwell_count = self._consecutive_person_frames[zone]
        explicit_loitering = any(
            kw in activity_lower for kw in ("loiter", "climbing", "intruder", "tamper")
        )

        # Rule 1: After-hours person / loitering near sensitive zones
        if has_person and is_night and (zone in SENSITIVE_ZONES or explicit_loitering):
            is_critical = explicit_loitering or dwell_count >= self.loiter_dwell_threshold
            severity = "CRITICAL" if is_critical else "HIGH"
            alerts.append(
                SecurityAlert(
                    alert_id=f"alert_sec_{frame.frame_id}",
                    frame_id=frame.frame_id,
                    session_id=frame.session_id,
                    timestamp=ts,
                    zone=zone,
                    severity=severity,
                    rule_triggered="midnight_sensitive_zone_person",
                    title=f"{'Loitering' if is_critical else 'After-hours person'} at {zone_disp}",
                    message=f"Person loitering at {zone_disp}, {ts}.",
                    recommendation=(
                        analysis.recommended_action
                        or "Engage drone spotlight, sound deterrent chime, and notify property owner."
                    ),
                )
            )
        # Rule 2: Daytime persistent loitering dwell check (excludes routine single-frame passersby)
        elif has_person and zone in SENSITIVE_ZONES and (
            dwell_count >= self.loiter_dwell_threshold + 1 or "climbing" in activity_lower
        ):
            alerts.append(
                SecurityAlert(
                    alert_id=f"alert_dwell_{frame.frame_id}",
                    frame_id=frame.frame_id,
                    session_id=frame.session_id,
                    timestamp=ts,
                    zone=zone,
                    severity="MEDIUM",
                    rule_triggered="daytime_loitering_dwell",
                    title=f"Extended loitering at {zone_disp}",
                    message=f"Person lingering at {zone_disp} across {dwell_count} frames, {ts}.",
                    recommendation="Monitor subject continuously and verify identity.",
                )
            )

        # Rule 3: After-hours vehicle near perimeter/gate
        if has_vehicle and is_night and zone in {"main_gate", "perimeter"}:
            vehicle_labels = ", ".join(
                o.label for o in analysis.objects if o.category == "vehicle"
            )
            alerts.append(
                SecurityAlert(
                    alert_id=f"alert_veh_{frame.frame_id}",
                    frame_id=frame.frame_id,
                    session_id=frame.session_id,
                    timestamp=ts,
                    zone=zone,
                    severity="MEDIUM",
                    rule_triggered="night_vehicle_perimeter",
                    title=f"After-hours vehicle at {zone_disp}",
                    message=f"{vehicle_labels} detected at {zone_disp}, {ts}.",
                    recommendation="Log plate/appearance and check against authorized vehicles.",
                )
            )

        # Rule 4: Drone telemetry safety check
        if (
            frame.telemetry.altitude_m > self.max_safe_altitude_m
            or frame.telemetry.altitude_m < 0
            or frame.telemetry.drone_status == "fault"
        ):
            alerts.append(
                SecurityAlert(
                    alert_id=f"alert_safety_{frame.frame_id}",
                    frame_id=frame.frame_id,
                    session_id=frame.session_id,
                    timestamp=ts,
                    zone=zone,
                    severity="SAFETY",
                    rule_triggered="drone_telemetry_safety",
                    title="Drone telemetry safety anomaly",
                    message=(
                        f"Telemetry warning at {zone_disp}, {ts}: "
                        f"altitude={frame.telemetry.altitude_m}m, status={frame.telemetry.drone_status}."
                    ),
                    recommendation="Initiate automated Return-To-Dock (RTD) and inspect flight logs.",
                )
            )

        return alerts
