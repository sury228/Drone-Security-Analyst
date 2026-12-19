"""Pydantic data contracts for telemetry, frame analysis, alerts, indexing, and Q&A."""

from __future__ import annotations

from typing import Literal, Optional

from pydantic import BaseModel, Field


class TelemetryFrame(BaseModel):
    """Drone telemetry snapshot paired with a video frame."""

    timestamp: str = Field(..., description="Timestamp in HH:MM or ISO-8601 format.")
    zone: str = Field(..., description="Property zone such as main_gate or garage.")
    latitude: float = Field(default=18.5204, description="Drone GPS latitude.")
    longitude: float = Field(default=73.8567, description="Drone GPS longitude.")
    altitude_m: float = Field(default=12.0, description="Drone altitude in meters.")
    drone_status: Literal["docked", "hovering", "patrolling", "returning", "fault"] = (
        Field(default="docked", description="Operational state of the drone.")
    )


class FrameInput(BaseModel):
    """Input unit combining telemetry and visual/simulated frame payload."""

    frame_id: str = Field(..., description="Unique identifier for the frame.")
    session_id: str = Field(default="default_session", description="Monitoring run ID.")
    telemetry: TelemetryFrame
    frame_description: Optional[str] = Field(
        default=None,
        description="Textual description for simulated frames.",
    )
    image_bytes: Optional[bytes] = Field(
        default=None,
        description="Raw JPEG/PNG frame bytes extracted from video or uploaded image.",
    )
    source_type: Literal["simulated", "custom", "video"] = Field(default="simulated")


class DetectedObject(BaseModel):
    """Structured representation of a detected entity in a frame."""

    label: str = Field(..., description="Normalized entity name, e.g. 'blue Ford F150'.")
    category: Literal["vehicle", "person", "package", "animal", "other"] = Field(
        default="other"
    )
    color: Optional[str] = Field(default=None)
    attributes: list[str] = Field(default_factory=list)
    confidence: float = Field(default=0.9, ge=0.0, le=1.0)


class FrameAnalysis(BaseModel):
    """Structured agent output for a single analyzed frame."""

    frame_id: str
    timestamp: str
    zone: str
    objects: list[DetectedObject] = Field(default_factory=list)
    activity: str = Field(..., description="Concise summary of observed activity.")
    formatted_log: str = Field(
        ...,
        description="Human-readable log, e.g. 'Blue Ford F150 spotted at garage, 12:00.'",
    )
    risk_level: Literal["low", "medium", "high", "critical"] = Field(default="low")
    reasoning: str = Field(default="")
    recommended_action: Optional[str] = Field(default=None)
    used_fallback: bool = Field(default=False)


class SecurityAlert(BaseModel):
    """Security or safety alert generated from rules and agent reasoning."""

    alert_id: str
    frame_id: str
    session_id: str
    timestamp: str
    zone: str
    severity: Literal["LOW", "MEDIUM", "HIGH", "CRITICAL", "SAFETY"]
    rule_triggered: str
    title: str
    message: str
    recommendation: str


class IndexedFrame(BaseModel):
    """Frame record persisted in SQLite for querying and semantic search."""

    frame_id: str
    session_id: str
    timestamp: str
    zone: str
    altitude_m: float
    description: str
    formatted_log: str
    objects: list[DetectedObject] = Field(default_factory=list)
    alert_triggered: bool = False
    similarity_score: Optional[float] = None


class SessionSummary(BaseModel):
    """Executive summary and aggregated statistics for a monitoring session."""

    session_id: str
    total_frames: int
    unique_objects: list[str]
    repeat_entities: dict[str, int]
    total_alerts: int
    one_sentence_summary: str


class QAResponse(BaseModel):
    """Grounded follow-up question answer citing indexed frames."""

    question: str
    answer: str
    cited_frame_ids: list[str] = Field(default_factory=list)
    used_fallback: bool = False
