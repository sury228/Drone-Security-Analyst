"""Drone Security Analyst Agent: frame analysis, rolling context, and summaries."""

from __future__ import annotations

import re
from collections import Counter
from typing import Optional

from pydantic import BaseModel, Field

from src.ingestion import format_zone_display, parse_hour
from src.llm_client import LLMClient
from src.schemas import (
    DetectedObject,
    FrameAnalysis,
    FrameInput,
    SecurityAlert,
)

_VEHICLE_PATTERNS: list[tuple[str, str]] = [
    (r"\b(blue\s+ford\s+f-?150)\b", "Blue Ford F150"),
    (r"\b(ford\s+f-?150)\b", "Ford F150"),
    (r"\b(white\s+delivery\s+van)\b", "White Delivery Van"),
    (r"\b(delivery\s+van)\b", "Delivery Van"),
    (r"\b(black\s+sedan)\b", "Black Sedan"),
    (r"\b(pickup\s+truck|truck)\b", "Truck"),
    (r"\b(sedan|car|suv|van|vehicle)\b", "Vehicle"),
]

_COLOR_WORDS = ("blue", "white", "black", "red", "silver", "gray", "grey", "dark")


class _LLMFrameSchema(BaseModel):
    """Schema requested from Gemini structured output."""

    objects: list[DetectedObject] = Field(default_factory=list)
    activity: str
    formatted_log: str
    risk_level: str = "low"
    reasoning: str = ""
    recommended_action: Optional[str] = None


class RollingContext:
    """Tracks detected entities and recent frame observations across a session."""

    def __init__(self, max_history: int = 8) -> None:
        """Initialize empty session memory."""
        self.entity_counts: Counter[str] = Counter()
        self.history: list[str] = []
        self.max_history = max_history

    def update(self, analysis: FrameAnalysis) -> None:
        """Record detected objects and concise log into rolling memory."""
        seen_in_frame: set[str] = set()
        for obj in analysis.objects:
            key = obj.label.strip().lower()
            if key and key not in seen_in_frame:
                self.entity_counts[key] += 1
                seen_in_frame.add(key)

        self.history.append(
            f"[{analysis.timestamp} | {analysis.zone}] {analysis.formatted_log}"
        )
        if len(self.history) > self.max_history:
            self.history = self.history[-self.max_history :]

    def render_prompt_context(self) -> str:
        """Format rolling context for inclusion in LLM prompts."""
        counts_str = (
            ", ".join(f"{k}: {v}" for k, v in self.entity_counts.items())
            or "None yet"
        )
        recent = "\n".join(self.history) or "No prior frames."
        return f"Entity appearances so far: {counts_str}\nRecent frames:\n{recent}"

    def repeat_entities(self) -> dict[str, int]:
        """Return entities seen more than once in the current session."""
        return {k: v for k, v in self.entity_counts.items() if v > 1}


class DroneSecurityAgent:
    """Analyzes drone frames with rolling context and generates session summaries."""

    def __init__(self, llm_client: LLMClient) -> None:
        """Initialize agent with an LLMClient."""
        self.llm_client = llm_client

    def analyze_frame(
        self, frame: FrameInput, context: RollingContext
    ) -> FrameAnalysis:
        """Analyze a single frame using Gemini if enabled, or deterministic fallback."""
        prompt = self._build_frame_prompt(frame, context)
        raw_llm = self.llm_client.generate_structured(
            prompt=prompt,
            schema=_LLMFrameSchema,
            image_bytes=frame.image_bytes,
        )

        if raw_llm is not None:
            risk = str(raw_llm.get("risk_level", "low")).lower()
            if risk not in ("low", "medium", "high", "critical"):
                risk = "low"
            parsed_objs = [
                DetectedObject.model_validate(o) for o in raw_llm.get("objects", [])
            ]
            analysis = FrameAnalysis(
                frame_id=frame.frame_id,
                timestamp=frame.telemetry.timestamp,
                zone=frame.telemetry.zone,
                objects=parsed_objs,
                activity=str(raw_llm.get("activity", "Monitored scene")),
                formatted_log=str(
                    raw_llm.get(
                        "formatted_log",
                        f"Activity at {format_zone_display(frame.telemetry.zone)}, {frame.telemetry.timestamp}.",
                    )
                ),
                risk_level=risk,  # type: ignore[arg-type]
                reasoning=str(raw_llm.get("reasoning", "")),
                recommended_action=raw_llm.get("recommended_action"),
                used_fallback=False,
            )
        else:
            analysis = self._heuristic_analyze(frame, context)

        context.update(analysis)
        return analysis

    def summarize_session(
        self,
        analyses: list[FrameAnalysis],
        alerts: list[SecurityAlert],
        context: RollingContext,
    ) -> str:
        """Produce a one-sentence AI summary of the monitored session."""
        if not analyses:
            return "No frames were analyzed during this monitoring session."

        timeline = "\n".join(
            f"- {a.timestamp} ({a.zone}): {a.formatted_log}" for a in analyses
        )
        alert_text = "\n".join(
            f"- [{al.severity}] {al.message}" for al in alerts
        ) or "No alerts."
        repeats = context.repeat_entities()

        prompt = (
            "Summarize this drone property security monitoring session in EXACTLY ONE "
            "clear, informative sentence mentioning key vehicles/people, repeat visits, "
            "and any critical alerts.\n\n"
            f"Timeline:\n{timeline}\n\n"
            f"Repeat Entities: {repeats}\n\n"
            f"Alerts:\n{alert_text}"
        )
        llm_summary = self.llm_client.generate_text(prompt)
        if llm_summary:
            first_sentence = llm_summary.replace("\n", " ").strip()
            return first_sentence

        return self._deterministic_summary(analyses, alerts, repeats)

    def _build_frame_prompt(
        self, frame: FrameInput, context: RollingContext
    ) -> str:
        """Build structured multimodal analysis prompt with telemetry and memory."""
        desc = frame.frame_description or "Analyze the attached camera frame."
        return (
            "You are a Drone Security Analyst Agent watching a fixed property.\n"
            "Analyze the telemetry and frame content together.\n"
            f"Telemetry: time={frame.telemetry.timestamp}, zone={frame.telemetry.zone}, "
            f"altitude={frame.telemetry.altitude_m}m, status={frame.telemetry.drone_status}\n"
            f"Frame Description/Hint: {desc}\n\n"
            f"Session Memory:\n{context.render_prompt_context()}\n\n"
            "Return structured JSON with detected objects (label, category, color, attributes), "
            "concise activity, formatted_log like 'Blue Ford F150 spotted at garage, 12:00.', "
            "risk_level (low/medium/high/critical), reasoning (noting repeat visits if any), "
            "and recommended_action."
        )

    def _heuristic_analyze(
        self, frame: FrameInput, context: RollingContext
    ) -> FrameAnalysis:
        """Offline deterministic parser for simulated frames or fallback mode."""
        desc = frame.frame_description or "Routine aerial frame capture"
        lower = desc.lower()
        zone_disp = format_zone_display(frame.telemetry.zone)
        ts = frame.telemetry.timestamp
        hour = parse_hour(ts)

        objects: list[DetectedObject] = []
        matched_vehicle = self._extract_vehicle(lower)
        if matched_vehicle:
            color = next((c for c in _COLOR_WORDS if c in matched_vehicle.lower()), None)
            attrs = ["truck"] if "f150" in matched_vehicle.lower() or "truck" in lower else []
            objects.append(
                DetectedObject(
                    label=matched_vehicle,
                    category="vehicle",
                    color=color,
                    attributes=attrs,
                    confidence=0.94,
                )
            )

        if any(w in lower for w in ("person", "courier", "intruder", "man", "woman", "someone")):
            attrs: list[str] = []
            if "loitering" in lower or "climbing" in lower:
                attrs.append("loitering")
            if "hoodie" in lower or "dark" in lower:
                attrs.append("dark clothing")
            if "safety vest" in lower or "courier" in lower:
                attrs.append("service/delivery")
            objects.append(
                DetectedObject(
                    label="Person",
                    category="person",
                    attributes=attrs,
                    confidence=0.92,
                )
            )

        if "package" in lower or "parcel" in lower:
            objects.append(
                DetectedObject(label="Package", category="package", confidence=0.88)
            )

        if any(w in lower for w in ("dog", "cat", "animal", "deer")):
            objects.append(
                DetectedObject(label="Animal", category="animal", confidence=0.85)
            )

        is_night = hour >= 23 or hour < 5
        if any("loitering" in o.attributes for o in objects) and is_night:
            risk = "critical"
            formatted_log = f"Person loitering at {zone_disp}, {ts}."
            rec = "Activate spotlight/siren and notify property owner immediately."
        elif "climbing" in lower and is_night:
            risk = "critical"
            formatted_log = f"Person climbing near {zone_disp}, {ts}."
            rec = "Trigger perimeter alarm and dispatch security response."
        elif matched_vehicle:
            prev_count = context.entity_counts.get(matched_vehicle.lower(), 0)
            repeat_note = f" (entry #{prev_count + 1} today)" if prev_count >= 1 else ""
            formatted_log = f"{matched_vehicle} spotted at {zone_disp}, {ts}{repeat_note}."
            risk = "medium" if is_night else "low"
            rec = (
                "Verify vehicle authorization for after-hours entry."
                if is_night
                else "Log vehicle arrival in property ledger."
            )
        elif objects:
            lead = objects[0].label
            formatted_log = f"{lead} spotted at {zone_disp}, {ts}."
            risk = "medium" if is_night and objects[0].category == "person" else "low"
            rec = "Continue routine monitoring."
        else:
            formatted_log = f"All clear at {zone_disp}, {ts}."
            risk = "low"
            rec = "No action needed."

        reasoning = f"Heuristic analysis over telemetry ({zone_disp} @ {ts}) and frame text."
        if matched_vehicle and context.entity_counts.get(matched_vehicle.lower(), 0) >= 1:
            reasoning += f" Repeat detection of {matched_vehicle} in session context."

        return FrameAnalysis(
            frame_id=frame.frame_id,
            timestamp=ts,
            zone=frame.telemetry.zone,
            objects=objects,
            activity=desc,
            formatted_log=formatted_log,
            risk_level=risk,  # type: ignore[arg-type]
            reasoning=reasoning,
            recommended_action=rec,
            used_fallback=True,
        )

    @staticmethod
    def _extract_vehicle(lower_text: str) -> Optional[str]:
        """Match known vehicle descriptions cleanly from text."""
        for pattern, canonical in _VEHICLE_PATTERNS:
            if re.search(pattern, lower_text):
                return canonical
        return None

    @staticmethod
    def _deterministic_summary(
        analyses: list[FrameAnalysis],
        alerts: list[SecurityAlert],
        repeats: dict[str, int],
    ) -> str:
        """Build a concise fallback one-sentence executive summary."""
        repeat_clause = ""
        if repeats:
            top_entity, count = next(iter(repeats.items()))
            repeat_clause = f", including {count} appearances of {top_entity.title()}"
        if alerts:
            top_alert = alerts[0]
            return (
                f"Across {len(analyses)} monitored frames{repeat_clause}, the drone raised "
                f"{len(alerts)} alert(s) led by {top_alert.severity}: {top_alert.message}"
            )
        return (
            f"Across {len(analyses)} monitored frames{repeat_clause}, property activity "
            f"remained routine with zero security alerts."
        )
