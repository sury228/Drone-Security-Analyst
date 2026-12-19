"""End-to-end session orchestration pipeline connecting ingestion, agent, alerts, and indexing."""

from __future__ import annotations

from dataclasses import dataclass

from src.agent import DroneSecurityAgent, RollingContext
from src.alerts import AlertEngine
from src.config import AppConfig
from src.indexer import FrameIndexer
from src.llm_client import LLMClient
from src.schemas import FrameAnalysis, FrameInput, SecurityAlert, SessionSummary


@dataclass
class PipelineResult:
    """Complete output of running a monitoring session."""

    session_id: str
    analyses: list[FrameAnalysis]
    alerts: list[SecurityAlert]
    summary: SessionSummary
    repeat_entities: dict[str, int]


def run_monitoring_session(
    frames: list[FrameInput],
    config: AppConfig,
    indexer: FrameIndexer | None = None,
    llm_client: LLMClient | None = None,
    alert_engine: AlertEngine | None = None,
    clear_existing: bool = True,
) -> PipelineResult:
    """Process a batch of frames through analysis, alerting, indexing, and summarization."""
    resolved_client = llm_client or LLMClient(config)
    resolved_indexer = indexer or FrameIndexer(config.sqlite_db_path)
    resolved_alerts = alert_engine or AlertEngine.from_config(config)
    resolved_alerts.reset()

    session_id = frames[0].session_id if frames else "empty_session"
    if clear_existing and frames:
        resolved_indexer.clear_session(session_id)

    agent = DroneSecurityAgent(resolved_client)
    context = RollingContext()
    analyses: list[FrameAnalysis] = []
    all_alerts: list[SecurityAlert] = []

    for frame in frames:
        analysis = agent.analyze_frame(frame, context)
        frame_alerts = resolved_alerts.evaluate(frame, analysis)
        embed_input = (
            f"{analysis.timestamp} {analysis.zone} {analysis.formatted_log} "
            f"{analysis.activity} {' '.join(o.label for o in analysis.objects)}"
        )
        embedding, _ = resolved_client.embed_text(embed_input)
        resolved_indexer.index_frame(frame, analysis, frame_alerts, embedding)

        analyses.append(analysis)
        all_alerts.extend(frame_alerts)

    one_sentence = agent.summarize_session(analyses, all_alerts, context)
    unique_objs = sorted({obj.label for a in analyses for obj in a.objects})
    repeats = context.repeat_entities()

    summary = SessionSummary(
        session_id=session_id,
        total_frames=len(analyses),
        unique_objects=unique_objs,
        repeat_entities=repeats,
        total_alerts=len(all_alerts),
        one_sentence_summary=one_sentence,
    )
    resolved_indexer.save_session_summary(summary)

    return PipelineResult(
        session_id=session_id,
        analyses=analyses,
        alerts=all_alerts,
        summary=summary,
        repeat_entities=repeats,
    )
