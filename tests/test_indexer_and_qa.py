"""Offline unit tests for FrameIndexer, pipeline orchestration, and SecurityQA."""

from __future__ import annotations

from pathlib import Path

from src.config import BASE_DIR, AppConfig
from src.indexer import FrameIndexer
from src.ingestion import load_simulated_scenario
from src.llm_client import LLMClient
from src.pipeline import run_monitoring_session
from src.qa import SecurityQA


def _offline_config(tmp_path: Path) -> AppConfig:
    return AppConfig(
        gemini_api_key="",
        gemini_model="gemini-3.8-flash",
        gemini_embedding_model="gemini-embedding-2",
        app_mode="cached",
        sqlite_db_path=tmp_path / "test_index.db",
        samples_dir=BASE_DIR / "data" / "samples",
    )


def test_frame_index_query_by_object_and_time(tmp_path: Path) -> None:
    """Indexing a scenario supports object filter, time window, and semantic search."""
    cfg = _offline_config(tmp_path)
    frames = load_simulated_scenario(cfg.samples_dir / "default_24h_security.json")
    indexer = FrameIndexer(cfg.sqlite_db_path)
    llm_client = LLMClient(cfg)

    result = run_monitoring_session(frames, cfg, indexer=indexer, llm_client=llm_client)

    assert result.summary.total_frames == len(frames)
    assert result.repeat_entities["blue ford f150"] == 2

    truck_frames = indexer.query_frames(
        session_id=result.session_id, object_query="truck"
    )
    assert len(truck_frames) == 2
    assert {f.timestamp for f in truck_frames} == {"12:00", "17:45"}

    noon_frames = indexer.query_frames(
        session_id=result.session_id, start_time="11:30", end_time="13:00"
    )
    assert len(noon_frames) == 1
    assert noon_frames[0].zone == "garage"

    semantic_trucks = indexer.semantic_search(
        session_id=result.session_id,
        query="show all truck events",
        llm_client=llm_client,
        top_k=4,
    )
    assert any("Ford F150" in f.formatted_log for f in semantic_trucks[:2])


def test_overnight_time_range_query(tmp_path: Path) -> None:
    """Overnight start_time > end_time range must capture 00:01 midnight events."""
    cfg = _offline_config(tmp_path)
    frames = load_simulated_scenario(cfg.samples_dir / "default_24h_security.json")
    indexer = FrameIndexer(cfg.sqlite_db_path)
    result = run_monitoring_session(frames, cfg, indexer=indexer)

    midnight_frames = indexer.query_frames(
        session_id=result.session_id, start_time="23:30", end_time="00:30"
    )
    assert len(midnight_frames) == 2
    assert all(f.alert_triggered for f in midnight_frames)


def test_followup_qa_grounded(tmp_path: Path) -> None:
    """Follow-up Q&A must answer object, repeat-count, and alert questions accurately."""
    cfg = _offline_config(tmp_path)
    frames = load_simulated_scenario(cfg.samples_dir / "default_24h_security.json")
    indexer = FrameIndexer(cfg.sqlite_db_path)
    llm_client = LLMClient(cfg)
    result = run_monitoring_session(frames, cfg, indexer=indexer, llm_client=llm_client)

    qa = SecurityQA(indexer=indexer, llm_client=llm_client)

    obj_ans = qa.answer(result.session_id, "What objects were in the video?")
    assert "Blue Ford F150" in obj_ans.answer
    assert "Person" in obj_ans.answer
    assert len(obj_ans.cited_frame_ids) > 0

    count_ans = qa.answer(result.session_id, "How many times did the blue truck enter?")
    assert "2 frame(s)" in count_ans.answer

    alert_ans = qa.answer(result.session_id, "Were there any midnight security alerts?")
    assert "00:01" in alert_ans.answer
    assert "frame_007" in alert_ans.cited_frame_ids

    missing_ans = qa.answer(result.session_id, "Is there a helicopter?")
    assert missing_ans.answer == "No, helicopter was not detected."
    assert missing_ans.cited_frame_ids == []
