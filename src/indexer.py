"""SQLite frame-by-frame indexer with structured filters and vector search."""

from __future__ import annotations

import json
import re
import sqlite3
from pathlib import Path
from typing import Optional

import numpy as np

from src.llm_client import LLMClient, compute_local_embedding
from src.schemas import (
    DetectedObject,
    FrameAnalysis,
    FrameInput,
    IndexedFrame,
    SecurityAlert,
    SessionSummary,
)


def _hhmm_to_minutes(ts: str) -> Optional[int]:
    """Convert HH:MM or ISO timestamp to minutes since midnight."""
    cleaned = ts.strip()
    if "T" in cleaned:
        cleaned = cleaned.split("T", maxsplit=1)[1]
    parts = cleaned.split(":")
    if len(parts) < 2:
        return None
    try:
        return int(parts[0]) * 60 + int(parts[1][:2])
    except ValueError:
        return None


def _time_in_range(ts: str, start_time: Optional[str], end_time: Optional[str]) -> bool:
    """Return True if timestamp falls inside [start_time, end_time], supporting midnight wrap."""
    if not start_time and not end_time:
        return True
    cur = _hhmm_to_minutes(ts)
    if cur is None:
        return True
    start = _hhmm_to_minutes(start_time) if start_time else 0
    end = _hhmm_to_minutes(end_time) if end_time else 23 * 60 + 59
    if start is None or end is None:
        return True
    if start <= end:
        return start <= cur <= end
    return cur >= start or cur <= end


def _cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    """Compute cosine similarity safely between two 1D vectors."""
    denom = float(np.linalg.norm(a) * np.linalg.norm(b))
    if denom == 0.0:
        return 0.0
    return float(np.dot(a, b) / denom)


class FrameIndexer:
    """Persists frame-by-frame metadata, alerts, and embeddings in SQLite."""

    def __init__(self, db_path: Path) -> None:
        """Initialize SQLite connection target and ensure schema exists."""
        self.db_path = db_path
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        """Create a SQLite connection with row factory enabled."""
        conn = sqlite3.connect(str(self.db_path))
        conn.row_factory = sqlite3.Row
        return conn

    def _init_schema(self) -> None:
        """Create tables if they do not yet exist."""
        with self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS frames (
                    session_id TEXT NOT NULL,
                    frame_id TEXT NOT NULL,
                    timestamp TEXT NOT NULL,
                    zone TEXT NOT NULL,
                    altitude_m REAL NOT NULL,
                    description TEXT NOT NULL,
                    formatted_log TEXT NOT NULL,
                    objects_json TEXT NOT NULL,
                    alert_triggered INTEGER NOT NULL DEFAULT 0,
                    embedding_blob BLOB,
                    PRIMARY KEY (session_id, frame_id)
                );

                CREATE TABLE IF NOT EXISTS alerts (
                    session_id TEXT NOT NULL,
                    alert_id TEXT NOT NULL,
                    frame_id TEXT NOT NULL,
                    timestamp TEXT NOT NULL,
                    zone TEXT NOT NULL,
                    severity TEXT NOT NULL,
                    rule_triggered TEXT NOT NULL,
                    title TEXT NOT NULL,
                    message TEXT NOT NULL,
                    recommendation TEXT NOT NULL,
                    PRIMARY KEY (session_id, alert_id)
                );

                CREATE TABLE IF NOT EXISTS sessions (
                    session_id TEXT PRIMARY KEY,
                    one_sentence_summary TEXT NOT NULL,
                    repeat_entities_json TEXT NOT NULL
                );
                """
            )

    def clear_session(self, session_id: str) -> None:
        """Delete existing records for a session before re-indexing."""
        with self._connect() as conn:
            conn.execute("DELETE FROM frames WHERE session_id = ?", (session_id,))
            conn.execute("DELETE FROM alerts WHERE session_id = ?", (session_id,))
            conn.execute("DELETE FROM sessions WHERE session_id = ?", (session_id,))

    def index_frame(
        self,
        frame: FrameInput,
        analysis: FrameAnalysis,
        alerts: list[SecurityAlert],
        embedding: list[float],
    ) -> None:
        """Insert or update a frame record and its associated alerts."""
        emb_blob = np.asarray(embedding, dtype=np.float32).tobytes()
        objects_json = json.dumps([o.model_dump() for o in analysis.objects])
        desc = f"{analysis.activity} | {analysis.formatted_log}".strip(" |")

        with self._connect() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO frames (
                    session_id, frame_id, timestamp, zone, altitude_m,
                    description, formatted_log, objects_json, alert_triggered, embedding_blob
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    frame.session_id,
                    frame.frame_id,
                    analysis.timestamp,
                    analysis.zone,
                    frame.telemetry.altitude_m,
                    desc,
                    analysis.formatted_log,
                    objects_json,
                    1 if alerts else 0,
                    emb_blob,
                ),
            )
            for al in alerts:
                conn.execute(
                    """
                    INSERT OR REPLACE INTO alerts (
                        session_id, alert_id, frame_id, timestamp, zone,
                        severity, rule_triggered, title, message, recommendation
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        al.session_id,
                        al.alert_id,
                        al.frame_id,
                        al.timestamp,
                        al.zone,
                        al.severity,
                        al.rule_triggered,
                        al.title,
                        al.message,
                        al.recommendation,
                    ),
                )

    def save_session_summary(self, summary: SessionSummary) -> None:
        """Persist session-level summary and repeat entity counts."""
        with self._connect() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO sessions (
                    session_id, one_sentence_summary, repeat_entities_json
                ) VALUES (?, ?, ?)
                """,
                (
                    summary.session_id,
                    summary.one_sentence_summary,
                    json.dumps(summary.repeat_entities),
                ),
            )

    def get_session_summary(self, session_id: str) -> Optional[SessionSummary]:
        """Load persisted SessionSummary for a given session_id."""
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM sessions WHERE session_id = ?", (session_id,)
            ).fetchone()
            if not row:
                return None
            frames = self.query_frames(session_id=session_id)
            alerts = self.get_alerts(session_id=session_id)

        unique_objs = sorted(
            {obj.label for f in frames for obj in f.objects}
        )
        return SessionSummary(
            session_id=session_id,
            total_frames=len(frames),
            unique_objects=unique_objs,
            repeat_entities=json.loads(row["repeat_entities_json"]),
            total_alerts=len(alerts),
            one_sentence_summary=row["one_sentence_summary"],
        )

    def get_alerts(self, session_id: str) -> list[SecurityAlert]:
        """Retrieve all alerts for a session in insertion order."""
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM alerts WHERE session_id = ? ORDER BY rowid ASC",
                (session_id,),
            ).fetchall()
        return [
            SecurityAlert(
                alert_id=r["alert_id"],
                frame_id=r["frame_id"],
                session_id=r["session_id"],
                timestamp=r["timestamp"],
                zone=r["zone"],
                severity=r["severity"],
                rule_triggered=r["rule_triggered"],
                title=r["title"],
                message=r["message"],
                recommendation=r["recommendation"],
            )
            for r in rows
        ]

    def query_frames(
        self,
        session_id: str,
        object_query: Optional[str] = None,
        zone: Optional[str] = None,
        start_time: Optional[str] = None,
        end_time: Optional[str] = None,
        alerts_only: bool = False,
    ) -> list[IndexedFrame]:
        """Query indexed frames using structured filters (object, zone, time, alerts)."""
        sql = "SELECT * FROM frames WHERE session_id = ?"
        params: list[object] = [session_id]
        if zone and zone.lower() != "all":
            sql += " AND zone = ?"
            params.append(zone.lower())
        if alerts_only:
            sql += " AND alert_triggered = 1"
        sql += " ORDER BY rowid ASC"

        with self._connect() as conn:
            rows = conn.execute(sql, params).fetchall()

        obj_needle = (object_query or "").strip().lower()
        results: list[IndexedFrame] = []
        for r in rows:
            if not _time_in_range(r["timestamp"], start_time, end_time):
                continue
            objects = [
                DetectedObject.model_validate(o)
                for o in json.loads(r["objects_json"])
            ]
            if obj_needle and not self._matches_object_query(r, objects, obj_needle):
                continue
            results.append(self._row_to_indexed_frame(r, objects))
        return results

    def semantic_search(
        self,
        session_id: str,
        query: str,
        llm_client: Optional[LLMClient] = None,
        top_k: int = 5,
    ) -> list[IndexedFrame]:
        """Search frames using vector similarity combined with lexical relevance."""
        clean_q = query.strip()
        if not clean_q:
            return self.query_frames(session_id=session_id)[:top_k]

        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM frames WHERE session_id = ? ORDER BY rowid ASC",
                (session_id,),
            ).fetchall()
        if not rows:
            return []

        if llm_client is not None:
            q_vec_list, _ = llm_client.embed_text(clean_q)
        else:
            q_vec_list = compute_local_embedding(clean_q)
        q_vec = np.asarray(q_vec_list, dtype=np.float32)
        local_q_vec = np.asarray(compute_local_embedding(clean_q), dtype=np.float32)

        q_tokens = {
            t
            for t in re.findall(r"[a-z0-9]+", clean_q.lower())
            if t not in {"show", "all", "the", "events", "event", "frames", "find", "in", "at", "near"}
        }

        scored: list[tuple[float, IndexedFrame]] = []
        for r in rows:
            objects = [
                DetectedObject.model_validate(o)
                for o in json.loads(r["objects_json"])
            ]
            searchable_blob = self._build_searchable_text(r, objects)
            blob_tokens = set(re.findall(r"[a-z0-9]+", searchable_blob))
            lexical_overlap = (
                len(q_tokens & blob_tokens) / max(1, len(q_tokens))
                if q_tokens
                else 0.0
            )

            emb_raw = r["embedding_blob"]
            cos_sim = 0.0
            if emb_raw:
                f_vec = np.frombuffer(emb_raw, dtype=np.float32)
                if f_vec.shape == q_vec.shape:
                    cos_sim = _cosine_similarity(q_vec, f_vec)
                elif f_vec.shape == local_q_vec.shape:
                    cos_sim = _cosine_similarity(local_q_vec, f_vec)

            combined_score = round(0.55 * max(0.0, cos_sim) + 0.45 * lexical_overlap, 4)
            frame_obj = self._row_to_indexed_frame(
                r, objects, similarity_score=combined_score
            )
            scored.append((combined_score, frame_obj))

        scored.sort(key=lambda pair: pair[0], reverse=True)
        # Filter zero-relevance noise when specific domain tokens exist
        if q_tokens:
            relevant = [f for s, f in scored if s > 0.15]
            if relevant:
                return relevant[:top_k]
        return [f for _, f in scored[:top_k]]

    @staticmethod
    def _build_searchable_text(
        row: sqlite3.Row, objects: list[DetectedObject]
    ) -> str:
        """Concatenate searchable fields of a frame row."""
        obj_parts = " ".join(
            f"{o.label} {o.category} {o.color or ''} {' '.join(o.attributes)}"
            for o in objects
        )
        return (
            f"{row['timestamp']} {row['zone']} {row['description']} "
            f"{row['formatted_log']} {obj_parts}"
        ).lower()

    @classmethod
    def _matches_object_query(
        cls, row: sqlite3.Row, objects: list[DetectedObject], needle: str
    ) -> bool:
        """Return True if any object field or frame description contains needle."""
        return needle in cls._build_searchable_text(row, objects)

    @staticmethod
    def _row_to_indexed_frame(
        row: sqlite3.Row,
        objects: list[DetectedObject],
        similarity_score: Optional[float] = None,
    ) -> IndexedFrame:
        """Map a SQLite row into an IndexedFrame Pydantic model."""
        return IndexedFrame(
            frame_id=row["frame_id"],
            session_id=row["session_id"],
            timestamp=row["timestamp"],
            zone=row["zone"],
            altitude_m=float(row["altitude_m"]),
            description=row["description"],
            formatted_log=row["formatted_log"],
            objects=objects,
            alert_triggered=bool(row["alert_triggered"]),
            similarity_score=similarity_score,
        )
