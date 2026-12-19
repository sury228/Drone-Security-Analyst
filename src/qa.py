"""Grounded follow-up Q&A over indexed drone frames and session alerts."""

from __future__ import annotations

from src.indexer import FrameIndexer
from src.llm_client import LLMClient
from src.schemas import IndexedFrame, QAResponse, SecurityAlert, SessionSummary


class SecurityQA:
    """Answers follow-up user questions grounded strictly in indexed frames."""

    def __init__(self, indexer: FrameIndexer, llm_client: LLMClient) -> None:
        """Initialize Q&A service with FrameIndexer and LLMClient."""
        self.indexer = indexer
        self.llm_client = llm_client

    def answer(self, session_id: str, question: str) -> QAResponse:
        """Answer a natural-language question citing indexed frames."""
        clean_q = question.strip()
        if not clean_q:
            return QAResponse(
                question=question,
                answer="Please enter a specific question about the monitored video.",
                cited_frame_ids=[],
                used_fallback=True,
            )

        all_frames = self.indexer.query_frames(session_id=session_id)
        if not all_frames:
            return QAResponse(
                question=clean_q,
                answer="No indexed frames are available for this session yet.",
                cited_frame_ids=[],
                used_fallback=True,
            )

        top_frames = self.indexer.semantic_search(
            session_id=session_id,
            query=clean_q,
            llm_client=self.llm_client,
            top_k=5,
        )
        alerts = self.indexer.get_alerts(session_id=session_id)
        summary = self.indexer.get_session_summary(session_id=session_id)

        prompt = self._build_qa_prompt(clean_q, all_frames, top_frames, alerts, summary)
        llm_answer = self.llm_client.generate_text(prompt)
        if llm_answer:
            cited = [f.frame_id for f in top_frames]
            return QAResponse(
                question=clean_q,
                answer=llm_answer,
                cited_frame_ids=cited,
                used_fallback=False,
            )

        return self._deterministic_answer(
            clean_q, all_frames, top_frames, alerts, summary
        )

    @staticmethod
    def _build_qa_prompt(
        question: str,
        all_frames: list[IndexedFrame],
        top_frames: list[IndexedFrame],
        alerts: list[SecurityAlert],
        summary: SessionSummary | None,
    ) -> str:
        """Build a grounded RAG prompt containing full session evidence."""
        evidence_lines = "\n".join(
            f"- [{f.frame_id} | {f.timestamp} | {f.zone}] {f.formatted_log} "
            f"(objects: {', '.join(o.label for o in f.objects) or 'none'})"
            for f in all_frames
        )
        alert_lines = "\n".join(
            f"- [{a.severity} | {a.frame_id} | {a.timestamp}] {a.message} -> {a.recommendation}"
            for a in alerts
        ) or "None"
        repeats = summary.repeat_entities if summary else {}
        top_ids = ", ".join(f.frame_id for f in top_frames)

        return (
            "You are the Drone Security Analyst Agent answering a property owner's question.\n"
            "Answer ONLY using the indexed evidence below. Cite frame IDs and timestamps.\n\n"
            f"Question: {question}\n"
            f"Top Relevant Frame IDs: {top_ids}\n"
            f"Repeat Entity Counts: {repeats}\n\n"
            f"All Indexed Frames:\n{evidence_lines}\n\n"
            f"Security Alerts:\n{alert_lines}\n"
        )

    @staticmethod
    def _deterministic_answer(
        question: str,
        all_frames: list[IndexedFrame],
        top_frames: list[IndexedFrame],
        alerts: list[SecurityAlert],
        summary: SessionSummary | None,
    ) -> QAResponse:
        """Provide an accurate, grounded offline answer without LLM dependency."""
        q_lower = question.lower()

        if any(kw in q_lower for kw in ("what objects", "objects were", "list objects", "seen")):
            unique_objs = sorted({o.label for f in all_frames for o in f.objects})
            cited = [f.frame_id for f in all_frames if f.objects]
            obj_text = ", ".join(unique_objs) if unique_objs else "no distinct objects"
            return QAResponse(
                question=question,
                answer=(
                    f"Detected objects across {len(all_frames)} frames: {obj_text}. "
                    f"Frames with detections: {', '.join(cited) or 'none'}."
                ),
                cited_frame_ids=cited,
                used_fallback=True,
            )

        if any(kw in q_lower for kw in ("how many", "count", "twice", "times")):
            repeats = summary.repeat_entities if summary else {}
            matching = [
                f for f in top_frames
                if any(tok in f.formatted_log.lower() or tok in f.description.lower()
                       for tok in q_lower.split() if len(tok) > 3)
            ] or top_frames
            cited = [f.frame_id for f in matching]
            repeat_text = (
                "; ".join(f"{k.title()}: {v} time(s)" for k, v in repeats.items())
                if repeats
                else "No repeated entities recorded"
            )
            details = "; ".join(f"{f.frame_id} ({f.timestamp}: {f.formatted_log})" for f in matching)
            return QAResponse(
                question=question,
                answer=f"Repeat entity summary — {repeat_text}. Matching events: {details}.",
                cited_frame_ids=cited,
                used_fallback=True,
            )

        if any(kw in q_lower for kw in ("alert", "midnight", "suspicious", "danger", "security")):
            if not alerts:
                return QAResponse(
                    question=question,
                    answer="No security or safety alerts were triggered during this session.",
                    cited_frame_ids=[],
                    used_fallback=True,
                )
            cited = [a.frame_id for a in alerts]
            alert_desc = "; ".join(
                f"[{a.severity}] {a.message} (frame {a.frame_id}, action: {a.recommendation})"
                for a in alerts
            )
            return QAResponse(
                question=question,
                answer=f"{len(alerts)} alert(s) triggered: {alert_desc}.",
                cited_frame_ids=cited,
                used_fallback=True,
            )

        cited = [f.frame_id for f in top_frames]
        snippets = "; ".join(
            f"[{f.frame_id} @ {f.timestamp}, {f.zone}] {f.formatted_log}"
            for f in top_frames
        )
        return QAResponse(
            question=question,
            answer=f"Based on the most relevant indexed frames: {snippets}.",
            cited_frame_ids=cited,
            used_fallback=True,
        )
