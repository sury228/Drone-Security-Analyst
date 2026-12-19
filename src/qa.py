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
            "Answer in ONE concise, direct, accurate sentence using ONLY the indexed evidence below. "
            "If the asked object or event is not present, simply answer: 'No, <item> was not detected.' "
            "Do not list unrelated objects. Cite frame IDs and timestamps when found.\n\n"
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
            stop_words = {
                "how", "many", "were", "there", "was", "are", "did", "the",
                "count", "times", "enter", "seen", "appeared", "appear", "in",
                "this", "video", "today", "frame", "frames", "of", "a", "an",
            }
            target_tokens = [
                t for t in q_lower.replace("?", "").split()
                if len(t) > 2 and t not in stop_words
            ]
            # Normalize simple plural forms (e.g., trucks -> truck)
            normalized_targets = [t[:-1] if t.endswith("s") and len(t) > 3 else t for t in target_tokens]

            matching = [
                f for f in all_frames
                if any(
                    nt in (
                        f"{f.formatted_log} {f.description} "
                        f"{' '.join(o.label for o in f.objects)}"
                    ).lower()
                    for nt in normalized_targets
                )
            ] if normalized_targets else top_frames

            cited = [f.frame_id for f in matching]
            subject = target_tokens[-1].title() if target_tokens else "The requested object"
            if not matching:
                return QAResponse(
                    question=question,
                    answer=f"No {subject.lower()} was detected in the {len(all_frames)} indexed frames.",
                    cited_frame_ids=[],
                    used_fallback=True,
                )
            when_list = ", ".join(f"{f.frame_id} at {f.timestamp}" for f in matching)
            return QAResponse(
                question=question,
                answer=f"{subject} appeared in {len(matching)} frame(s) ({when_list}).",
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

        import re

        stop_words = {
            "what", "where", "when", "who", "why", "how", "is", "are", "was", "were",
            "there", "here", "the", "a", "an", "any", "some", "all", "did", "do",
            "does", "can", "you", "show", "me", "find", "tell", "in", "on", "at",
            "to", "of", "for", "with", "this", "that", "these", "those", "video",
            "clip", "camera", "live", "frame", "frames", "spotted", "detected",
            "seen", "present", "appeared", "appear", "today", "now", "have", "has",
            "got", "had", "been", "being", "about", "near",
        }
        q_tokens = [
            t for t in re.findall(r"[a-z0-9]+", q_lower)
            if len(t) > 1 and t not in stop_words
        ]
        norm_targets = [
            t[:-1] if t.endswith("s") and len(t) > 3 else t for t in q_tokens
        ]

        if norm_targets:
            matched = [
                f for f in all_frames
                if any(
                    re.search(
                        rf"\b{re.escape(nt)}",
                        f"{f.formatted_log} {f.description} {f.zone} "
                        f"{' '.join(o.label for o in f.objects)}".lower(),
                    )
                    for nt in norm_targets
                )
            ]
            subject = q_tokens[-1]
            if not matched:
                return QAResponse(
                    question=question,
                    answer=f"No, {subject} was not detected.",
                    cited_frame_ids=[],
                    used_fallback=True,
                )
            cited = [f.frame_id for f in matched]
            when_list = ", ".join(f"{f.frame_id} at {f.timestamp}" for f in matched)
            return QAResponse(
                question=question,
                answer=f"Yes, {subject} was detected in {len(matched)} frame(s) ({when_list}).",
                cited_frame_ids=cited,
                used_fallback=True,
            )

        return QAResponse(
            question=question,
            answer="No matching detection was found in the indexed frames.",
            cited_frame_ids=[],
            used_fallback=True,
        )
