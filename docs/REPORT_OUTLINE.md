# FlytBase Hiring Assignment Report Outline — Drone Security Analyst Agent

## 1. Feature Specification & Property Owner Value
* **Problem:** Fixed-property security via a docked autonomous drone requires converting continuous video + telemetry streams into real-time threat awareness and searchable audit logs.
* **Target User Value:**
  * Automated 24/7 watch with zero manual footage scrubbing.
  * Instant critical alerts (e.g., midnight loitering near main gate) with recommended actions.
  * Cross-frame memory (e.g., tracking repeat entries like *"Blue Ford F150 entered twice today"*).
  * Natural-language search (`"show all truck events"`) and follow-up Q&A.

---

## 2. System Architecture & Design
* Include Mermaid architecture diagram from `architecture.md`.
* Explain the 5 decoupled layers:
  1. **Ingestion (`src/ingestion.py`):** Paired telemetry + simulated JSON frames, custom scenario builder, and OpenCV keyframe extraction for MP4 uploads.
  2. **Perception & Rolling Memory (`src/agent.py`, `src/llm_client.py`):** Structured Pydantic extraction via Gemini (`gemini-3.8-flash`) with sliding session memory (`RollingContext`) tracking repeat entity counts.
  3. **Hybrid Alert Engine (`src/alerts.py`):** Deterministic rules (after-hours sensitive zone presence, multi-frame loitering dwell, night perimeter vehicles, drone altitude safety ceiling) + contextual AI recommendations.
  4. **Frame-by-Frame Indexer (`src/indexer.py`):** SQLite persistence + vector cosine similarity (`gemini-embedding-2` + offline deterministic hash embedding fallback).
  5. **Grounded Follow-Up Q&A (`src/qa.py`) & Dashboard (`app.py`):** Evidence-cited Q&A and interactive Streamlit UI.

---

## 3. Assumptions & Dataset Choices
* Telemetry uses 24-hour `HH:MM` or ISO-8601 timestamps paired with named property zones (`main_gate`, `garage`, `driveway`, `perimeter`, `backyard`).
* Sample fixtures (`default_24h_security.json`, `midnight_intrusion.json`) cover normal daytime activity, repeat vehicle arrivals, after-hours loitering, and drone altitude anomalies.
* Uploaded MP4 clips are keyframe-sampled at configurable intervals (default 2.0s) to balance temporal coverage against VLM token latency and free-tier quotas.

---

## 4. Tool Choices & Trade-offs
* **Gemini (`gemini-3.8-flash`) vs. OpenAI / Local CLIP+BLIP / Groq:** Native multimodal understanding (single API for both image frames + text telemetry + structured JSON + `gemini-embedding-2`), free-tier availability via Google AI Studio, and low latency.
* **SQLite + NumPy Cosine Similarity vs. Heavy Vector DB (Qdrant/Milvus):** Zero external infrastructure, instant cloud deployment on Streamlit Community Cloud / Hugging Face Spaces, and clean hybrid SQL (time/zone/object) + vector search.
* **Deterministic Rule Layer + AI Reasoning:** Guarantees critical security alerts (e.g., `00:01` main-gate loitering) never fail silently even if the LLM experiences a `429` rate limit.

---

## 5. Testing & Verification Results
* Offline `pytest` suite (`11` unit & scenario tests) covering:
  * Truck detection & formatted logging (`"Blue Ford F150 spotted at garage, 12:00."`)
  * Midnight loitering critical alert (`"Person loitering at main gate, 00:01."`)
  * Daytime baseline non-alert check (`14:10` person near main gate)
  * Repeat-vehicle context memory tracking (`entry #2 today`)
  * Drone altitude safety ceiling alert (`135m > 120m`)
  * SQLite object/time/overnight indexing & grounded Q&A citations
  * Synthetic MP4 keyframe extraction via `opencv-python-headless`

---

## 6. AI Tool Usage & Engineering Process
* Describe how you authored `PRD.md`, `architecture.md`, `tasks.md`, and `AGENTS.md` **before** generating code to enforce Pydantic schemas, fallback safety, and offline testability.
* Document specific iterations (e.g., catching `pytest` root-path config, handling midnight time-window wrap-around `23:30–00:30`, and fixing Streamlit `st.secrets` access in sandboxed environments).

---

## 7. Scalability Plan (1 Drone → 100+ Drones) & Next Steps
* **Edge Motion & Keyframe Gating:** Filter static/empty frames on the dock compute unit using lightweight pixel-diff or YOLOv8n before cloud VLM inference (~80–90% cost reduction).
* **Streaming Ingestion:** Kafka / Redis Streams partitioned by `drone_id`.
* **Database Upgrade:** PostgreSQL + `pgvector` / TimescaleDB for multi-property multi-tenant indexing.
* **Next Steps:** Live RTSP/WebRTC drone stream connector, multi-camera re-identification (ReID), and webhook dispatch (Slack/SMS/PagerDuty).

---

## 8. Video Walkthrough Script (5–8 Minutes)
* **0:00 – 1:30 (20% Process):** Show `PRD.md`, `architecture.md`, `AGENTS.md`, your initial structured prompts, IDE workflow, and `pytest -v` passing offline.
* **1:30 – 6:30 (80% Live Demo):** Walk through the deployed app: 1-sentence AI summary, KPIs, critical midnight alert & recommendation, frame-by-frame search (`"show all truck events"`), custom frame simulator (live emergency test), MP4 video upload, follow-up Q&A citations, and scalability plan.
