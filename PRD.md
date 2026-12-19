# Product Requirements Document (PRD): Drone Security Analyst Agent

## 1. Overview
A docked autonomous security drone monitors a fixed property daily, streaming live telemetry (timestamp, GPS position, altitude, property zone) and video frames. The **Drone Security Analyst Agent** processes both streams in real time, identifies objects and behaviors with cross-frame context, triggers immediate security/safety alerts, indexes every frame for instant search, and lets property owners query events via natural language.

---

## 2. Value to a Property Owner
* **24/7 Autonomous Property Watch:** Converts raw drone telemetry and video into actionable security intelligence without manual CCTV monitoring.
* **Immediate Threat Response:** Detects high-risk anomalies (e.g., midnight loitering near entry gates) in real time and provides clear action recommendations.
* **Searchable Visual Audit Trail:** Enables instant historical lookup (e.g., *"show all truck events"* or *"what happened between 00:00 and 01:00?"*) instead of scrubbing through hours of footage.
* **Cross-Event Context:** Recognizes patterns across the day (e.g., *"Blue Ford F150 entered twice today"*).

---

## 3. Core Functional Requirements

### FR-1: Telemetry & Video Frame Ingestion
* Ingest paired telemetry (`timestamp`, `zone`, `latitude`, `longitude`, `altitude_m`, `drone_status`) and video frame inputs.
* Support **two input modes**:
  1. **Simulated Scenario Mode:** Text-based frame descriptions + JSON telemetry (supports custom & emergency scenario testing).
  2. **Real Video / Image Mode:** Extract keyframes from uploaded/sample MP4 videos using OpenCV and analyze them with a Vision-Language Model (VLM).

### FR-2: Multimodal Analysis & Context-Aware Logging
* Identify objects (vehicles, people, packages, anomalies), colors/attributes (e.g., `Blue Ford F150`), and activities (entering, parked, loitering).
* Maintain rolling session context across frames to detect repeat visits and multi-frame behaviors.
* Output structured, human-readable logs: e.g., `"Blue Ford F150 spotted at garage, 12:00."`

### FR-3: Real-Time Security & Safety Alerting
* Evaluate deterministic security rules + AI reasoning on each frame:
  * **Midnight Loitering Rule:** Person detected near sensitive zones (`main_gate`, `perimeter`) during restricted hours (`23:00–05:00`) or across multiple consecutive frames → **HIGH/CRITICAL Alert**.
  * **Unauthorized Zone / Night Vehicle Rule:** Unrecognized vehicle near restricted area at night → **MEDIUM/HIGH Alert**.
  * **Safety Anomaly Rule:** Drone low-battery/off-path altitude spike or obstruction → **SAFETY Alert**.
* Output actionable alerts: e.g., `"Person loitering at main gate, 00:01."` with an AI-generated recommendation.

### FR-4: Frame-by-Frame Indexing & Retrieval
* Persist every analyzed frame with `frame_id`, `timestamp`, `zone`, `telemetry`, `objects`, `description`, `alert_flag`, and vector embeddings in SQLite.
* Support filtering by **object**, **time range**, **zone**, and **natural-language semantic search** (e.g., `"show all truck events"`).

### FR-5: AI Summary & Follow-Up Q&A (Brownie Points)
* Generate a **one-sentence AI summary** of the monitored video/session.
* Provide an interactive **Follow-up Q&A** interface grounded in indexed frames (e.g., *"What objects were in the video?"*, *"How many times did the blue truck appear?"*).

### FR-6: Interactive Dashboard & Deployment
* Clean Streamlit web interface displaying KPIs, 1-sentence summary, live alerts, activity logs, searchable frame index, scenario simulator, and follow-up Q&A chat.
* Must work reliably via a live deployed URL with cached fallback if external LLM rate limits are reached.

---

## 4. Non-Functional Requirements
* **Reliability:** Graceful handling of API rate limits (`429`) via response caching and deterministic fallback logic.
* **Testability:** Automated `pytest` suite covering object logging, midnight alerts, daytime non-alert baseline, repeat-visit context, and index search queries.
* **Scalability Design:** Architecture must document how the system scales from 1 docked drone to a fleet of 100+ drones.

---

## 5. Assumptions
* Simulated telemetry follows ISO/24-hour time (`HH:MM` or ISO-8601) paired with named property zones (`main_gate`, `garage`, `driveway`, `backyard`).
* Real video demos use short representative clips (10–60 seconds) sampled at configurable FPS (e.g., 1 frame every 1–2 seconds) to stay within free-tier VLM latency and quota limits.
