# System Architecture: Drone Security Analyst Agent

## 1. High-Level Pipeline

```mermaid
flowchart LR
    A["Input Layer<br/>(Simulated JSON / MP4 Video)"] --> B["Frame & Telemetry<br/>Synchronizer"]
    B --> C["Perception Engine<br/>(Gemini VLM / Mock Parser)"]
    D["Rolling Context Memory<br/>(Entity & Visit Tracker)"] <--> C
    C --> E["Rule + Agentic<br/>Alert Engine"]
    C --> F["Frame-by-Frame Indexer<br/>(SQLite + Embeddings)"]
    E --> F
    F --> G["Query & RAG Engine<br/>(SQL + Cosine Similarity)"]
    G --> H["Streamlit Dashboard<br/>(Logs, Alerts, Search, Q&A)"]
```

---

## 2. Core Components

### 2.1 Input & Synchronization (`src/ingestion.py`)
* **Simulated Mode:** Reads JSON/CSV streams pairing telemetry (`timestamp`, `zone`, `lat`, `lon`, `altitude_m`) with text frame descriptions (`"Frame 1: blue truck at gate"`).
* **Video Mode:** Uses `opencv-python-headless` to sample keyframes (e.g., 1 FPS or scene-change threshold) from an MP4 file and attaches simulated/synchronized drone telemetry per frame.

### 2.2 Perception & Context Reasoning (`src/agent.py`)
* Uses `google-genai` SDK (`gemini-3.8-flash` default, configurable via `.env`).
* Extracts structured Pydantic output per frame:
  * `objects`: list of detected entities (type, color, label)
  * `activity`: concise action description
  * `formatted_log`: e.g. `"Blue Ford F150 spotted at garage, 12:00."`
  * `risk_assessment`: threat level & reasoning
* **Context Memory:** Passes a sliding summary + entity occurrence counter (e.g., `{"blue_ford_f150": 2}`) across frames so the agent reasons over the entire session rather than isolated frames.

### 2.3 Alert Engine (`src/alerts.py`)
* **Hybrid Design (Deterministic Rules + AI Recommendation):**
  * **Rule Layer (Predictable & Testable):** Checks zone, time window (`23:00–05:00`), dwell/consecutive frame count (`loitering >= 2 frames`), and telemetry anomalies.
  * **Agentic Layer:** Generates contextual recommendation (e.g., `"Dispatch perimeter check; illuminate main gate floodlights"`).

### 2.4 Frame-by-Frame Indexer & Search (`src/indexer.py`)
* **Database:** SQLite (`data/drone_security.db`) storing:
  * `frames` table (`id`, `session_id`, `timestamp`, `zone`, `altitude_m`, `description`, `objects_json`, `embedding_blob`)
  * `alerts` table (`id`, `frame_id`, `timestamp`, `severity`, `title`, `recommendation`)
* **Search Modes:**
  * Structured SQL filter by `object`, `zone`, and `time_range`.
  * Semantic vector search using `gemini-embedding-2` (or normalized vector cosine similarity with NumPy + keyword fallback).

### 2.5 Summary & Follow-Up Q&A (`src/qa.py`)
* **One-Sentence Summary:** Synthesizes all indexed frame logs + alerts into a single executive sentence.
* **Follow-Up Q&A:** Retrieves top-K relevant frames + session statistics from SQLite and answers user questions grounded strictly in indexed evidence (citing frame IDs & timestamps).

### 2.6 Dashboard UI (`app.py`)
* Built with **Streamlit** for fast iteration and zero-friction cloud deployment.
* Views:
  1. **Executive Overview:** 1-sentence AI summary, KPI metrics, active alert banner.
  2. **Live Simulator / Video Upload:** Run preset scenarios, custom frames, or MP4 clips.
  3. **Logs & Alerts Feed:** Chronological timeline with severity filters.
  4. **Frame Index Explorer:** Query by time, object tag, or natural language (`"show all truck events"`).
  5. **Ask the Security Agent:** Interactive Q&A chat.

---

## 3. Caching & Resilience Strategy (Live Demo Protection)
* External VLM APIs have free-tier rate limits (RPM/RPD).
* A local JSON/SQLite **demo cache** stores pre-computed results for default scenarios so evaluators can explore immediately.
* Live API calls use exponential backoff retry and gracefully fall back to deterministic + heuristic parsing if rate-limited (`429`).

---

## 4. Future Scalability (1 Drone → 100+ Drones)
1. **Edge Motion & Keyframe Gating:** Run lightweight YOLOv8n / pixel-diff on the drone dock edge so idle frames are discarded before hitting cloud VLMs (cuts API cost/bandwidth by ~80–90%).
2. **Event Streaming:** Replace synchronous Python loop with **Kafka / Redis Streams** partitioned by `drone_id`.
3. **Storage Upgrade:** Migrate SQLite → **PostgreSQL + pgvector** (or TimescaleDB for high-frequency telemetry + Qdrant for embeddings).
4. **Tiered Model Routing:** Use fast small models (`flash-lite`) for routine frames and escalate only flagged/ambiguous frames to frontier reasoning models.
