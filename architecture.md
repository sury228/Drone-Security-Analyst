# System Architecture: Drone Security Analyst Agent (Final)

## 1. High-Level Pipeline

```mermaid
flowchart LR
    A["Step 1: Ingestion<br/>(3 Real Images / MP4 Video + Telemetry JSON / Live RTSP & Webcam)"] --> B["Frame & Time Engine<br/>(Exact Video Seconds / Live Timezone Clock)"]
    B --> C["Step 2A: YOLOv8n<br/>(src/vision.py — Bounding Boxes & Labels)"]
    C --> D["Step 2B: Gemini VLM<br/>(src/agent.py + src/llm_client.py — Context Note)"]
    E["Rolling Context Memory<br/>(Repeat Visit Tracker)"] <--> D
    D --> F["Frame-by-Frame Indexer<br/>(SQLite + Embeddings + Cosine Search)"]
    F --> G["Step 3A: User-Defined Custom Alert Rules<br/>(Object + Zone + Optional Hour Window)"]
    F --> H["Step 3B: Time-Bound Search & 1-Line Grounded Q&A<br/>(src/qa.py)"]
    G --> I["Streamlit Dashboard<br/>(app.py)"]
    H --> I
```

---

## 2. Core Modules

| Module | Responsibility |
| :--- | :--- |
| `src/config.py` | Loads `.env` / Streamlit secrets (`GEMINI_API_KEY`, `GEMINI_MODEL`, `GEMINI_EMBEDDING_MODEL`, `APP_MODE`, `SQLITE_DB_PATH`). |
| `src/schemas.py` | Pydantic contracts (`TelemetryFrame`, `FrameInput`, `DetectedObject`, `FrameAnalysis`, `SecurityAlert`, `IndexedFrame`, `SessionSummary`, `QAResponse`). |
| `src/ingestion.py` | Loads JSON scenarios, extracts MP4 keyframes via `opencv-python-headless`, and captures live frames from webcams (`0`) or **RTSP/HTTP security camera URLs**. |
| `src/vision.py` | Real **YOLOv8n** (`ultralytics`) object detection returning structured `DetectedObject` labels + annotated JPEG bounding-box images. |
| `src/llm_client.py` | `google-genai` wrapper (`gemini-3.8-flash` + `gemini-embedding-2`) with exponential backoff retry and offline deterministic fallback. |
| `src/agent.py` | Combines image bytes, YOLO labels, telemetry, and `RollingContext` memory to generate contextual notes (e.g., `"Blue Ford F150 spotted at garage, 12:00."`) and 1-sentence session summaries. |
| `src/alerts.py` | Deterministic security & safety alert engine (used by offline unit tests & automated rule checks). |
| `src/indexer.py` | Persists frames, objects, context notes, alerts, and embeddings in SQLite (`data/drone_security.db`) with object/zone/time-range + semantic search. |
| `src/qa.py` | Grounded Follow-Up Q&A returning concise, one-line cited answers over indexed frames. |
| `src/pipeline.py` | Orchestrates end-to-end session processing (`analyze → index → summarize`). |
| `app.py` | Clean 3-step Streamlit dashboard with **3 Real Visual Examples**, Video/Image upload, Live Camera/RTSP, User-Defined Custom Alerts, Time-Bound Slider, and Q&A. |

---

## 3. Caching, Resilience & Deployment
* **Large Upload Support:** `.streamlit/config.toml` sets `maxUploadSize = 500` and `maxMessageSize = 500` for high-resolution drone clips.
* **Graceful Fallback:** If Gemini API quota (`429`) or keys are unavailable, the system seamlessly falls back to YOLOv8n + deterministic heuristic parsing & local hash embeddings so the deployed app never crashes.
* **Headless OpenCV:** Uses `opencv-python-headless` for clean Linux cloud container builds (Streamlit Community Cloud / Hugging Face Spaces).

---

## 4. Scalability Plan (1 Drone → 100+ Drones)
1. **Edge Motion & Keyframe Gating:** Run lightweight YOLOv8n on the drone dock edge so empty/static frames are skipped before calling cloud VLMs (~80–90% cost reduction).
2. **Event Streaming:** Replace synchronous Python loop with **Kafka / Redis Streams** partitioned by `drone_id`.
3. **Storage Upgrade:** Migrate SQLite → **PostgreSQL + `pgvector`** (or TimescaleDB for high-frequency telemetry).
4. **Tiered Model Routing:** Routine frames handled by lightweight models (`flash-lite`); only flagged/ambiguous events escalated to larger reasoning models.
