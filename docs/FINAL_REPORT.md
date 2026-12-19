# FlytBase Hiring Assignment Report: Drone Security Analyst Agent

**Role:** Agentic AI Engineer  
**Prototype Stack:** Python, YOLOv8n (`ultralytics`), Google Gemini API (`gemini-3.8-flash` & `gemini-embedding-2`), OpenCV (`opencv-python-headless`), SQLite + NumPy Vector Search, Pydantic, Streamlit, Pytest

---

## 1. Feature Specification & Property Owner Value

A docked autonomous security drone watches a fixed property daily, generating continuous telemetry (timestamp, zone, GPS coordinates, altitude, flight status) and video frames. The **Drone Security Analyst Agent** transforms those raw streams into actionable security intelligence, real-time custom alerts, and a searchable visual audit trail.

### Value to a Property Owner
* **24/7 Autonomous Watch:** Eliminates manual CCTV scrubbing by automatically logging objects, colors, activities, and scene context.
* **Cross-Event Context Memory:** Remembers repeat visits across a monitoring session (e.g., *"Blue Ford F150 entered twice today"*).
* **Zero-False-Alarm Custom Alerting:** Separates object/context understanding from alerting so owners define exactly what triggers an alert (keyword, zone, severity, and optional hour window).
* **Instant Search & Grounded Q&A:** Lets users jump directly to *"show all truck events"*, scrub by exact video second (e.g., `4.0s` of `8.3s`), or ask concise one-line follow-up questions citing exact frame IDs.

### Key Requirements
1. **Multi-Source Ingestion:** Support paired telemetry + video frames from uploaded `.mp4`/`.mov`/`.avi` clips, images, 3 real photorealistic drone camera examples, and live Webcam/RTSP security streams.
2. **Two-Stage Perception (Detection + Context):** Run real **YOLOv8n** bounding-box detection followed by **Gemini VLM** reasoning with rolling session memory (`RollingContext`).
3. **Decoupled Alerting & Time-Bound Indexing:** Persist frame-by-frame records and embeddings in SQLite; match user-defined custom alert rules dynamically and filter by exact video seconds or live timezone clock.

---

## 2. System Architecture & End-to-End Workflow

### 2.1 One-to-One Workflow Diagram

```text
+---------------------------------------------------------------------------------+
|                         STEP 1: INGESTION & TIME ENGINE                         |
|  [3 Real Images]   [MP4/MOV Video + Telemetry JSON]   [Live Webcam / RTSP URL]  |
|                                       |                                         |
|                        (OpenCV Keyframe Extraction)                             |
|                                       |                                         |
|              +------------------------+------------------------+                |
|              |                                                 |                |
|     [Video Duration Mode]                           [Live Drone Clock Mode]     |
|   (Exact seconds: 0.0s, 2.0s, 4.0s)              (Real TZ: HH:MM:SS e.g. IST)   |
+---------------------------------------+-----------------------------------------+
                                        |
                                        v
+---------------------------------------------------------------------------------+
|                    STEP 2: UNDERSTANDING (YOLO + GEMINI VLM)                    |
|                                                                                 |
|   [YOLOv8n Object Detector]  --->  Bounding Boxes + Labels + Confidence (%)     |
|          (src/vision.py)           e.g. Truck (68%), Person (78%)               |
|                                               |                                 |
|                                               v                                 |
|   [Gemini 3.8 Flash VLM]     <---  Original Frame + YOLO Labels + Telemetry     |
|     (src/llm_client.py)            + Auto Scene Detection (highway/gate/etc.)   |
|               ^                                                                 |
|               |                                                                 |
|   [RollingContext Memory]  <--->  Remembers repeat visits across session        |
|        (src/agent.py)             e.g. "Blue Ford F150 entered twice today"     |
|                                               |                                 |
|                                               v                                 |
|           Structured Context Note + 1-Sentence Session Summary                  |
+---------------------------------------+-----------------------------------------+
                                        |
                                        v
+---------------------------------------------------------------------------------+
|                       STEP 3: INDEXING & PERSISTENCE                            |
|                                                                                 |
|   [SQLite Frame-by-Frame DB]   (data/drone_security.db)                         |
|     • Frame ID, Timestamp, Zone, Altitude, Context Note, Objects JSON           |
|     • Vector Embeddings (gemini-embedding-2 / offline local hash fallback)      |
+--------------------+------------------------+-----------------------------------+
                     |                        |
                     v                        v
+----------------------------------+  +-------------------------------------------+
|   CUSTOM ALERT RULES ENGINE      |  |    TIME-BOUND SEARCH & FOLLOW-UP Q&A      |
|        (User-Defined)            |  |             (src/qa.py)                   |
|  • Keyword/Object (e.g. truck)   |  |  • Video Duration Slider (0.0s - 8.3s)    |
|  • Zone (any/highway/main_gate)  |  |  • Time Range (HH:MM) & Zone Filter       |
|  • Severity (CRITICAL/HIGH/MED)  |  |  • Semantic Search (Cosine Similarity)    |
|  • Instant Text-Match Alert      |  |  • 1-Line Grounded Answer + Cited Frames  |
+--------------------+-------------+  +---------------------+---------------------+
                     |                                      |
                     +------------------+-------------------+
                                        |
                                        v
+---------------------------------------------------------------------------------+
|                       STREAMLIT DASHBOARD (app.py)                              |
|  [Tab 1: Live YOLO + Notes]  [Tab 2: Custom Alerts]  [Tab 3: Index & Q&A]       |
+---------------------------------------------------------------------------------+
```

### 2.2 Workflow Breakdown Table

| Step | Stage | Input | Processing / Tech | Output | Module |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **1** | **Ingestion & Time Sync** | MP4/MOV video, JPG/PNG image, Telemetry JSON, or Live RTSP/Webcam (`0`) | `opencv-python-headless` keyframe extraction + video-second (`4.0s`) or live TZ (`HH:MM:SS`) stamping | `FrameInput` list with paired telemetry | `src/ingestion.py` |
| **2A** | **Object Detection** | Raw image frame bytes | **YOLOv8n** (`ultralytics`) with configurable confidence threshold | `DetectedObject` labels + annotated bounding-box JPEG | `src/vision.py` |
| **2B** | **Context Understanding** | Frame bytes + YOLO labels + Telemetry + `auto_detect` scene prompt | **Gemini (`gemini-3.8-flash`)** via `google-genai` SDK (+ retry & heuristic fallback) | Structured JSON context note & activity log | `src/llm_client.py`, `src/agent.py` |
| **2C** | **Session Memory** | Each frame's `FrameAnalysis` | `RollingContext` tracks entity counts across frames | Repeat visit detection (e.g., `Truck 2x`) & 1-sentence summary | `src/agent.py` |
| **3** | **Frame-by-Frame Indexing** | Frame metadata + Context note + Embeddings | **SQLite** + **NumPy** cosine similarity (`gemini-embedding-2` / local fallback) | Queryable DB (`data/drone_security.db`) | `src/indexer.py` |
| **4A** | **Custom Alerting** | Indexed frames + user-defined rule (`object`, `zone`, `hours`, `severity`) | Dynamic text-matching engine (skips hour filter for video offsets like `4.0s`) | Instant matched alerts in dashboard | `app.py`, `src/alerts.py` |
| **4B** | **Search & Follow-Up Q&A** | User query (`"how many truck were there"`) + time/zone filters | Hybrid SQL + vector search + concise 1-line RAG prompt | Accurate 1-line answer with cited `frame_id`s | `src/qa.py` |
| **5** | **Presentation UI** | All outputs above | **Streamlit** (`maxUploadSize=500MB`) | 3-tab live interactive web dashboard | `app.py` |

---

## 3. Assumptions & Dataset Choices

* **Dual Time Representation:** Live drone/camera feeds use timezone-aware wall-clock timestamps (`HH:MM:SS`, default `Asia/Kolkata`), whereas uploaded video clips use exact video offset seconds (`0.0s`, `2.0s`, `4.0s` of total duration).
* **Zone Auto-Detection:** When `zone` is set to `auto_detect`, Gemini infers the real location from the frame (e.g., `highway`, `parking_lot`, `driveway`, `main_gate`) rather than hardcoding a single property gate.
* **Sample Data:** Includes 3 photorealistic drone camera examples (`delivery_gate.jpg`, `truck_garage.jpg`, `midnight_gate_person.jpg`) plus JSON fixtures (`default_24h_security.json`, `midnight_intrusion.json`) for deterministic testing.
* **Keyframe Sampling:** Uploaded clips are sampled at a configurable interval (default `2.0s`) to balance temporal coverage against VLM latency and free-tier quotas.

---

## 4. Tool Choices & Trade-offs

| Decision | Chosen Option | Why (Trade-off) |
| :--- | :--- | :--- |
| **Object Detection** | **YOLOv8n** (`ultralytics`) | Fast local bounding-box detection (~6MB weights), zero API cost, great for edge gating before calling a cloud VLM. |
| **Multimodal VLM** | **Gemini `gemini-3.8-flash`** + **`gemini-embedding-2`** | Single free-tier ecosystem handling images + telemetry + structured Pydantic JSON + 3072-dim embeddings. Better multimodal ergonomics than Groq (text-primary free tier) or paid-only OpenAI. |
| **Indexing & Search** | **SQLite + NumPy cosine similarity** | Zero external DB infrastructure, clean cloud deployment, supports both exact SQL filters (time/zone/object) and semantic vector search. |
| **Resilience** | **Hybrid Live + Deterministic Fallback** | Retries transient failures and falls back cleanly to local YOLOv8n + heuristic parsing / hash embeddings so `429` rate limits never crash a live demo. |
| **Video Library** | **`opencv-python-headless`** | Prevents Linux container build failures on Streamlit Community Cloud / Hugging Face Spaces. |

---

## 5. Testing & Real-World Results

### Automated Offline Test Suite (`pytest -v`)
All core behaviors are verified offline without live API dependency:
* **Object Logging:** Blue Ford F150 at `garage, 12:00` detected and formatted accurately.
* **Midnight Loitering Alert:** Person near `main_gate` at `00:01` triggers a `CRITICAL` alert with action recommendation.
* **Daytime Baseline:** Single-frame daytime passerby at `14:10` logs cleanly without raising a midnight alert.
* **Repeat Visit Context:** Same vehicle appearing twice increments `RollingContext` count (`entry #2 today`).
* **Safety Anomaly:** Drone altitude spike (`135m > 120m`) raises a `SAFETY` alert.
* **Indexing & Grounded Q&A:** Verified object filter (`truck`), overnight time wrap (`23:30–00:30`), synthetic MP4 OpenCV keyframe extraction, and concise 1-line Q&A citations.

### Real Vision & Live API Results
* **Gemini Live Connectivity:** Verified `gemini-3.8-flash` (`OK`) and `gemini-embedding-2` (`3072`-dim embeddings).
* **YOLOv8n Real Drone Image Outputs:**
  * `delivery_gate.jpg` → `Person (76%)`, `Bus/Van (59%)`
  * `truck_garage.jpg` → `Truck (68%)`
  * `midnight_gate_person.jpg` → `Person (78%)`
* **Concise 1-Line Q&A Output Example:**
  * *Question:* `"how many truck were there"`
  * *Answer:* `"Truck appeared in 4 frame(s) (vid_001 at 0.0s, vid_002 at 1.0s, vid_003 at 2.0s, vid_006 at 5.0s)."`

---

## 6. AI Tool Usage & Engineering Process

Rather than prompting straight for code, I directed the AI assistant through **structured, spec-driven iterations** and caught real bugs during manual QA:

| Stage | Key Prompt / Action | Engineering Outcome |
| :--- | :--- | :--- |
| **1. Spec-First Planning** | Created `PRD.md`, `architecture.md`, `tasks.md`, and `AGENTS.md` before writing code. | Enforced Pydantic contracts, modular `src/` layout, offline testability, and `opencv-python-headless` deployment rules. |
| **2. Core Build & Setup** | Set up `.venv`, verified `.env` API key, implemented `src/` pipeline + `pytest` suite. | Clean modular backend passing offline tests before UI polish. |
| **3. Real Vision Pivot** | *"Keep only 2–3 real examples, remove clutter, can we use YOLO?"* | Added `src/vision.py` (YOLOv8n) + 3 photorealistic drone scenes, keeping `opencv-python-headless` intact. |
| **4. Decoupled 3-Step UX** | *"Separate alerts into dashboard custom rules; time-bound by video duration or live TZ."* | Rebuilt `app.py` into Ingestion → Understanding (YOLO + Gemini) → Custom Alerts & Time-Bound Q&A. |
| **5. Real-World Bug Fixes** | Caught during testing with a 158.9MB 4K highway video clip: | • Fixed `AxiosError: Network Error` via `.streamlit/config.toml` (`maxUploadSize = 500`).<br>• Added `auto_detect` zone mode so Gemini recognizes highways instead of defaulting to `main_gate`.<br>• Switched video timestamps from `HH:MM` to exact seconds (`0.0s`, `2.0s`, `4.0s`…).<br>• Skipped clock-hour filtering on video offsets so custom alert rules match reliably.<br>• Refined `src/qa.py` to return concise 1-line answers instead of noisy entity dumps. |
| **6. Live Camera Extension** | *"Can we connect a live stream security camera?" → "ok do it"* | Added `capture_stream_frames()` supporting local webcams (`0`) and RTSP/HTTP security camera URLs. |

---

## 7. Scalability Plan (1 Drone → 100+ Drones) & Next Steps

```text
[100+ Drone Docks (Edge YOLOv8n Gating)]
        |  (only frames with motion/objects)
        v
[Kafka / Redis Streams (partitioned by drone_id)]
        |
        v
[Tiered VLM Workers (Flash-Lite routine -> Larger VLM on flagged frames)]
        |
        v
[PostgreSQL + pgvector / TimescaleDB]  --->  [Multi-Tenant Alerting & Dashboard]
```

* **Edge Motion & Object Gating:** Run YOLOv8n directly on the drone dock edge so static/empty frames never hit cloud VLMs (~80–90% API cost reduction).
* **Event Streaming:** Partition incoming telemetry and keyframe pointers via **Kafka / Redis Streams** by `drone_id`.
* **Storage Upgrade:** Migrate SQLite → **PostgreSQL + `pgvector`** (and **TimescaleDB** for high-frequency telemetry).
* **Next Steps:** Continuous background RTSP/WebRTC ingestion worker, multi-frame object tracking / ReID (ByteTrack) to deduplicate the same parked vehicle across consecutive frames, and Slack/SMS/Webhook alert dispatch.

---

## 8. Video Walkthrough Guide (5–8 Minutes, Voiceover)

* **0:00 – 1:30 (20% Process):** Show `PRD.md`, `architecture.md`, `AGENTS.md`, `docs/PROMPTS_LOG.md`, explain how you directed AI tools, and show real bugs you caught (4K upload limit, `auto_detect` highway zone, video offset timestamps, concise 1-line Q&A).
* **1:30 – 6:30 (80% Live Demo):** Open the deployed Streamlit app → walk through the **3 Real Examples** (YOLOv8n bounding boxes + Gemini context notes + 1-sentence summary) → upload a real video clip → show exact second timestamps (`0.0s`, `2.0s`…) & auto scene detection → create a **Custom Alert Rule** and watch it trigger live → filter via the **Time-Bound Duration Slider** → ask `"how many truck were there"` in **Follow-Up Q&A** → briefly show **Live Camera / RTSP** input & the 100-drone scaling diagram.
