# Drone Security Analyst Agent

**FlytBase Agentic AI Engineer Assignment**  
**Prepared:** 20 December 2026  
**Author:** Suryansh jha  
**Deployed application:** https://drone-security-analyst-3omtnokor3synkvsm4gcin.streamlit.app/

## 1. Executive summary

This prototype demonstrates how a docked security drone's video frames and
telemetry can be turned into contextual event logs, deterministic security and
safety alerts, a searchable frame history, and evidence-grounded follow-up
answers. It provides a Streamlit dashboard for sample scenarios, image and
video uploads, and camera input.

The system combines YOLOv8n image detections with Gemini-based frame analysis
when credentials and network access are available. When Gemini is unavailable,
the prototype falls back to deterministic analysis and local embeddings. Its
rule-based alert engine operates independently of Gemini.

## 2. Feature specification and property-owner value

### Problem

Property owners may have long periods of drone footage and telemetry but no
quick way to identify meaningful events, review after-hours activity, or find a
specific vehicle or person later.

### Prototype requirements

- Accept sample telemetry scenarios, uploaded images and videos, browser
  camera captures, and OpenCV webcam/RTSP input.
- Analyze frames for objects and activity, pairing visual evidence with
  timestamp, property zone, and drone telemetry.
- Keep session context so repeated appearances can be reflected in logs and
  summaries.
- Apply configurable, deterministic rules for security and drone-safety
  events.
- Store frame logs and alerts for time-, zone-, object-, and text-based
  retrieval.
- Answer follow-up questions using indexed session evidence.
- Optionally send alerts and annotated images through Telegram when bot
  credentials are configured.

### Intended value

The dashboard helps an owner review events without scrubbing all footage,
surface selected after-hours or safety conditions, and retrieve relevant
frames with a search or follow-up question. This is a prototype; it does not
control a drone or guarantee detection accuracy.

## 3. Architecture

```mermaid
flowchart LR
    A["Scenario JSON, image/video upload,<br/>browser camera, or webcam/RTSP"] --> B["Ingestion<br/>FrameInput + telemetry"]
    B --> C["YOLOv8n<br/>optional image detections"]
    C --> D["Monitoring pipeline"]
    D --> E["Gemini frame analysis<br/>or deterministic fallback"]
    E <--> F["Rolling session context"]
    E --> G["Deterministic alert rules"]
    E --> H["SQLite frame index<br/>and embeddings"]
    G --> H
    H --> I["Structured and semantic search"]
    I --> J["Grounded follow-up Q&A"]
    H --> K["Streamlit dashboard"]
    J --> K
    G -. "optional configured alerts" .-> L["Telegram"]
```

### Main components

1. **Dashboard (`app.py`):** Provides the input modes, model controls,
   analysis results, custom alert rules, frame search, and Q&A.
2. **Ingestion (`src/ingestion.py`):** Loads sample scenarios, builds custom
   frames, extracts video keyframes, and captures frames from webcam or
   reachable RTSP/HTTP sources.
3. **Perception and agent (`src/vision.py`, `src/agent.py`):** YOLOv8n can
   produce object labels and annotated images. The agent analyzes each
   frame with telemetry and a rolling context. Gemini structured output is
   used when available; a deterministic heuristic path supports offline use.
4. **Alert engine (`src/alerts.py`):** Applies predictable security and
   telemetry rules independently of the LLM.
5. **Storage and retrieval (`src/indexer.py`, `src/qa.py`):** Stores frames,
   alerts, summaries, and embeddings in SQLite; retrieves relevant evidence
   for search and follow-up answers.
6. **Model/API wrapper (`src/llm_client.py`):** Wraps Gemini text, structured
   generation, and embeddings, with retries and local fallbacks.

## 4. Prototype workflow

1. Choose a sample scenario, upload a video or image, or select a camera input.
2. For video, configure keyframe sampling and telemetry fields. For live
   camera input, choose browser capture, a bounded OpenCV/RTSP frame burst, or
   the continuous YOLO feed.
3. Optionally run YOLOv8n on image bytes. The resulting labels can be included
   with the frame description.
4. Process frames through the monitoring pipeline. The agent creates
   structured frame analyses, while the alert engine evaluates each frame.
5. Review the session summary, frame logs, detections, and alerts in the
   dashboard. Search the index or ask a follow-up question.
6. If Telegram credentials are configured, use the app's Telegram controls
   for a test alert or supported alert notifications.

Example event logs include **“Blue Ford F150 spotted at garage, 12:00.”** and
**“Person loitering at main gate, 00:01.”** Sample scenario files are stored
under `data/samples/`.

## 5. Alerts and safety rules

The deterministic alert engine currently covers:

- People in sensitive zones during the configured night window (default
  23:00–05:00), with severity influenced by explicit loitering indicators and
  repeated frames.
- Extended daytime person presence in sensitive zones.
- Vehicles at the main gate or perimeter during night hours.
- Telemetry anomalies, including altitude above the configured 120 m ceiling,
  negative altitude, or a drone fault status.

Alerts contain a severity, triggered rule, message, timestamp, zone, and
recommended action. Thresholds are held in application configuration. These
rules are prototype logic and should be validated against operational
requirements before real-world use.

## 6. Frame indexing and follow-up Q&A

`FrameIndexer` persists frame metadata, formatted logs, detected objects,
alert flags, and embedding vectors in SQLite. Alert and session-summary data
are stored alongside the frames.

The dashboard supports structured filters such as time and zone, object/text
matching, and semantic search. Search combines vector similarity with lexical
relevance. Gemini embeddings are used when available; otherwise a deterministic
local text embedding is used.

`SecurityQA` retrieves relevant indexed frames and alert evidence before
answering. Responses include cited frame IDs. If a live model response is
unavailable, deterministic answers are provided for supported question types.

## 7. Testing and verification

The offline pytest suite contains **15 tests**. The latest run completed with
**15 passed**.

| Area | Verified behavior |
|---|---|
| Agent and alerts | Vehicle logging, midnight loitering alert, daytime non-alert, repeated-vehicle context, altitude safety alert, and a mocked structured-LLM response |
| Indexing and Q&A | Object/time search, overnight time ranges, and grounded follow-up answers |
| Ingestion and vision fallback | Sample scenario loading, keyframe extraction from a synthetic MP4, and graceful behavior when the optional YOLO dependency is unavailable |
| Dashboard | Streamlit app smoke test |
| Telegram | Missing credentials are handled; photo-alert request is verified with a mock |

These are deterministic tests, not a measured model-accuracy evaluation. A
real Gemini request, physical camera, deployed RTSP source, and Telegram
delivery require external credentials, network access, and separate
end-to-end verification.

## 8. Scope and limitations

- The prototype does not connect to a flight controller or issue flight
  commands.
- A deployed Streamlit app runs OpenCV camera capture on its server. The
  browser-camera mode is for user-provided browser captures; a direct webcam
  index or RTSP feed must be reachable from the server.
- SQLite storage on a hosted app may be ephemeral across rebuilds or restarts;
  persistent multi-user storage is outside this prototype.
- No precision/recall, latency, throughput, or cost benchmarks have been
  established.
- Gemini and Telegram require credentials configured through environment
  variables or Streamlit Secrets. Secrets must not be committed to the
  repository.

## 9. Submission details

- **Deployed app:** [Add the deployed Streamlit URL]
- **Demo video:** [Add the video link or filename]
- **Code repository:** Not included as a submission item, per the assignment
  instructions.
