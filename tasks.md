# Development Tasks Breakdown (`tasks.md`)

## Phase 0: Project Setup & Scaffolding
- [x] Define `PRD.md`, `architecture.md`, `AGENTS.md`, `README.md`
- [x] Set up `.env.example`, `requirements.txt`, `.gitignore`
- [x] Create Python virtual environment and install dependencies
- [x] Configure Gemini API key in `.env`

## Phase 1: Data Models & Ingestion Pipeline
- [x] Create `src/schemas.py` with Pydantic models (`TelemetryFrame`, `FrameInput`, `FrameAnalysis`, `SecurityAlert`, `IndexedFrame`, `SessionSummary`, `QAResponse`)
- [x] Create `src/ingestion.py` for:
  - [x] Sample simulated security datasets (normal day, repeat Ford F150 visits, midnight loitering emergency)
  - [x] Custom scenario parser (text description + telemetry)
  - [x] Video keyframe extractor using `opencv-python-headless`
- [x] Add sample data files in `data/samples/`

## Phase 2: Perception Agent & Context Memory
- [x] Create `src/llm_client.py` wrapping `google-genai` (structured JSON output, embeddings, retry + fallback handling)
- [x] Create `src/agent.py` implementing:
  - [x] Single-frame multimodal analysis (supports both text description & image bytes)
  - [x] Rolling session memory tracking object appearances & repeat counts
  - [x] One-sentence session summary generator

## Phase 3: Security Rule Engine & Frame-by-Frame Indexer
- [x] Create `src/alerts.py` with configurable rules:
  - [x] Midnight/after-hours person loitering at gate/perimeter
  - [x] Repeat/suspicious vehicle entry tracking
  - [x] Drone telemetry safety checks (altitude anomaly, fault status)
- [x] Create `src/indexer.py` using SQLite + NumPy cosine similarity:
  - [x] Store analyzed frames, telemetry, objects, and embeddings
  - [x] Query by object (`"truck"`), zone (`"garage"`), time window, or natural-language query (`"show all truck events"`)

## Phase 4: Follow-Up Q&A & Automated Testing
- [x] Create `src/qa.py` for grounded follow-up questions over indexed frames
- [x] Create `src/pipeline.py` orchestrating end-to-end session execution
- [x] Create `tests/` suite with `pytest`:
  - [x] `test_truck_logged_correctly`
  - [x] `test_midnight_loitering_alert_raised`
  - [x] `test_daytime_person_no_midnight_alert`
  - [x] `test_repeat_vehicle_context_count`
  - [x] `test_drone_altitude_safety_alert`
  - [x] `test_mocked_live_llm_client_path`
  - [x] `test_frame_index_query_by_object_and_time`
  - [x] `test_overnight_time_range_query`
  - [x] `test_followup_qa_grounded`
  - [x] `test_load_default_scenario` & `test_extract_video_keyframes_with_synthetic_mp4`
  - [x] `test_streamlit_app_renders_default_session`
- [x] Run `pytest -v` and confirm 100% pass offline (12/12 passed)

## Phase 5: Interactive Streamlit Dashboard & Caching
- [x] Build `app.py` with clean layout:
  - [x] Sidebar: mode selector (Preset Scenario / Custom Simulator / Video Upload), rule thresholds
  - [x] Top summary banner (1-sentence AI summary + KPIs)
  - [x] Active Security Alerts panel with recommended actions
  - [x] Chronological Event Logs & Frame-by-Frame Searchable Index
  - [x] Follow-up Q&A Chat interface
- [x] Add auto-seeded default cached run so the live link loads instantaneously

## Phase 6: Deployment, Report & Video Walkthrough
- [ ] Deploy live app on **Streamlit Community Cloud** or **Hugging Face Spaces**
- [ ] Verify deployed public link works in incognito browser
- [ ] Finalize Assignment Report (PDF/Google Doc) using `docs/REPORT_OUTLINE.md`
- [ ] Record 5–8 minute screen walkthrough with voiceover (80% live demo, 20% process & prompts)
- [ ] Submit all 3 public links (Deployed App, Report, Video)
