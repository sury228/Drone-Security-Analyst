# Engineering & AI Prompt Log (`PROMPTS_LOG.md`)

A chronological log of how I structured, directed, and iteratively refined the **Drone Security Analyst Agent** using AI coding tools. Use this directly for the **Report ("AI Tool Usage")** and the **20% Process section of the 5–8 minute video walkthrough**.

---

## Stage 1 — Problem Breakdown & Spec-First Planning
* **Prompt:**
  > *"read and tell me the problem and how to solve it in hinglish"*
  > *"suggest me an LLM API"*
  > *"make a complete prompt from initial to final stage for overall building the project and before that make files like README.md, PRD.md, architecture.md, tasks.md, AGENTS.md, .env.example, requirements.txt, .gitignore"*
* **Why it mattered:** Instead of jumping straight into coding, I established product requirements (`PRD.md`), system architecture (`architecture.md`), phased checklist (`tasks.md`), and AI guardrails (`AGENTS.md`) first.

---

## Stage 2 — Environment & Core Prototype Setup
* **Prompt:**
  > *"make a virtual environment"* / *"in cmd"* / *"now see files and tell are we ready to initiate?"* / *"ok go ahead"*
* **Outcome:** Created `.venv`, installed dependencies, configured `GEMINI_API_KEY` (`gemini-3.8-flash` + `gemini-embedding-2`), built modular `src/` backend, SQLite indexer, and initial `pytest` suite (12/12 passing offline).

---

## Stage 3 — Pivoting from Mock Examples to Real Vision (YOLOv8n + Gemini VLM)
* **Prompt:**
  > *"jo tumne dashboard banaya hai usme se sirf 2-3 example rakho baki sb hata do or mujhe real jo actual kaam kare vo chahiye to uska kuch karo"*
  > *"hm yolo use kar sakte hai??"*
* **Outcome:**
  * Removed synthetic clutter and kept only **3 real photorealistic drone camera examples** (`delivery_gate.jpg`, `truck_garage.jpg`, `midnight_gate_person.jpg`).
  * Integrated real **`ultralytics` YOLOv8n** (`src/vision.py`) for bounding-box detection while keeping `opencv-python-headless` intact for cloud deployment.
  * Wired **YOLO → Gemini VLM → Context Note → SQLite** so YOLO detects objects and Gemini understands context, colors, activity, and repeat visits.

---

## Stage 4 — Decoupling Alerts & Real 3-Step Product Flow
* **Prompt:**
  > *"I need simple things: ingestion (telemetry + video), then 2nd understanding object & context (YOLO + API key), don't hardcode alerts there — keep alerts separate in the dashboard so user can add custom alert rules. And 3rd, time-bound by video duration or real-time drone timezone."*
* **Outcome:** Rebuilt `app.py` around a clean 3-step UX:
  1. **Ingestion & Time Mode** (video duration vs. real-time timezone clock)
  2. **Understanding** (YOLOv8n bounding boxes + Gemini context notes + repeat sightings banner)
  3. **Custom Alert Rules** (user-defined keyword, zone, severity, hour window, with remove button)

---

## Stage 5 — Bug Catching & Real-World Polish (Manual QA Iterations)
* **Large 4K Video Upload Fix:**
  * *Issue spotted:* `AxiosError: Network Error` uploading a 158.9MB 4K MP4 clip.
  * *Fix:* Created `.streamlit/config.toml` raising `maxUploadSize = 500` and `maxMessageSize = 500`.
* **Scene Detection & Exact Video Timestamps:**
  * *Prompt:* *"why showing always the main gate? I also want Gemini to see what it is — it's a highway — and when it's a video show the exact time period (e.g., 4.3s of 8.3s)."*
  * *Fix:* Added default `auto_detect` zone mode + `highway` option, and switched video frame timestamps from `HH:MM` to exact seconds (`0.0s`, `2.0s`, `4.0s`…).
* **Custom Alert Matching on Video Offset Timestamps:**
  * *Prompt:* *"putted this in alert but shown no frame is detected"*
  * *Fix:* Skipped clock-hour filtering (`00:00–05:00`) for video offset timestamps (`4.0s`) so alerts match directly on object + zone.
* **Concise 1-Line Grounded Q&A:**
  * *Prompt:* *"make this clear what I asked and need simple one line accurate answer"*
  * *Fix:* Refined `src/qa.py` (both Gemini prompt and deterministic fallback) so `"how many truck were there"` returns one clean sentence with cited frames instead of dumping unrelated entities.

---

## Stage 6 — Live Security Camera / RTSP Stream Extension
* **Prompt:**
  > *"if I want to connect it with a live stream security camera is this able to do that?"* → *"ok do it"*
* **Outcome:** Added `capture_stream_frames()` in `src/ingestion.py` and the **`Live Camera / RTSP Stream`** input source in `app.py` supporting both local webcams (`0`) and RTSP/HTTP camera URLs (`rtsp://...`).
