# Drone Security Analyst Agent

An agentic AI prototype for autonomous property monitoring via a docked security drone. The system ingests paired drone telemetry and video frames, identifies objects and behaviors with cross-frame context, triggers real-time security/safety alerts, indexes every frame for instant search, and answers natural-language follow-up questions via an interactive dashboard.

---

## Key Features
* **Dual Input Pipeline:** Supports simulated JSON telemetry/frame scenarios, live custom frame simulation, and real video uploads (`.mp4`/`.mov`/`.avi` keyframe extraction via `opencv-python-headless`).
* **Context-Aware VLM Analysis:** Uses Google Gemini (`google-genai`) with rolling session memory to recognize objects, track repeat visits (e.g., *"Blue Ford F150 entered twice today"*), and log contextual events.
* **Real-Time Alert Engine:** Combines deterministic security/safety rules (e.g., midnight loitering near main gate, drone altitude safety ceiling) with AI-generated response recommendations.
* **Frame-by-Frame Index & Search:** Stores timestamps, telemetry, detected objects, descriptions, and embeddings in SQLite for fast filtering and hybrid semantic search (`"show all truck events"`).
* **One-Sentence Summary & Follow-Up Q&A:** Summarizes the entire session in one sentence and answers natural-language queries grounded in indexed frames.
* **Interactive Streamlit Dashboard:** Clean, deployment-ready UI with cached demo auto-seeding + live simulation controls.

### Deployment
Use `opencv-python-headless` for video and image processing. `ultralytics`
provides YOLO detection; the Linux libraries listed in `packages.txt` are
needed by OpenCV on Streamlit Community Cloud. If YOLO or its model is
unavailable at runtime, the dashboard falls back to image/Gemini/heuristic
processing.

---

## Project Structure
```text
.
├── AGENTS.md                        # AI assistant coding guidelines
├── PRD.md                           # Product requirements & property owner value
├── architecture.md                  # System design, data pipeline & scalability plan
├── tasks.md                         # Phased implementation checklist
├── pytest.ini                       # Pytest path & discovery config
├── requirements.txt                 # Python dependencies
├── .env.example                     # Environment variable template
├── .gitignore                       # Git exclusions
├── app.py                           # Streamlit dashboard UI
├── src/
│   ├── __init__.py
│   ├── config.py                    # Env & Streamlit secrets loader
│   ├── schemas.py                   # Pydantic data contracts
│   ├── ingestion.py                 # Simulated JSON, custom frame & MP4 keyframe loader
│   ├── llm_client.py                # Google GenAI wrapper + retry & fallback embeddings
│   ├── agent.py                     # Frame analysis, rolling context & 1-sentence summary
│   ├── alerts.py                    # Deterministic security & safety alert rules
│   ├── indexer.py                   # SQLite + NumPy cosine similarity indexer
│   ├── qa.py                        # Grounded follow-up Q&A over indexed frames
│   └── pipeline.py                  # End-to-end session orchestration
├── data/
│   └── samples/
│       ├── default_24h_security.json
│       └── midnight_intrusion.json
├── docs/
│   └── REPORT_OUTLINE.md            # Report structure & 5–8 min video script
└── tests/
    ├── test_agent_and_alerts.py
    ├── test_app_smoke.py
    ├── test_indexer_and_qa.py
    └── test_ingestion.py
```

---

## Local Setup (Windows CMD)

1. **Activate virtual environment**
   ```cmd
   .venv\Scripts\activate.bat
   ```

2. **Install dependencies**
   ```cmd
   pip install -r requirements.txt
   ```

3. **Configure environment variables**
   ```cmd
   copy .env.example .env
   ```
   Add your free API key from [Google AI Studio](https://aistudio.google.com) to `GEMINI_API_KEY` in `.env`.

4. **Run offline test suite**
   ```cmd
   pytest -v
   ```
   *(All 12 tests run offline with deterministic fixtures and Streamlit `AppTest`.)*

5. **Launch dashboard**
   ```cmd
   streamlit run app.py
   ```
