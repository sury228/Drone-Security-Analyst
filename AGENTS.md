# AGENTS.md — AI Coding Guidelines & Project Rules

This file defines rules for any AI coding assistant (Antigravity, Claude Code, Cursor, Codex) working on the **Drone Security Analyst Agent** repository.

---

## 1. Project Context
* **Goal:** Build a production-style prototype for a docked drone security monitoring agent that processes telemetry + video frames, logs contextual events, triggers alerts, indexes frames for search, and provides an interactive Streamlit dashboard.
* **Tech Stack:** Python 3.11+, `google-genai` (Gemini API), `pydantic`, `sqlite3`, `numpy`, `opencv-python-headless`, `streamlit`, `pytest`.

---

## 2. Directory & Architecture Rules
Keep code modular under `src/` and UI strictly in `app.py`:
```text
├── app.py                  # Streamlit UI only (no heavy business logic)
├── src/
│   ├── __init__.py
│   ├── config.py           # Env loading and app settings
│   ├── schemas.py          # Pydantic data contracts
│   ├── ingestion.py        # Telemetry & frame/video loaders
│   ├── llm_client.py       # Gemini API wrapper + retry/fallback
│   ├── agent.py            # Frame analysis, rolling context, summary
│   ├── alerts.py           # Security & safety alert rule engine
│   ├── indexer.py          # SQLite + vector/keyword frame indexing
│   └── qa.py               # Grounded follow-up Q&A over indexed frames
├── data/
│   └── samples/            # Sample telemetry + frame/video fixtures
├── tests/                  # Pytest unit & scenario tests
└── docs/                   # Optional diagrams / notes for report
```

---

## 3. Coding Standards
* **Type Hints & Docstrings:** All public functions and classes must include Python type annotations and concise docstrings.
* **Structured Outputs:** Use Pydantic models in `src/schemas.py` for all telemetry inputs, LLM outputs, alerts, and search results.
* **No Secrets in Code:** Never hardcode API keys. Always read from environment variables / Streamlit secrets via `src/config.py`.
* **Graceful Fallback (Critical for Deployed Demo):**
  * Wrap Gemini API calls with retry + clean fallback/cached response handling so `429` rate limits or missing keys never crash the UI.
  * Deterministic rule-based alerting must always function independently of LLM availability.
* **No Logic Duplication:** Share common formatting, timestamp parsing, and DB helpers rather than duplicating code across modules.

---

## 4. Testing Rules
* Every core behavior must have deterministic unit tests in `tests/` that run offline (`pytest -v`) without requiring live API calls (use mocked LLM client responses or heuristic fallback).
* Always run `pytest` after modifying `src/` modules and confirm all tests pass.

---

## 5. Deployment Constraints
* Use `opencv-python-headless` (never full `opencv-python`) so Linux cloud containers (Streamlit Community Cloud / Hugging Face Spaces) build cleanly.
* Keep dependencies minimal and pure-Python/wheel-friendly in `requirements.txt`.
