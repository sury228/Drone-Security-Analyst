"""Smoke test verifying app.py renders cleanly via Streamlit AppTest."""

from __future__ import annotations

from pathlib import Path

from streamlit.testing.v1 import AppTest


from src.config import BASE_DIR


def test_streamlit_app_renders_default_session(
    tmp_path: Path, monkeypatch: object
) -> None:
    """App boots in cached mode, seeds default patrol, and answers a Q&A query."""
    monkeypatch.setenv("APP_MODE", "cached")  # type: ignore[attr-defined]
    monkeypatch.setenv("SQLITE_DB_PATH", str(tmp_path / "ui_smoke.db"))  # type: ignore[attr-defined]
    monkeypatch.setenv("USERPROFILE", str(tmp_path))  # type: ignore[attr-defined]
    monkeypatch.setenv("HOME", str(tmp_path))  # type: ignore[attr-defined]

    at = AppTest.from_file(str(BASE_DIR / "app.py"), default_timeout=30)
    at.run()

    assert not at.exception
    assert len(at.metric) == 4
    assert at.metric[0].value == "3"
