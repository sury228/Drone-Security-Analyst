"""Offline unit tests for optional Telegram alert notifier."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock, patch

from src.config import AppConfig
from src.notifier import send_telegram_alert


def _make_config(tmp_path: Path, token: str = "", chat_id: str = "") -> AppConfig:
    return AppConfig(
        gemini_api_key="",
        gemini_model="gemini-3.8-flash",
        gemini_embedding_model="gemini-embedding-2",
        app_mode="cached",
        sqlite_db_path=tmp_path / "test.db",
        samples_dir=tmp_path,
        telegram_bot_token=token,
        telegram_chat_id=chat_id,
    )


def test_telegram_unconfigured_returns_false(tmp_path: Path) -> None:
    """Missing Telegram credentials should fail gracefully without raising."""
    ok, msg = send_telegram_alert(_make_config(tmp_path), "Test")
    assert ok is False
    assert "not configured" in msg.lower()


def test_telegram_send_photo_alert(tmp_path: Path) -> None:
    """Photo alerts post to /sendPhoto with chat_id, caption, and JPEG bytes."""
    cfg = _make_config(tmp_path, token="123:ABC", chat_id="999")
    mock_resp = MagicMock(status_code=200, text='{"ok": true}')

    with patch("src.notifier.requests.post", return_value=mock_resp) as mock_post:
        ok, msg = send_telegram_alert(cfg, "Truck detected!", image_bytes=b"fakejpg")

    assert ok is True
    assert "sent" in msg.lower()
    called_url = mock_post.call_args.args[0]
    assert called_url.endswith("/sendPhoto")
