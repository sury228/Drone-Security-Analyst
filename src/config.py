"""Application configuration and environment loading."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent.parent
load_dotenv(BASE_DIR / ".env")


def _get_setting(key: str, default: str = "") -> str:
    """Read a setting from environment variables, falling back to Streamlit secrets."""
    val = os.getenv(key)
    if val:
        return val.strip()
    try:
        import streamlit as st

        if key in st.secrets:
            return str(st.secrets[key]).strip()
    except Exception:
        pass
    return default


@dataclass(frozen=True)
class AppConfig:
    """Immutable runtime settings for the Drone Security Analyst Agent."""

    gemini_api_key: str
    gemini_model: str
    gemini_embedding_model: str
    app_mode: Literal["hybrid", "live", "cached"]
    sqlite_db_path: Path
    samples_dir: Path
    night_start_hour: int = 23
    night_end_hour: int = 5
    loiter_dwell_threshold: int = 2
    max_safe_altitude_m: float = 120.0
    telegram_bot_token: str = ""
    telegram_chat_id: str = ""

    @property
    def has_api_key(self) -> bool:
        """Return True if a non-placeholder Gemini API key is configured."""
        return bool(
            self.gemini_api_key
            and self.gemini_api_key != "your_gemini_api_key_here"
        )

    @property
    def has_telegram(self) -> bool:
        """Return True if Telegram bot token and chat ID are configured."""
        return bool(
            self.telegram_bot_token
            and self.telegram_chat_id
            and self.telegram_bot_token != "your_telegram_bot_token_here"
            and self.telegram_chat_id != "your_telegram_chat_id_here"
        )


def load_config() -> AppConfig:
    """Load and normalize application configuration from environment."""
    raw_mode = _get_setting("APP_MODE", "hybrid").lower()
    app_mode: Literal["hybrid", "live", "cached"] = (
        raw_mode if raw_mode in ("hybrid", "live", "cached") else "hybrid"
    )
    raw_db = _get_setting("SQLITE_DB_PATH", "data/drone_security.db")
    db_path = Path(raw_db)
    if not db_path.is_absolute():
        db_path = BASE_DIR / db_path

    return AppConfig(
        gemini_api_key=_get_setting("GEMINI_API_KEY", ""),
        gemini_model=_get_setting("GEMINI_MODEL", "gemini-3.8-flash"),
        gemini_embedding_model=_get_setting(
            "GEMINI_EMBEDDING_MODEL", "gemini-embedding-2"
        ),
        app_mode=app_mode,
        sqlite_db_path=db_path,
        samples_dir=BASE_DIR / "data" / "samples",
        telegram_bot_token=_get_setting("TELEGRAM_BOT_TOKEN", ""),
        telegram_chat_id=_get_setting("TELEGRAM_CHAT_ID", ""),
    )
