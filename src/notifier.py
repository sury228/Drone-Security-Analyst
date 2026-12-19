"""Optional Telegram Bot notification sender for security alerts."""

from __future__ import annotations

import requests

from src.config import AppConfig


def send_telegram_alert(
    config: AppConfig,
    message: str,
    image_bytes: bytes | None = None,
    timeout_sec: int = 10,
) -> tuple[bool, str]:
    """Send a text or annotated-photo alert to Telegram via Bot API.

    Returns (success, status_message). Never raises on network or HTTP errors.
    """
    if not config.has_telegram:
        return (
            False,
            "Telegram not configured. Set TELEGRAM_BOT_TOKEN and TELEGRAM_CHAT_ID in .env.",
        )

    base_url = f"https://api.telegram.org/bot{config.telegram_bot_token}"
    try:
        if image_bytes:
            resp = requests.post(
                f"{base_url}/sendPhoto",
                data={
                    "chat_id": config.telegram_chat_id,
                    "caption": message[:1024],
                },
                files={"photo": ("alert.jpg", image_bytes, "image/jpeg")},
                timeout=timeout_sec,
            )
        else:
            resp = requests.post(
                f"{base_url}/sendMessage",
                data={
                    "chat_id": config.telegram_chat_id,
                    "text": message[:4096],
                },
                timeout=timeout_sec,
            )

        if resp.status_code == 200:
            return True, "Alert sent to Telegram!"
        return False, f"Telegram API error ({resp.status_code}): {resp.text[:200]}"
    except Exception as exc:
        return False, f"Failed to reach Telegram: {exc}"
