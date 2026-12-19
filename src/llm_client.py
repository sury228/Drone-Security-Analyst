"""Gemini API client wrapper with retry, embeddings, and deterministic fallback."""

from __future__ import annotations

import hashlib
import json
import math
import re
import time
from typing import Any, Optional

from google import genai
from google.genai import types
from pydantic import BaseModel

from src.config import AppConfig

LOCAL_EMBED_DIM = 128


def compute_local_embedding(text: str, dim: int = LOCAL_EMBED_DIM) -> list[float]:
    """Build a normalized deterministic bag-of-words/n-gram embedding offline."""
    vec = [0.0] * dim
    tokens = re.findall(r"[a-z0-9]+", text.lower())
    if not tokens:
        return vec

    features = list(tokens) + [
        f"{tokens[i]}_{tokens[i + 1]}" for i in range(len(tokens) - 1)
    ]
    for feat in features:
        digest = hashlib.sha256(feat.encode("utf-8")).digest()
        idx = int.from_bytes(digest[:4], "little") % dim
        sign = 1.0 if (digest[4] % 2 == 0) else -1.0
        vec[idx] += sign

    norm = math.sqrt(sum(v * v for v in vec))
    if norm == 0.0:
        return vec
    return [v / norm for v in vec]


def _compress_image_for_vlm(image_bytes: bytes, max_dim: int = 960, quality: int = 75) -> bytes:
    """Downscale large camera/4K frames before sending to Gemini to cut upload & latency."""
    try:
        import cv2
        import numpy as np

        arr = np.frombuffer(image_bytes, dtype=np.uint8)
        bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        if bgr is None:
            return image_bytes
        h, w = bgr.shape[:2]
        if max(h, w) > max_dim:
            scale = max_dim / float(max(h, w))
            bgr = cv2.resize(bgr, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)
        ok, enc = cv2.imencode(".jpg", bgr, [int(cv2.IMWRITE_JPEG_QUALITY), quality])
        return enc.tobytes() if ok else image_bytes
    except Exception:
        return image_bytes


class LLMClient:
    """Wrapper around Google GenAI SDK supporting multimodal calls and fallbacks."""

    def __init__(self, config: AppConfig) -> None:
        """Initialize client if API key and live/hybrid mode are active."""
        self.config = config
        self._client: Optional[genai.Client] = None
        if config.app_mode != "cached" and config.has_api_key:
            self._client = genai.Client(api_key=config.gemini_api_key)

    @property
    def is_live_enabled(self) -> bool:
        """Return True when live Gemini API calls are permitted and configured."""
        return self._client is not None and self.config.app_mode in ("hybrid", "live")

    def generate_structured(
        self,
        prompt: str,
        schema: type[BaseModel],
        image_bytes: bytes | None = None,
        max_retries: int = 2,
    ) -> Optional[dict[str, Any]]:
        """Invoke Gemini and parse JSON matching a Pydantic schema, or return None."""
        if not self.is_live_enabled or self._client is None:
            return None

        contents: list[Any] = [prompt]
        if image_bytes:
            fast_bytes = _compress_image_for_vlm(image_bytes)
            contents.append(
                types.Part.from_bytes(data=fast_bytes, mime_type="image/jpeg")
            )

        gen_config = types.GenerateContentConfig(
            response_mime_type="application/json",
            response_schema=schema,
            temperature=0.1,
        )

        delay = 0.5
        for attempt in range(max_retries + 1):
            try:
                response = self._client.models.generate_content(
                    model=self.config.gemini_model,
                    contents=contents,
                    config=gen_config,
                )
                raw_text = (response.text or "").strip()
                if not raw_text:
                    return None
                return json.loads(raw_text)
            except Exception as exc:
                err_str = str(exc).lower()
                if "429" in err_str or "quota" in err_str or "resource_exhausted" in err_str:
                    return None
                if attempt < max_retries:
                    time.sleep(delay)
                    delay *= 2.0
                else:
                    return None
        return None

    def generate_text(
        self,
        prompt: str,
        max_retries: int = 2,
    ) -> Optional[str]:
        """Generate a plain-text response from Gemini, or return None on failure."""
        if not self.is_live_enabled or self._client is None:
            return None

        delay = 1.0
        for attempt in range(max_retries + 1):
            try:
                response = self._client.models.generate_content(
                    model=self.config.gemini_model,
                    contents=prompt,
                    config=types.GenerateContentConfig(temperature=0.2),
                )
                text = (response.text or "").strip()
                return text or None
            except Exception as exc:
                err_str = str(exc).lower()
                if "429" in err_str or "quota" in err_str or "resource_exhausted" in err_str:
                    return None
                if attempt < max_retries:
                    time.sleep(delay)
                    delay *= 2.0
                else:
                    return None
        return None

    def embed_text(self, text: str) -> tuple[list[float], bool]:
        """Return (embedding_vector, used_fallback) using Gemini or local hashing."""
        if self.is_live_enabled and self._client is not None:
            try:
                res = self._client.models.embed_content(
                    model=self.config.gemini_embedding_model,
                    contents=text,
                )
                if res.embeddings and res.embeddings[0].values:
                    return list(res.embeddings[0].values), False
            except Exception:
                pass
        return compute_local_embedding(text), True
