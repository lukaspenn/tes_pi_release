"""DeepSeek API client via OpenRouter."""
from __future__ import annotations

import asyncio
import logging
from typing import Any, Optional

import httpx

from tes.config import ApiSettings

logger = logging.getLogger(__name__)


class DeepSeekClient:
    """Thin async wrapper around the OpenRouter chat completions endpoint."""

    def __init__(self, settings: ApiSettings) -> None:
        self._settings = settings
        self._client: Optional[httpx.AsyncClient] = None

    async def _ensure_client(self) -> httpx.AsyncClient:
        if self._client is None:
            headers = {
                "Authorization": f"Bearer {self._settings.api_key}",
                "HTTP-Referer": "https://localhost",
                "X-Title": "Third Eye Shield",
            }
            self._client = httpx.AsyncClient(base_url=self._settings.base_url, headers=headers, timeout=self._settings.timeout_seconds)
        return self._client

    async def generate_reply(self, message: str, additional_context: Optional[dict[str, Any]] = None) -> str:
        """Send a message to DeepSeek and return the response text."""

        payload = {
            "model": self._settings.model,
            "input": [
                {
                    "role": "system",
                    "content": "You are an empathetic caregiving companion speaking to an elderly person.",
                },
                {
                    "role": "user",
                    "content": message,
                },
            ],
        }
        if additional_context:
            payload["metadata"] = additional_context

        client = await self._ensure_client()
        logger.debug("DeepSeek request payload=%s", payload)
        response = await client.post("/chat/completions", json=payload)
        response.raise_for_status()
        data = response.json()
        logger.debug("DeepSeek raw response=%s", data)
        return data["data"][0]["choices"][0]["message"]["content"]

    async def aclose(self) -> None:
        if self._client:
            await self._client.aclose()
            self._client = None

    def generate_reply_blocking(self, message: str, additional_context: Optional[dict[str, Any]] = None) -> str:
        """Convenience method for synchronous callers."""

        return asyncio.run(self.generate_reply(message, additional_context))
