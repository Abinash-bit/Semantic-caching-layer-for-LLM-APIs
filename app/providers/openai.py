"""OpenAI provider — forwards requests to the real OpenAI chat completions API."""

from __future__ import annotations

import json
from collections.abc import AsyncIterator
from typing import Any

import httpx

from app.config import settings
from app.models import ChatCompletionRequest
from app.providers.base import Provider, ProviderError


class OpenAIProvider(Provider):
    """Talks to OpenAI's ``/chat/completions`` over httpx (async)."""

    name = "openai"

    def __init__(
        self,
        api_key: str | None = None,
        base_url: str | None = None,
        client: httpx.AsyncClient | None = None,
    ) -> None:
        self.api_key = api_key or settings.openai_api_key
        self.base_url = (base_url or settings.openai_base_url).rstrip("/")
        self._client = client or httpx.AsyncClient(
            timeout=settings.request_timeout_seconds
        )

    def _headers(self) -> dict[str, str]:
        return {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }

    async def complete(self, request: ChatCompletionRequest) -> dict[str, Any]:
        payload = request.model_dump(exclude_none=True)
        payload["stream"] = False

        try:
            resp = await self._client.post(
                f"{self.base_url}/chat/completions",
                headers=self._headers(),
                json=payload,
            )
        except httpx.HTTPError as exc:
            raise ProviderError(502, f"upstream request failed: {exc}") from exc

        if resp.status_code != 200:
            raise ProviderError(resp.status_code, _safe_json(resp))
        return resp.json()

    async def stream(
        self, request: ChatCompletionRequest
    ) -> AsyncIterator[dict[str, Any]]:
        payload = request.model_dump(exclude_none=True)
        payload["stream"] = True
        # Ask OpenAI to include a final usage chunk so we can price cache hits.
        payload.setdefault("stream_options", {"include_usage": True})

        try:
            async with self._client.stream(
                "POST",
                f"{self.base_url}/chat/completions",
                headers=self._headers(),
                json=payload,
            ) as resp:
                if resp.status_code != 200:
                    body = await resp.aread()
                    raise ProviderError(resp.status_code, _safe_text(body))
                # OpenAI already emits OpenAI-shaped chunks; pass them through.
                async for line in resp.aiter_lines():
                    if not line or not line.startswith("data:"):
                        continue
                    data = line[len("data:"):].strip()
                    if data == "[DONE]":
                        break
                    try:
                        yield json.loads(data)
                    except json.JSONDecodeError:
                        continue
        except httpx.HTTPError as exc:
            raise ProviderError(502, f"upstream stream failed: {exc}") from exc

    async def aclose(self) -> None:
        await self._client.aclose()


def _safe_json(resp: httpx.Response) -> Any:
    try:
        return resp.json()
    except ValueError:
        return resp.text


def _safe_text(body: bytes) -> Any:
    try:
        return json.loads(body)
    except (json.JSONDecodeError, ValueError):
        return body.decode("utf-8", errors="replace")
