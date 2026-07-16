"""Anthropic provider.

Translates our OpenAI-shaped request into the Anthropic Messages API and
translates the response (and stream) back into OpenAI shape, so clients always
see a single contract.
"""

from __future__ import annotations

import json
from collections.abc import AsyncIterator
from typing import Any

import httpx

from app.config import settings
from app.models import ChatCompletionRequest
from app.providers.base import (
    Provider,
    ProviderError,
    make_chunk,
    new_completion_id,
)

_ANTHROPIC_VERSION = "2023-06-01"
_DEFAULT_MAX_TOKENS = 1024

# Anthropic stop_reason -> OpenAI finish_reason.
_FINISH_MAP = {
    "end_turn": "stop",
    "stop_sequence": "stop",
    "max_tokens": "length",
    "tool_use": "tool_calls",
}


def _finish_reason(stop_reason: str | None) -> str | None:
    if stop_reason is None:
        return None
    return _FINISH_MAP.get(stop_reason, "stop")


def _flatten(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = [
            p.get("text", "") if isinstance(p, dict) else str(p) for p in content
        ]
        return " ".join(x for x in parts if x)
    return "" if content is None else str(content)


class AnthropicProvider(Provider):
    name = "anthropic"

    def __init__(
        self,
        api_key: str | None = None,
        base_url: str | None = None,
        client: httpx.AsyncClient | None = None,
    ) -> None:
        self.api_key = api_key if api_key is not None else settings.anthropic_api_key
        self.base_url = (base_url or settings.anthropic_base_url).rstrip("/")
        self._client = client or httpx.AsyncClient(
            timeout=settings.request_timeout_seconds
        )

    def _headers(self) -> dict[str, str]:
        if not self.api_key:
            raise ProviderError(401, "ANTHROPIC_API_KEY is not configured")
        return {
            "x-api-key": self.api_key,
            "anthropic-version": _ANTHROPIC_VERSION,
            "content-type": "application/json",
        }

    def _payload(self, request: ChatCompletionRequest, stream: bool) -> dict[str, Any]:
        messages = [
            {"role": m.role, "content": _flatten(m.content)}
            for m in request.messages
            if m.role in ("user", "assistant")
        ]
        payload: dict[str, Any] = {
            "model": request.model,
            "messages": messages,
            "max_tokens": request.max_tokens or _DEFAULT_MAX_TOKENS,
            "stream": stream,
        }
        system = request.system_prompt()
        if system:
            payload["system"] = system
        if request.temperature is not None:
            payload["temperature"] = request.temperature
        return payload

    async def complete(self, request: ChatCompletionRequest) -> dict[str, Any]:
        try:
            resp = await self._client.post(
                f"{self.base_url}/v1/messages",
                headers=self._headers(),
                json=self._payload(request, stream=False),
            )
        except httpx.HTTPError as exc:
            raise ProviderError(502, f"upstream request failed: {exc}") from exc

        if resp.status_code != 200:
            raise ProviderError(resp.status_code, _safe_json(resp))

        data = resp.json()
        text = "".join(
            block.get("text", "")
            for block in data.get("content", [])
            if block.get("type") == "text"
        )
        usage = data.get("usage", {})
        return {
            "id": data.get("id", new_completion_id()),
            "object": "chat.completion",
            "model": data.get("model", request.model),
            "choices": [
                {
                    "index": 0,
                    "message": {"role": "assistant", "content": text},
                    "finish_reason": _finish_reason(data.get("stop_reason")),
                }
            ],
            "usage": {
                "prompt_tokens": usage.get("input_tokens", 0),
                "completion_tokens": usage.get("output_tokens", 0),
                "total_tokens": usage.get("input_tokens", 0)
                + usage.get("output_tokens", 0),
            },
        }

    async def stream(
        self, request: ChatCompletionRequest
    ) -> AsyncIterator[dict[str, Any]]:
        cid = new_completion_id()
        model = request.model
        try:
            async with self._client.stream(
                "POST",
                f"{self.base_url}/v1/messages",
                headers=self._headers(),
                json=self._payload(request, stream=True),
            ) as resp:
                if resp.status_code != 200:
                    body = await resp.aread()
                    raise ProviderError(resp.status_code, _safe_text(body))

                first = True
                async for line in resp.aiter_lines():
                    line = line.strip()
                    if not line or not line.startswith("data:"):
                        continue
                    data = line[len("data:"):].strip()
                    try:
                        event = json.loads(data)
                    except json.JSONDecodeError:
                        continue
                    etype = event.get("type")
                    if etype == "content_block_delta":
                        delta = event.get("delta", {})
                        if delta.get("type") == "text_delta":
                            role = "assistant" if first else None
                            first = False
                            yield make_chunk(
                                cid, model, role=role, content=delta.get("text", "")
                            )
                    elif etype == "message_delta":
                        stop = event.get("delta", {}).get("stop_reason")
                        if stop:
                            yield make_chunk(
                                cid, model, finish_reason=_finish_reason(stop)
                            )
                    elif etype == "message_stop":
                        break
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
