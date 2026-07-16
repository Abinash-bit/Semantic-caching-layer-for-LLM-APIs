"""Ollama provider.

Translates our OpenAI-shaped request into Ollama's ``/api/chat`` format and
translates the response (and stream) back into OpenAI shape.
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

_FINISH_MAP = {"stop": "stop", "length": "length"}


def _finish_reason(done_reason: str | None) -> str:
    if done_reason is None:
        return "stop"
    return _FINISH_MAP.get(done_reason, "stop")


def _flatten(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = [
            p.get("text", "") if isinstance(p, dict) else str(p) for p in content
        ]
        return " ".join(x for x in parts if x)
    return "" if content is None else str(content)


class OllamaProvider(Provider):
    name = "ollama"

    def __init__(
        self,
        base_url: str | None = None,
        client: httpx.AsyncClient | None = None,
    ) -> None:
        self.base_url = (base_url or settings.ollama_base_url).rstrip("/")
        self._client = client or httpx.AsyncClient(
            timeout=settings.request_timeout_seconds
        )

    def _payload(self, request: ChatCompletionRequest, stream: bool) -> dict[str, Any]:
        options: dict[str, Any] = {}
        if request.temperature is not None:
            options["temperature"] = request.temperature
        if request.max_tokens is not None:
            options["num_predict"] = request.max_tokens
        payload: dict[str, Any] = {
            "model": request.model,
            "messages": [
                {"role": m.role, "content": _flatten(m.content)}
                for m in request.messages
            ],
            "stream": stream,
        }
        if options:
            payload["options"] = options
        return payload

    def _usage(self, data: dict[str, Any]) -> dict[str, Any]:
        prompt = data.get("prompt_eval_count", 0)
        completion = data.get("eval_count", 0)
        return {
            "prompt_tokens": prompt,
            "completion_tokens": completion,
            "total_tokens": prompt + completion,
        }

    async def complete(self, request: ChatCompletionRequest) -> dict[str, Any]:
        try:
            resp = await self._client.post(
                f"{self.base_url}/api/chat",
                json=self._payload(request, stream=False),
            )
        except httpx.HTTPError as exc:
            raise ProviderError(502, f"upstream request failed: {exc}") from exc

        if resp.status_code != 200:
            raise ProviderError(resp.status_code, _safe_json(resp))

        data = resp.json()
        message = data.get("message", {})
        return {
            "id": new_completion_id(),
            "object": "chat.completion",
            "model": data.get("model", request.model),
            "choices": [
                {
                    "index": 0,
                    "message": {
                        "role": message.get("role", "assistant"),
                        "content": message.get("content", ""),
                    },
                    "finish_reason": _finish_reason(data.get("done_reason")),
                }
            ],
            "usage": self._usage(data),
        }

    async def stream(
        self, request: ChatCompletionRequest
    ) -> AsyncIterator[dict[str, Any]]:
        cid = new_completion_id()
        model = request.model
        try:
            async with self._client.stream(
                "POST",
                f"{self.base_url}/api/chat",
                json=self._payload(request, stream=True),
            ) as resp:
                if resp.status_code != 200:
                    body = await resp.aread()
                    raise ProviderError(resp.status_code, _safe_text(body))

                first = True
                async for line in resp.aiter_lines():
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        event = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                    text = event.get("message", {}).get("content", "")
                    if text:
                        role = "assistant" if first else None
                        first = False
                        yield make_chunk(cid, model, role=role, content=text)
                    if event.get("done"):
                        yield make_chunk(
                            cid,
                            model,
                            finish_reason=_finish_reason(event.get("done_reason")),
                            usage=self._usage(event),
                        )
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
