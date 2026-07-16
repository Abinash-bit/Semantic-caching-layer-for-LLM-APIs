"""Provider abstraction + shared OpenAI-shape translation helpers.

Every upstream LLM backend implements the same contract: take an OpenAI-shaped
``ChatCompletionRequest`` and return an OpenAI-shaped response — either as a
single dict (``complete``) or as a stream of ``chat.completion.chunk`` dicts
(``stream``). Keeping one contract means the cache, proxy, and clients never
care which backend actually served a request.

The helpers here build chunks and re-assemble a full response from a chunk
stream, so streaming misses can be buffered and cached exactly like a
non-streaming response.
"""

from __future__ import annotations

import time
import uuid
from abc import ABC, abstractmethod
from collections.abc import AsyncIterator
from typing import Any

from app.models import ChatCompletionRequest


class ProviderError(Exception):
    """Raised when an upstream provider returns a non-success response.

    Carries the upstream HTTP status and (best-effort) parsed error body so the
    proxy can relay a faithful error to the client without caching it.
    """

    def __init__(self, status_code: int, detail: Any) -> None:
        super().__init__(f"provider error {status_code}: {detail}")
        self.status_code = status_code
        self.detail = detail


class Provider(ABC):
    """Abstract async LLM provider."""

    name: str = "base"

    @abstractmethod
    async def complete(self, request: ChatCompletionRequest) -> dict[str, Any]:
        """Forward a non-streaming chat completion and return the response dict.

        Implementations must raise :class:`ProviderError` on any non-2xx
        upstream response so that errors are never cached.
        """
        raise NotImplementedError

    @abstractmethod
    def stream(
        self, request: ChatCompletionRequest
    ) -> AsyncIterator[dict[str, Any]]:
        """Yield OpenAI-shaped ``chat.completion.chunk`` dicts.

        Implementations translate the provider's native stream into OpenAI chunk
        shape. They must raise :class:`ProviderError` (or let network errors
        propagate) if the stream cannot complete, so partial output is not
        cached.
        """
        raise NotImplementedError

    async def aclose(self) -> None:
        """Release any held network resources. Override if needed."""
        return None


# --- OpenAI-shape helpers shared by all providers -----------------------------

def new_completion_id() -> str:
    return f"chatcmpl-{uuid.uuid4().hex}"


def make_chunk(
    chunk_id: str,
    model: str | None,
    *,
    role: str | None = None,
    content: str | None = None,
    finish_reason: str | None = None,
    created: int | None = None,
    usage: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Build one OpenAI ``chat.completion.chunk`` dict."""
    delta: dict[str, Any] = {}
    if role is not None:
        delta["role"] = role
    if content is not None:
        delta["content"] = content
    chunk: dict[str, Any] = {
        "id": chunk_id,
        "object": "chat.completion.chunk",
        "created": created or int(time.time()),
        "model": model,
        "choices": [
            {"index": 0, "delta": delta, "finish_reason": finish_reason}
        ],
    }
    if usage is not None:
        chunk["usage"] = usage
    return chunk


def assemble_from_chunks(chunks: list[dict[str, Any]]) -> dict[str, Any]:
    """Reassemble a full ``chat.completion`` response from streamed chunks."""
    content_parts: list[str] = []
    role = "assistant"
    finish_reason: str | None = None
    model: str | None = None
    cid: str | None = None
    created: int | None = None
    usage: dict[str, Any] | None = None

    for c in chunks:
        model = c.get("model", model)
        cid = c.get("id", cid)
        created = c.get("created", created)
        if c.get("usage"):
            usage = c["usage"]
        choices = c.get("choices") or []
        if not choices:
            continue
        choice = choices[0]
        delta = choice.get("delta", {}) or {}
        if delta.get("role"):
            role = delta["role"]
        if delta.get("content"):
            content_parts.append(delta["content"])
        if choice.get("finish_reason"):
            finish_reason = choice["finish_reason"]

    response: dict[str, Any] = {
        "id": cid or new_completion_id(),
        "object": "chat.completion",
        "created": created or int(time.time()),
        "model": model,
        "choices": [
            {
                "index": 0,
                "message": {"role": role, "content": "".join(content_parts)},
                "finish_reason": finish_reason,
            }
        ],
    }
    if usage is not None:
        response["usage"] = usage
    return response
