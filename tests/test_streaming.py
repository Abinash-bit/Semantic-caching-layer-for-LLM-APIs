"""Streaming + provider-routing tests (no network).

Covers the Day 5 contract:
  * a streamed MISS buffers the chunks and caches the assembled result;
  * an identical streamed request is then a HIT replayed from cache;
  * an interrupted stream is NEVER cached;
  * the router maps model names to the right provider;
  * Anthropic/Ollama native streams translate into OpenAI chunk shape.
"""

from __future__ import annotations

import json

import httpx
import pytest

from app.cache.keys import partition_tag
from app.models import CacheResult, ChatCompletionRequest
from app.providers import get_provider
from app.providers.anthropic import AnthropicProvider
from app.providers.ollama import OllamaProvider
from app.providers.openai import OpenAIProvider
from app.proxy import handle_chat_completion_streaming


class FakeEngine:
    """In-memory stand-in for CacheEngine (no embeddings, no Redis)."""

    def __init__(self) -> None:
        self._data: dict[str, dict] = {}
        self.saves = 0

    @staticmethod
    def _key(req: ChatCompletionRequest) -> str:
        tag = partition_tag(
            req.provider, req.model, req.system_prompt(), req.temperature, req.max_tokens
        )
        return f"{tag}::{req.user_prompt()}"

    async def lookup(self, request, threshold=None):
        entry = self._data.get(self._key(request))
        if entry is None:
            return None
        return CacheResult(response=entry, similarity=1.0, entry_id="fake", hit_count=1)

    async def save(self, request, response, ttl_seconds=None):
        self.saves += 1
        self._data[self._key(request)] = response
        return "fake"


class StreamingProvider:
    """Yields OpenAI chunks; optionally raises mid-stream to simulate a cutoff."""

    def __init__(self, tokens, finish="stop", fail_after=None):
        self.tokens = tokens
        self.finish = finish
        self.fail_after = fail_after
        self.stream_calls = 0

    async def stream(self, request):
        self.stream_calls += 1
        for i, tok in enumerate(self.tokens):
            if self.fail_after is not None and i >= self.fail_after:
                raise RuntimeError("simulated upstream cutoff")
            yield {
                "id": "chatcmpl-x",
                "object": "chat.completion.chunk",
                "model": request.model,
                "choices": [
                    {
                        "index": 0,
                        "delta": {"role": "assistant", "content": tok}
                        if i == 0
                        else {"content": tok},
                        "finish_reason": None,
                    }
                ],
            }
        if self.fail_after is None:
            yield {
                "id": "chatcmpl-x",
                "object": "chat.completion.chunk",
                "model": request.model,
                "choices": [{"index": 0, "delta": {}, "finish_reason": self.finish}],
            }

    async def complete(self, request):  # pragma: no cover - unused here
        raise NotImplementedError


def _req(user="Say hello", stream=True):
    return ChatCompletionRequest(
        model="gpt-4o-mini",
        messages=[{"role": "user", "content": user}],
        temperature=0.0,
        max_tokens=32,
        stream=stream,
    )


def _parse(events):
    out = []
    for e in events:
        for line in e.splitlines():
            if line.startswith("data:"):
                d = line[len("data:"):].strip()
                out.append("[DONE]" if d == "[DONE]" else json.loads(d))
    return out


async def _drain(gen):
    return [e async for e in gen]


@pytest.mark.asyncio
async def test_streamed_miss_caches_then_hit_replays():
    engine = FakeEngine()
    provider = StreamingProvider(tokens=["Hel", "lo", "!"])

    # First request: MISS -> stream + cache assembled result.
    status, sim, gen = await handle_chat_completion_streaming(_req(), engine, provider)
    assert status == "MISS"
    events = _parse(await _drain(gen))
    assert events[-1] == "[DONE]"
    assert engine.saves == 1

    saved = engine._data[FakeEngine._key(_req())]
    assert saved["choices"][0]["message"]["content"] == "Hello!"
    assert saved["choices"][0]["finish_reason"] == "stop"

    # Second identical request: HIT -> replayed from cache, provider untouched.
    status2, sim2, gen2 = await handle_chat_completion_streaming(_req(), engine, provider)
    assert status2 == "HIT"
    assert sim2 == 1.0
    events2 = _parse(await _drain(gen2))
    assert events2[-1] == "[DONE]"
    replayed = "".join(
        c["choices"][0]["delta"].get("content", "")
        for c in events2
        if c != "[DONE]"
    )
    assert replayed == "Hello!"
    assert provider.stream_calls == 1  # not called again on the hit


@pytest.mark.asyncio
async def test_interrupted_stream_is_not_cached():
    engine = FakeEngine()
    provider = StreamingProvider(tokens=["Hel", "lo", "!"], fail_after=1)

    status, sim, gen = await handle_chat_completion_streaming(_req(), engine, provider)
    assert status == "MISS"
    events = _parse(await _drain(gen))

    # Never cached, and no clean [DONE] terminator.
    assert engine.saves == 0
    assert "[DONE]" not in events
    assert any(isinstance(e, dict) and "error" in e for e in events)


@pytest.mark.asyncio
async def test_incomplete_finish_reason_is_not_cached():
    engine = FakeEngine()
    # Stream ends cleanly but with no finish_reason -> not a complete generation.
    provider = StreamingProvider(tokens=["partial"], finish=None)

    _, _, gen = await handle_chat_completion_streaming(_req(), engine, provider)
    await _drain(gen)
    assert engine.saves == 0


def test_router_maps_models_to_providers():
    assert isinstance(get_provider("gpt-4o-mini"), OpenAIProvider)
    assert isinstance(get_provider("claude-3-5-sonnet"), AnthropicProvider)
    assert isinstance(get_provider("llama3"), OllamaProvider)


@pytest.mark.asyncio
async def test_anthropic_stream_translates_to_openai_shape():
    sse = (
        'data: {"type":"content_block_delta","delta":{"type":"text_delta","text":"Hel"}}\n\n'
        'data: {"type":"content_block_delta","delta":{"type":"text_delta","text":"lo"}}\n\n'
        'data: {"type":"message_delta","delta":{"stop_reason":"end_turn"}}\n\n'
        'data: {"type":"message_stop"}\n\n'
    )

    def handler(request):
        return httpx.Response(200, text=sse)

    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    provider = AnthropicProvider(api_key="test", client=client)
    req = ChatCompletionRequest(
        model="claude-3-5-sonnet",
        messages=[{"role": "user", "content": "hi"}],
        stream=True,
    )

    chunks = [c async for c in provider.stream(req)]
    content = "".join(
        c["choices"][0]["delta"].get("content", "") for c in chunks
    )
    assert content == "Hello"
    assert chunks[-1]["choices"][0]["finish_reason"] == "stop"
    await client.aclose()


@pytest.mark.asyncio
async def test_ollama_stream_translates_to_openai_shape():
    body = (
        '{"model":"llama3","message":{"role":"assistant","content":"Hel"},"done":false}\n'
        '{"model":"llama3","message":{"role":"assistant","content":"lo"},"done":false}\n'
        '{"model":"llama3","message":{"role":"assistant","content":""},"done":true,'
        '"done_reason":"stop","prompt_eval_count":3,"eval_count":2}\n'
    )

    def handler(request):
        return httpx.Response(200, text=body)

    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    provider = OllamaProvider(client=client)
    req = ChatCompletionRequest(
        model="llama3",
        messages=[{"role": "user", "content": "hi"}],
        stream=True,
    )

    chunks = [c async for c in provider.stream(req)]
    content = "".join(c["choices"][0]["delta"].get("content", "") for c in chunks)
    assert content == "Hello"
    assert chunks[-1]["choices"][0]["finish_reason"] == "stop"
    assert chunks[-1]["usage"]["total_tokens"] == 5
    await client.aclose()
