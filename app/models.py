"""Request/response schemas and the normalized internal representation.

The public contract mirrors OpenAI's Chat Completions **request** so any client
can point at us unchanged. Internally we also derive a small normalized view
(provider, system prompt, user prompt text) that the cache engine uses to build
partition tags and embeddings.

Prompt-extraction rule (documented once, relied on everywhere):
  * System prompt = the concatenation, in order, of the ``content`` of every
    message with ``role == "system"`` (joined by newlines). Used only for the
    partition tag, never embedded.
  * User prompt   = the concatenation, in order, of the ``content`` of every
    message with ``role == "user"`` (joined by newlines). This is the text we
    embed for similarity search. Assistant/tool turns are intentionally ignored
    so that follow-up phrasing doesn't dilute the semantic signal.
  * A ``content`` that is a list of parts (multimodal) contributes only its
    ``text`` parts, joined by spaces.
"""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, ConfigDict


def provider_from_model(model: str) -> str:
    """Map a model name to its provider.

    ``gpt-*`` / ``o1*``/``o3*`` -> openai, ``claude-*`` -> anthropic, else ollama.
    This is the minimal routing needed to build a stable partition tag today;
    Day 5 formalizes real provider dispatch behind the same rule.
    """
    name = (model or "").strip().lower()
    if name.startswith(("gpt-", "gpt", "o1", "o3", "o4", "text-embedding")):
        return "openai"
    if name.startswith("claude"):
        return "anthropic"
    return "ollama"


def _content_to_text(content: Any) -> str:
    """Flatten a message ``content`` (string or multimodal parts) to plain text."""
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for part in content:
            if isinstance(part, str):
                parts.append(part)
            elif isinstance(part, dict) and part.get("type") == "text":
                parts.append(str(part.get("text", "")))
        return " ".join(p for p in parts if p)
    return str(content)


class ChatMessage(BaseModel):
    """A single chat message. Extra fields (name, tool_calls, ...) pass through."""

    model_config = ConfigDict(extra="allow")

    role: str
    content: Any = None


class ChatCompletionRequest(BaseModel):
    """OpenAI-shaped chat completion request. Unknown fields pass through."""

    model_config = ConfigDict(extra="allow")

    model: str
    messages: list[ChatMessage]
    temperature: float | None = None
    max_tokens: int | None = None
    stream: bool = False

    @property
    def provider(self) -> str:
        return provider_from_model(self.model)

    def system_prompt(self) -> str | None:
        return extract_system_prompt(self.messages)

    def user_prompt(self) -> str:
        return extract_user_prompt(self.messages)


class CacheResult(BaseModel):
    """Result of a successful cache lookup."""

    response: dict[str, Any]
    similarity: float
    entry_id: str
    hit_count: int | None = None


def extract_system_prompt(messages: list[ChatMessage]) -> str | None:
    """Concatenate all system-role message contents (see module docstring)."""
    systems = [
        _content_to_text(m.content) for m in messages if m.role == "system"
    ]
    joined = "\n".join(s for s in systems if s)
    return joined or None


def extract_user_prompt(messages: list[ChatMessage]) -> str:
    """Concatenate all user-role message contents (see module docstring)."""
    users = [_content_to_text(m.content) for m in messages if m.role == "user"]
    return "\n".join(u for u in users if u)
