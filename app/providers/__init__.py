"""Provider registry + router.

``get_provider`` selects the backend from the request's model name, using the
same mapping as ``provider_from_model``. Instances are cached so we reuse a
single httpx connection pool per provider.

Day 4 wires OpenAI only; Anthropic and Ollama arrive on Day 5 behind this same
interface. The partition tag already encodes provider+model, so cached entries
never cross provider boundaries regardless of routing.
"""

from __future__ import annotations

from app.models import provider_from_model
from app.providers.anthropic import AnthropicProvider
from app.providers.base import Provider, ProviderError
from app.providers.ollama import OllamaProvider
from app.providers.openai import OpenAIProvider

_INSTANCES: dict[str, Provider] = {}


def get_provider(model: str) -> Provider:
    """Return a cached Provider for the given model name.

    Routing (see ``provider_from_model``): ``gpt-*``/``o*`` -> OpenAI,
    ``claude-*`` -> Anthropic, everything else -> Ollama. The partition tag
    encodes provider+model, so cached entries never cross provider boundaries.
    """
    name = provider_from_model(model)
    if name not in _INSTANCES:
        _INSTANCES[name] = _build_provider(name)
    return _INSTANCES[name]


def _build_provider(name: str) -> Provider:
    if name == "openai":
        return OpenAIProvider()
    if name == "anthropic":
        return AnthropicProvider()
    if name == "ollama":
        return OllamaProvider()
    raise ProviderError(501, f"provider '{name}' is not implemented")


async def close_all() -> None:
    """Close all cached provider clients (called on app shutdown)."""
    for provider in _INSTANCES.values():
        await provider.aclose()
    _INSTANCES.clear()


__all__ = [
    "Provider",
    "ProviderError",
    "OpenAIProvider",
    "AnthropicProvider",
    "OllamaProvider",
    "get_provider",
    "close_all",
]
