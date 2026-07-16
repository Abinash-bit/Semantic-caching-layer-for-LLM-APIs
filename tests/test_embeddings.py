"""Tests for the EmbeddingClient — OpenAI is fully mocked (no real API calls)."""

from types import SimpleNamespace
from unittest.mock import AsyncMock

import numpy as np
import pytest

from app.embeddings import EmbeddingClient, _l2_normalize

EMBED_DIM = 1536


def _fake_openai_response(vectors: list[list[float]]) -> SimpleNamespace:
    """Build an object shaped like the OpenAI embeddings API response."""
    data = [
        SimpleNamespace(embedding=vec, index=i) for i, vec in enumerate(vectors)
    ]
    return SimpleNamespace(data=data)


def _make_client(vectors: list[list[float]]) -> EmbeddingClient:
    mock_client = SimpleNamespace(
        embeddings=SimpleNamespace(
            create=AsyncMock(return_value=_fake_openai_response(vectors))
        )
    )
    return EmbeddingClient(client=mock_client)  # type: ignore[arg-type]


@pytest.mark.asyncio
async def test_embed_returns_normalized_1536_vector():
    raw = list(np.random.default_rng(0).normal(size=EMBED_DIM).astype(float))
    client = _make_client([raw])

    vec = await client.embed("hello world")

    assert len(vec) == EMBED_DIM
    assert np.isclose(np.linalg.norm(vec), 1.0, atol=1e-6)


@pytest.mark.asyncio
async def test_embed_batch_returns_normalized_vectors_in_order():
    rng = np.random.default_rng(1)
    raws = [list(rng.normal(size=EMBED_DIM).astype(float)) for _ in range(3)]
    client = _make_client(raws)

    vecs = await client.embed_batch(["a", "b", "c"])

    assert len(vecs) == 3
    for vec in vecs:
        assert len(vec) == EMBED_DIM
        assert np.isclose(np.linalg.norm(vec), 1.0, atol=1e-6)


@pytest.mark.asyncio
async def test_embed_batch_empty_input_makes_no_api_call():
    create = AsyncMock()
    client = EmbeddingClient(
        client=SimpleNamespace(embeddings=SimpleNamespace(create=create))  # type: ignore[arg-type]
    )

    result = await client.embed_batch([])

    assert result == []
    create.assert_not_awaited()


def test_l2_normalize_zero_vector_is_safe():
    assert _l2_normalize([0.0, 0.0, 0.0]) == [0.0, 0.0, 0.0]
