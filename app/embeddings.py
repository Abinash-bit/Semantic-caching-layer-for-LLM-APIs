"""Async embedding client.

Wraps the OpenAI embeddings API and returns L2-normalized vectors so that
cosine similarity between two vectors equals their dot product. This lets the
vector store use a plain inner-product / cosine metric interchangeably.
"""

from __future__ import annotations

import numpy as np
from openai import AsyncOpenAI

from app.config import settings


def _l2_normalize(vector: list[float]) -> list[float]:
    """Return the L2-normalized copy of ``vector``.

    A zero vector is returned unchanged to avoid division by zero.
    """
    arr = np.asarray(vector, dtype=np.float32)
    norm = np.linalg.norm(arr)
    if norm == 0:
        return arr.tolist()
    return (arr / norm).tolist()


class EmbeddingClient:
    """Produces normalized embedding vectors using OpenAI."""

    def __init__(
        self,
        api_key: str | None = None,
        model: str | None = None,
        client: AsyncOpenAI | None = None,
    ) -> None:
        self.model = model or settings.embedding_model
        # Allow dependency injection of a client (used for testing / mocking).
        self._client = client or AsyncOpenAI(
            api_key=api_key or settings.openai_api_key
        )

    async def embed(self, text: str) -> list[float]:
        """Embed a single string and return an L2-normalized vector."""
        response = await self._client.embeddings.create(
            model=self.model,
            input=text,
        )
        return _l2_normalize(response.data[0].embedding)

    async def embed_batch(self, texts: list[str]) -> list[list[float]]:
        """Embed multiple strings in one API call; each vector is normalized.

        Order of returned vectors matches the input order.
        """
        if not texts:
            return []
        response = await self._client.embeddings.create(
            model=self.model,
            input=texts,
        )
        # OpenAI guarantees results are returned in input order via .index,
        # but we sort defensively to be safe.
        ordered = sorted(response.data, key=lambda item: item.index)
        return [_l2_normalize(item.embedding) for item in ordered]
