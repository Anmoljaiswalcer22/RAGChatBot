"""Embedding factory.

Providers (EMBEDDING_PROVIDER):
  - "auto"      -> "pinecone" when PINECONE_API_KEY is set, otherwise "fastembed"
  - "pinecone"  -> Pinecone's hosted model (multilingual-e5-large). Nothing runs on our server,
                  so this is the low-memory choice for Render's free plan.
  - "fastembed" -> local ONNX model on CPU, no API key (good for offline development)
  - "openai"    -> OpenAI embeddings

An index built with one embedding model cannot be searched with another: after switching,
rebuild it (python -m scripts.ingest --reset).
"""
from __future__ import annotations

import time
from functools import lru_cache

from langchain_core.embeddings import Embeddings

from app.core.config import get_settings


class PineconeHostedEmbeddings(Embeddings):
    """API INTEGRATION POINT #8: embeddings computed by Pinecone's Inference API."""

    MAX_BATCH = 96  # Pinecone's per-request limit for multilingual-e5-large

    def __init__(self, client, model: str):
        self.client = client
        self.model = model

    def _embed(self, texts: list[str], input_type: str) -> list[list[float]]:
        vectors: list[list[float]] = []
        for i in range(0, len(texts), self.MAX_BATCH):
            batch = texts[i:i + self.MAX_BATCH]
            for attempt in range(4):  # back off on rate limits (free plan: 250K tokens/minute)
                try:
                    result = self.client.inference.embed(
                        model=self.model, inputs=batch,
                        parameters={"input_type": input_type, "truncate": "END"},
                    )
                    break
                except Exception as exc:
                    if "429" not in str(exc) or attempt == 3:
                        raise
                    time.sleep(2 ** attempt * 2)
            vectors.extend(list(item.values) for item in result.data)
        return vectors

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return self._embed(texts, "passage")

    def embed_query(self, text: str) -> list[float]:
        return self._embed([text], "query")[0]


@lru_cache
def get_pinecone_client():
    from pinecone import Pinecone

    s = get_settings()
    if not s.pinecone_api_key:
        raise RuntimeError("PINECONE_API_KEY is not set.")
    return Pinecone(api_key=s.pinecone_api_key)


@lru_cache
def get_embeddings() -> Embeddings:
    s = get_settings()
    provider = s.resolved_embedding_provider.lower()

    if provider == "pinecone":
        return PineconeHostedEmbeddings(get_pinecone_client(), s.pinecone_embed_model)

    if provider == "fastembed":
        from langchain_community.embeddings import FastEmbedEmbeddings

        return FastEmbedEmbeddings(
            model_name=s.fastembed_model,
            cache_dir=str(s.fastembed_cache_dir),
            batch_size=s.embed_batch_size,   # small batches = low peak memory
            threads=s.embed_threads,         # fewer threads = smaller ONNX memory pools
        )

    if provider == "openai":
        from langchain_openai import OpenAIEmbeddings

        return OpenAIEmbeddings(api_key=s.openai_api_key, model=s.openai_embedding_model,
                                chunk_size=max(s.embed_batch_size, 64))

    raise ValueError(f"Unknown EMBEDDING_PROVIDER '{s.embedding_provider}'.")