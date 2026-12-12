"""Embedding factory.

Default is FastEmbed (ONNX, runs on CPU, no API key, ~130 MB model download
on first use). Switch to OpenAI embeddings with EMBEDDING_PROVIDER=openai.
Note: an index built with one embedding model cannot be searched with another;
delete data/index after switching.
"""
from functools import lru_cache

from langchain_core.embeddings import Embeddings

from app.core.config import get_settings


@lru_cache
def get_embeddings() -> Embeddings:
    s = get_settings()
    provider = s.embedding_provider.lower()

    if provider == "fastembed":
        from langchain_community.embeddings import FastEmbedEmbeddings

        return FastEmbedEmbeddings(model_name=s.fastembed_model, cache_dir=str(s.fastembed_cache_dir))

    if provider == "openai":
        from langchain_openai import OpenAIEmbeddings

        return OpenAIEmbeddings(api_key=s.openai_api_key, model=s.openai_embedding_model)

    raise ValueError(f"Unknown EMBEDDING_PROVIDER '{s.embedding_provider}'.")
