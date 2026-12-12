"""Data-ingestion pipeline: load → chunk → embed → store."""
from __future__ import annotations

from pathlib import Path

from langchain_core.documents import Document

from app.core.config import get_settings
from app.core.logging import get_logger
from app.ingestion.chunking import chunk_documents
from app.ingestion.loaders import SUPPORTED_EXTENSIONS, load_file, load_youtube
from app.vectorstore.store import vector_store

log = get_logger("ingestion")


def ingest_documents(docs: list[Document]) -> int:
    return vector_store.add_documents(chunk_documents(docs))


def ingest_file(path: str | Path, display_name: str | None = None) -> int:
    return ingest_documents(load_file(path, display_name))


def ingest_youtube(url: str) -> int:
    return ingest_documents(load_youtube(url))


def ingest_directory(directory: str | Path | None = None) -> int:
    directory = Path(directory or get_settings().docs_dir)
    total = 0
    for f in sorted(directory.rglob("*")):
        if f.is_file() and f.suffix.lower() in SUPPORTED_EXTENSIONS:
            try:
                total += ingest_file(f)
            except Exception as exc:  # one bad file shouldn't stop the rest
                log.warning("Skipped %s: %s", f.name, exc)
    return total


def seed_if_empty() -> None:
    """Called on startup: builds the index from data/docs if there isn't one."""
    if vector_store.is_empty():
        n = ingest_directory()
        log.info("Seeded index from data/docs with %d chunks", n)
