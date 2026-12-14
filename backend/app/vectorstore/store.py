"""Vector store: Pinecone (cloud) or FAISS (local file).

`vector_store` picks the backend from settings on first use:
  - PINECONE_API_KEY set (or VECTOR_STORE=pinecone) -> PineconeStore (see pinecone_store.py)
  - otherwise -> VectorStoreManager, a FAISS index saved in data/index

Both expose the same methods: add_documents, search, sources, count, is_empty, reset, load.
"""
from __future__ import annotations

import gc
import threading
from collections import Counter

from langchain_core.documents import Document

from app.core.config import get_settings
from app.core.embeddings import get_embeddings
from app.core.logging import get_logger
from app.vectorstore.common import source_name

log = get_logger("vectorstore")


def _faiss():
    from langchain_community.vectorstores import FAISS  # imported only when FAISS is used

    return FAISS


class VectorStoreManager:
    """Local FAISS index, persisted to data/index. A lock guards writes."""

    def __init__(self) -> None:
        self._store = None
        self._lock = threading.Lock()
        self._loaded = False

    # -------------------------------------------------------------- io --
    def _index_file_exists(self) -> bool:
        return (get_settings().index_dir / "index.faiss").exists()

    def load(self) -> None:
        if self._loaded:
            return
        with self._lock:
            if self._loaded:
                return
            if self._index_file_exists():
                self._store = _faiss().load_local(
                    str(get_settings().index_dir),
                    get_embeddings(),
                    # The index is written only by this app, so loading its pickle is safe.
                    allow_dangerous_deserialization=True,
                )
                log.info("Loaded FAISS index with %d chunks", self.count())
            self._loaded = True

    def _save(self) -> None:
        idx = get_settings().index_dir
        idx.mkdir(parents=True, exist_ok=True)
        assert self._store is not None
        self._store.save_local(str(idx))

    # ---------------------------------------------------------- writes --
    def add_documents(self, chunks: list[Document]) -> int:
        """Embeds and stores chunks a few at a time, so a big PDF never needs much memory at once."""
        if not chunks:
            return 0
        self.load()
        step = max(1, get_settings().index_batch_size)
        with self._lock:
            for i in range(0, len(chunks), step):
                batch = chunks[i:i + step]
                if self._store is None:
                    self._store = _faiss().from_documents(batch, get_embeddings())
                else:
                    self._store.add_documents(batch)
                gc.collect()  # release each batch's temporary arrays before the next one
            self._save()
        log.info("Indexed %d chunks (total %d)", len(chunks), self.count())
        return len(chunks)

    def reset(self) -> None:
        with self._lock:
            self._store = None
            idx = get_settings().index_dir
            for f in ("index.faiss", "index.pkl"):
                (idx / f).unlink(missing_ok=True)
            self._loaded = True

    # ----------------------------------------------------------- reads --
    def search(self, query: str, k: int | None = None) -> list[Document]:
        self.load()
        if self._store is None:
            return []
        k = k or get_settings().retrieval_k
        results = self._store.similarity_search_with_score(query, k=k)
        docs = []
        for doc, score in results:
            doc.metadata["score"] = round(float(score), 4)  # L2 distance: lower = closer
            docs.append(doc)
        return docs

    def count(self) -> int:
        return 0 if self._store is None else self._store.index.ntotal

    def sources(self) -> list[dict]:
        self.load()
        if self._store is None:
            return []
        counter: Counter = Counter()
        types: dict[str, str] = {}
        for doc in self._store.docstore._dict.values():  # noqa: SLF001
            key = source_name(doc.metadata)
            counter[key] += 1
            types[key] = doc.metadata.get("source_type", "text")
        return [{"name": k, "type": types[k], "chunks": v} for k, v in counter.most_common()]

    def is_empty(self) -> bool:
        self.load()
        return self.count() == 0


class _LazyStore:
    """Builds the configured backend the first time it is used.

    The sources list is cached: decide_retrieval needs it on every question, and listing
    every vector ID in Pinecone each time would be slow. Writes refresh the cache.
    """

    SOURCES_TTL = 300  # seconds

    def __init__(self) -> None:
        self._backend = None
        self._sources_cache: tuple[float, list[dict]] | None = None

    def _get(self):
        if self._backend is None:
            if get_settings().use_pinecone:
                from app.vectorstore.pinecone_store import PineconeStore

                self._backend = PineconeStore()
                log.info("Vector store: Pinecone (index '%s')", get_settings().pinecone_index)
            else:
                self._backend = VectorStoreManager()
                log.info("Vector store: local FAISS")
        return self._backend

    @property
    def kind(self) -> str:
        return "pinecone" if get_settings().use_pinecone else "faiss"

    def sources(self) -> list[dict]:
        import time

        now = time.time()
        if self._sources_cache is None or now - self._sources_cache[0] > self.SOURCES_TTL:
            self._sources_cache = (now, self._get().sources())
        return self._sources_cache[1]

    def add_documents(self, chunks: list[Document]) -> int:
        try:
            return self._get().add_documents(chunks)
        finally:
            self._sources_cache = None

    def reset(self) -> None:
        try:
            self._get().reset()
        finally:
            self._sources_cache = None

    def __getattr__(self, name):
        return getattr(self._get(), name)


vector_store = _LazyStore()