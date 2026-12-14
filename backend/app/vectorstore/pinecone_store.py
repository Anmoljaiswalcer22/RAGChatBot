"""Pinecone vector store (API INTEGRATION POINT #8).

Why Pinecone on Render:
  - vectors live in Pinecone's cloud, not in the server's 512 MB of RAM
  - uploads survive restarts and redeploys (a local FAISS file is wiped)
  - with Pinecone's hosted embeddings, no embedding model runs on the server at all

Vector IDs are "<type>|<url-encoded source name>#<chunk number>", e.g. "pdf|notes.pdf#3".
That makes re-uploads idempotent (old chunks of the same file are replaced) and lets us
list sources without a separate database.
"""
from __future__ import annotations

import threading
from collections import Counter
from urllib.parse import quote, unquote

from langchain_core.documents import Document

from app.core.config import get_settings
from app.core.embeddings import get_embeddings, get_pinecone_client
from app.core.logging import get_logger
from app.vectorstore.common import source_name

log = get_logger("pinecone")

UPSERT_BATCH = 96


def _source_key(meta: dict) -> str:
    return f"{meta.get('source_type', 'text')}|{quote(source_name(meta), safe='')}"


def _clean_metadata(meta: dict, text: str) -> dict:
    """Pinecone metadata must be str/number/bool/list[str] and can't be null."""
    out = {k: v for k, v in meta.items()
           if v is not None and isinstance(v, (str, int, float, bool)) and k != "score"}
    out["text"] = text
    return out


class PineconeStore:
    def __init__(self, client=None, embeddings=None) -> None:
        self._client = client          # injectable for tests
        self._embeddings = embeddings
        self._index = None
        self._lock = threading.Lock()

    # ------------------------------------------------------------ setup --
    @property
    def ns(self) -> str:
        return get_settings().pinecone_namespace

    @property
    def embeddings(self):
        if self._embeddings is None:
            self._embeddings = get_embeddings()
        return self._embeddings

    def index(self):
        """Connects to the index, creating it on first use."""
        if self._index is not None:
            return self._index
        with self._lock:
            if self._index is not None:
                return self._index
            s = get_settings()
            pc = self._client or get_pinecone_client()
            dim = (s.pinecone_embed_dimension if s.resolved_embedding_provider == "pinecone"
                   else len(self.embeddings.embed_query("dimension probe")))
            if not pc.has_index(s.pinecone_index):
                from pinecone import ServerlessSpec

                log.info("Creating Pinecone index '%s' (%d dims)", s.pinecone_index, dim)
                pc.create_index(name=s.pinecone_index, dimension=dim, metric="cosine",
                                spec=ServerlessSpec(cloud=s.pinecone_cloud, region=s.pinecone_region))
            else:
                existing = pc.describe_index(s.pinecone_index).dimension
                if existing and existing != dim:
                    raise RuntimeError(
                        f"Pinecone index '{s.pinecone_index}' has {existing} dimensions but the embedding "
                        f"model makes {dim}. Use another PINECONE_INDEX name or delete the old index.")
            self._index = pc.Index(name=s.pinecone_index)
            return self._index

    def load(self) -> None:  # same interface as the FAISS store
        self.index()

    # ----------------------------------------------------------- writes --
    def _ids_with_prefix(self, prefix: str) -> list[str]:
        ids: list[str] = []
        for page in self.index().list(prefix=prefix, namespace=self.ns):
            items = getattr(page, "vectors", page) or []
            ids.extend(getattr(v, "id", v) for v in items)
        return ids

    def add_documents(self, chunks: list[Document]) -> int:
        if not chunks:
            return 0
        idx = self.index()

        # Replace earlier versions of the same sources, so re-uploads don't duplicate.
        for key in {_source_key(c.metadata) for c in chunks}:
            old = self._ids_with_prefix(f"{key}#")
            for i in range(0, len(old), 1000):
                idx.delete(ids=old[i:i + 1000], namespace=self.ns)

        counters: Counter = Counter()
        for i in range(0, len(chunks), UPSERT_BATCH):
            batch = chunks[i:i + UPSERT_BATCH]
            vectors = self.embeddings.embed_documents([c.page_content for c in batch])
            records = []
            for chunk, values in zip(batch, vectors):
                key = _source_key(chunk.metadata)
                records.append({"id": f"{key}#{counters[key]}", "values": values,
                                "metadata": _clean_metadata(chunk.metadata, chunk.page_content)})
                counters[key] += 1
            idx.upsert(vectors=records, namespace=self.ns, show_progress=False)
        log.info("Upserted %d chunks to Pinecone", len(chunks))
        return len(chunks)

    def reset(self) -> None:
        try:
            self.index().delete(delete_all=True, namespace=self.ns)
        except Exception as exc:  # deleting an empty namespace returns 404
            log.info("Nothing to clear (%s)", type(exc).__name__)

    # ------------------------------------------------------------ reads --
    def search(self, query: str, k: int | None = None) -> list[Document]:
        k = k or get_settings().retrieval_k
        res = self.index().query(vector=self.embeddings.embed_query(query), top_k=k,
                                 include_metadata=True, namespace=self.ns)
        docs = []
        for m in res.matches:
            meta = dict(m.metadata or {})
            text = meta.pop("text", "")
            meta["score"] = round(float(m.score), 4)  # cosine similarity: higher = closer
            docs.append(Document(page_content=text, metadata=meta))
        return docs

    def count(self) -> int:
        try:
            stats = self.index().describe_index_stats()
        except Exception:
            return 0
        summary = (stats.namespaces or {}).get(self.ns)
        return int(getattr(summary, "vector_count", 0) or 0) if summary else 0

    def sources(self) -> list[dict]:
        counter: Counter = Counter()
        for vid in self._ids_with_prefix(""):
            key = vid.rsplit("#", 1)[0]
            counter[key] += 1
        out = []
        for key, n in counter.most_common():
            stype, _, name = key.partition("|")
            out.append({"name": unquote(name), "type": stype, "chunks": n})
        return out

    def is_empty(self) -> bool:
        return self.count() == 0