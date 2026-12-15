"""PineconeStore against an in-memory fake of the Pinecone client (no network, no key)."""
import math
from types import SimpleNamespace

import pytest
from langchain_core.documents import Document
from langchain_core.embeddings import DeterministicFakeEmbedding

from app.core import config
from app.core.embeddings import PineconeHostedEmbeddings
from app.vectorstore.pinecone_store import PineconeStore


class FakeIndex:
    def __init__(self):
        self.ns: dict[str, dict] = {}

    def upsert(self, vectors, namespace="", **kw):
        for v in vectors:
            self.ns.setdefault(namespace, {})[v["id"]] = v

    def delete(self, ids=None, delete_all=False, namespace="", **kw):
        if delete_all:
            if namespace not in self.ns:
                raise RuntimeError("404 namespace not found")
            self.ns.pop(namespace)
            return
        for i in ids or []:
            self.ns.get(namespace, {}).pop(i, None)

    def list(self, prefix="", namespace="", **kw):
        ids = sorted(i for i in self.ns.get(namespace, {}) if i.startswith(prefix or ""))
        for i in range(0, len(ids), 3):  # paginate like the real API
            yield SimpleNamespace(vectors=[SimpleNamespace(id=x) for x in ids[i:i + 3]])

    def query(self, vector, top_k, include_metadata, namespace="", **kw):
        def cos(a, b):
            return sum(x * y for x, y in zip(a, b)) / (math.sqrt(sum(x * x for x in a)) * math.sqrt(sum(y * y for y in b)))
        scored = sorted(self.ns.get(namespace, {}).values(), key=lambda v: -cos(vector, v["values"]))[:top_k]
        return SimpleNamespace(matches=[SimpleNamespace(id=v["id"], score=cos(vector, v["values"]),
                                                        metadata=dict(v["metadata"])) for v in scored])

    def describe_index_stats(self):
        return SimpleNamespace(namespaces={k: SimpleNamespace(vector_count=len(v)) for k, v in self.ns.items()})


class FakeClient:
    def __init__(self):
        self.created = None
        self.idx = FakeIndex()

    def has_index(self, name):
        return self.created is not None

    def create_index(self, name, dimension, metric, spec):
        self.created = dict(name=name, dimension=dimension, metric=metric)

    def describe_index(self, name):
        return SimpleNamespace(dimension=self.created["dimension"])

    def Index(self, name):
        return self.idx


@pytest.fixture
def store(monkeypatch):
    monkeypatch.setenv("PINECONE_API_KEY", "pc_test")
    monkeypatch.setenv("EMBEDDING_PROVIDER", "fastembed")  # so the dimension comes from the fake embeddings
    config.get_settings.cache_clear()
    client = FakeClient()
    yield PineconeStore(client=client, embeddings=DeterministicFakeEmbedding(size=16)), client
    config.get_settings.cache_clear()


def chunks(name, n, stype="pdf"):
    return [Document(page_content=f"{name} chunk {i} about self-rag",
                     metadata={"source_type": stype, "source": name, "title": name, "page": i + 1, "extra": None})
            for i in range(n)]


def test_creates_index_upserts_and_searches(store):
    s, client = store
    assert s.add_documents(chunks("notes v2.pdf", 4)) == 4
    assert client.created == {"name": "ragnarok", "dimension": 16, "metric": "cosine"}
    assert s.count() == 4 and not s.is_empty()
    hits = s.search("notes v2.pdf chunk 1 about self-rag", k=2)
    assert len(hits) == 2
    assert hits[0].page_content.startswith("notes v2.pdf") and hits[0].metadata["page"] >= 1
    assert "text" not in hits[0].metadata and "score" in hits[0].metadata
    assert "extra" not in client.idx.ns["default"]["pdf|notes%20v2.pdf#0"]["metadata"]  # nulls dropped


def test_reupload_replaces_instead_of_duplicating(store):
    s, _ = store
    s.add_documents(chunks("a.pdf", 5))
    s.add_documents(chunks("a.pdf", 2))     # new, shorter version of the same file
    s.add_documents(chunks("b.md", 3, "text"))
    assert s.count() == 5
    assert s.sources() == [{"name": "b.md", "type": "text", "chunks": 3},
                           {"name": "a.pdf", "type": "pdf", "chunks": 2}]


def test_youtube_sources_group_by_video(store):
    s, _ = store
    docs = [Document(page_content=f"part {i}", metadata={"source_type": "youtube", "title": "YT",
                                                         "source": f"https://www.youtube.com/watch?v=abc&t={i * 60}s"})
            for i in range(3)]
    s.add_documents(docs)
    assert s.sources() == [{"name": "https://www.youtube.com/watch?v=abc", "type": "youtube", "chunks": 3}]


def test_reset_is_safe_when_empty(store):
    s, _ = store
    s.reset()  # 404 from the API must not crash
    s.add_documents(chunks("a.pdf", 2))
    s.reset()
    assert s.count() == 0


def test_pinecone_is_chosen_automatically_when_key_set(monkeypatch):
    monkeypatch.setenv("PINECONE_API_KEY", "pc_test")
    s = config.Settings(_env_file=None)
    assert s.use_pinecone and s.resolved_embedding_provider == "pinecone"
    monkeypatch.delenv("PINECONE_API_KEY")
    s = config.Settings(_env_file=None)
    assert not s.use_pinecone and s.resolved_embedding_provider == "fastembed"


def test_hosted_embeddings_batch_and_input_types():
    calls = []

    class Inference:
        def embed(self, model, inputs, parameters):
            calls.append((len(inputs), parameters["input_type"]))
            return SimpleNamespace(data=[SimpleNamespace(values=[0.1, 0.2]) for _ in inputs])

    emb = PineconeHostedEmbeddings(SimpleNamespace(inference=Inference()), "multilingual-e5-large")
    assert len(emb.embed_documents(["x"] * 200)) == 200
    assert emb.embed_query("q") == [0.1, 0.2]
    assert calls == [(96, "passage"), (96, "passage"), (8, "passage"), (1, "query")]
