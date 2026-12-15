"""Ingestion pipeline: loaders → chunking → FAISS (with fake embeddings, offline)."""
import pytest
from langchain_core.embeddings import DeterministicFakeEmbedding

from app.core import config
from app.ingestion import loaders, pipeline
from app.vectorstore import store


@pytest.fixture
def fresh_store(tmp_path, monkeypatch):
    monkeypatch.setenv("DATA_DIR", str(tmp_path))
    monkeypatch.setenv("CHUNK_SIZE", "200")
    monkeypatch.setenv("CHUNK_OVERLAP", "20")
    config.get_settings.cache_clear()
    monkeypatch.setattr(store, "get_embeddings", lambda: DeterministicFakeEmbedding(size=32))
    mgr = store.VectorStoreManager()
    monkeypatch.setattr(pipeline, "vector_store", mgr)
    yield mgr, tmp_path
    config.get_settings.cache_clear()


def test_text_file_is_chunked_indexed_and_persisted(fresh_store):
    mgr, tmp = fresh_store
    f = tmp / "notes.md"
    f.write_text("Self-RAG grades its own answers. " * 40)
    added = pipeline.ingest_file(f)
    assert added > 1 and mgr.count() == added
    assert (tmp / "index" / "index.faiss").exists()

    reloaded = store.VectorStoreManager()
    reloaded.load()
    assert reloaded.count() == added
    hits = reloaded.search("Self-RAG", k=2)
    assert len(hits) == 2 and "score" in hits[0].metadata
    assert reloaded.sources() == [{"name": "notes.md", "type": "text", "chunks": added}]


def test_pdf_loader_keeps_page_numbers(tmp_path):
    canvas = pytest.importorskip("reportlab.pdfgen.canvas")
    pdf = tmp_path / "paper.pdf"
    c = canvas.Canvas(str(pdf))
    c.drawString(72, 720, "Page one about retrieval."); c.showPage()
    c.drawString(72, 720, "Page two about generation."); c.showPage()
    c.save()
    docs = loaders.load_pdf(pdf)
    assert [d.metadata["page"] for d in docs] == [1, 2]
    assert "generation" in docs[1].page_content


def test_youtube_url_parsing():
    vid = "dQw4w9WgXcQ"
    for url in [f"https://www.youtube.com/watch?v={vid}&t=10s", f"https://youtu.be/{vid}",
                f"https://www.youtube.com/shorts/{vid}", vid]:
        assert loaders.extract_video_id(url) == vid
    with pytest.raises(loaders.IngestionError):
        loaders.extract_video_id("https://example.com")


def test_youtube_windows_carry_timestamps(monkeypatch):
    segs = [{"text": f"line {i}", "start": i * 20.0} for i in range(8)]  # 0..140s
    monkeypatch.setattr(loaders, "_fetch_transcript", lambda vid, langs: segs)
    docs = loaders.load_youtube("https://youtu.be/dQw4w9WgXcQ")
    assert len(docs) >= 2
    assert docs[0].metadata["start"] == 0 and "&t=0s" in docs[0].metadata["source"]


def test_unsupported_file_rejected(tmp_path):
    f = tmp_path / "x.docx"; f.write_text("hi")
    with pytest.raises(loaders.IngestionError):
        loaders.load_file(f)


def test_env_placeholders_count_as_missing(monkeypatch):
    monkeypatch.setenv("GROQ_API_KEY", "paste_your_groq_api_key_here")
    monkeypatch.setenv("TAVILY_API_KEY", "tvly-real")
    s = config.Settings(_env_file=None)
    assert s.groq_api_key == "" and s.tavily_api_key == "tvly-real"


def test_saved_youtube_transcript_roundtrip(tmp_path, monkeypatch):
    segs = [{"text": f"line {i}", "start": i * 20.0} for i in range(8)]
    monkeypatch.setattr(loaders, "_fetch_transcript", lambda vid, langs: segs)
    saved = loaders.save_youtube_transcript("https://youtu.be/dQw4w9WgXcQ", tmp_path)
    assert saved.name == "youtube_dQw4w9WgXcQ.json"
    docs = loaders.load_file(saved)
    assert docs[0].metadata["source_type"] == "youtube" and "&t=0s" in docs[0].metadata["source"]


def test_ip_block_error_explains_the_workaround(monkeypatch):
    class IpBlocked(Exception):
        pass

    def boom(vid, langs):
        raise IpBlocked()
    monkeypatch.setattr(loaders, "_fetch_transcript", boom)
    with pytest.raises(loaders.IngestionError, match="--save-youtube"):
        loaders.load_youtube("https://youtu.be/dQw4w9WgXcQ")


def test_random_json_is_rejected(tmp_path):
    f = tmp_path / "x.json"; f.write_text('{"a": 1}')
    with pytest.raises(loaders.IngestionError):
        loaders.load_file(f)


# ---------------------------------------------------------------- Supadata fallback --
class _Resp:
    def __init__(self, status, data):
        self.status_code, self._data = status, data

    def json(self):
        return self._data

    def raise_for_status(self):
        if self.status_code >= 400:
            raise RuntimeError(self.status_code)


class IpBlocked(Exception):
    pass


@pytest.fixture
def blocked_youtube(monkeypatch):
    def boom(vid, langs):
        raise IpBlocked()
    monkeypatch.setattr(loaders, "_fetch_transcript", boom)
    config.get_settings.cache_clear()
    yield
    config.get_settings.cache_clear()


def test_blocked_youtube_falls_back_to_supadata(blocked_youtube, monkeypatch):
    monkeypatch.setenv("SUPADATA_API_KEY", "sd_test")
    seen = {}

    def fake_get(url, params=None, headers=None, timeout=None):
        seen["headers"], seen["params"] = headers, params
        return _Resp(200, {"lang": "en", "content": [{"text": "hello", "offset": 0, "duration": 1000},
                                                     {"text": "world", "offset": 75000, "duration": 1000},
                                                     {"text": "again", "offset": 80000, "duration": 1000}]})
    import httpx
    monkeypatch.setattr(httpx, "get", fake_get)
    docs = loaders.load_youtube("https://youtu.be/dQw4w9WgXcQ")
    assert seen["headers"]["x-api-key"] == "sd_test" and seen["params"]["mode"] == "native"
    assert docs[0].metadata["source_type"] == "youtube"
    assert [d.metadata["start"] for d in docs] == [0, 80]  # offsets converted from ms to seconds


def test_supadata_async_job_is_polled(blocked_youtube, monkeypatch):
    monkeypatch.setenv("SUPADATA_API_KEY", "sd_test")
    import time

    import httpx
    monkeypatch.setattr(time, "sleep", lambda s: None)
    calls = iter([_Resp(202, {"jobId": "j1"}), _Resp(200, {"status": "active"}),
                  _Resp(200, {"status": "completed", "content": [{"text": "done", "offset": 0}]})])
    monkeypatch.setattr(httpx, "get", lambda *a, **k: next(calls))
    docs = loaders.load_youtube("dQw4w9WgXcQ")
    assert docs[0].page_content == "done"


def test_supadata_bad_key_message(blocked_youtube, monkeypatch):
    monkeypatch.setenv("SUPADATA_API_KEY", "sd_wrong")
    import httpx
    monkeypatch.setattr(httpx, "get", lambda *a, **k: _Resp(401, {}))
    with pytest.raises(loaders.IngestionError, match="SUPADATA_API_KEY is invalid"):
        loaders.load_youtube("dQw4w9WgXcQ")


def test_blocked_without_key_suggests_supadata(blocked_youtube, monkeypatch):
    monkeypatch.delenv("SUPADATA_API_KEY", raising=False)
    monkeypatch.setattr(config.Settings, "model_config", {**config.Settings.model_config, "env_file": None})
    with pytest.raises(loaders.IngestionError, match="SUPADATA_API_KEY"):
        loaders.load_youtube("dQw4w9WgXcQ")
