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
