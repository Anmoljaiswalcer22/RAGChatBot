"""FastAPI entry point.

Run locally:   uvicorn app.main:app --reload   (from the backend/ folder)
"""
import asyncio
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

from app.api import chat, ingest
from app.core.config import get_settings
from app.core.logging import get_logger, setup_logging
from app.tools.web_search import web_search_available
from app.vectorstore.store import vector_store

setup_logging()
log = get_logger("main")
FRONTEND_DIR = Path(__file__).resolve().parents[2] / "frontend"


@asynccontextmanager
async def lifespan(_: FastAPI):
    s = get_settings()
    s.docs_dir.mkdir(parents=True, exist_ok=True)
    s.index_dir.mkdir(parents=True, exist_ok=True)
    if s.seed_on_startup:
        from app.ingestion.pipeline import seed_if_empty

        def _seed():
            try:
                seed_if_empty()
            except Exception:  # e.g. a wrong PINECONE_API_KEY: log it, keep serving
                log.exception("Seeding the knowledge base failed")

        # Runs in the background so the server starts answering health checks immediately.
        asyncio.get_running_loop().run_in_executor(None, _seed)
    yield


app = FastAPI(title="RAGnarok API", version="1.0.0", lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=get_settings().cors_origin_list,
    allow_methods=["*"],
    allow_headers=["*"],
)
app.include_router(chat.router)
app.include_router(ingest.router)


@app.get("/api/health")
async def health():
    s = get_settings()
    return {
        "status": "ok",
        "llm_provider": s.llm_provider,
        "llm_configured": bool(s.groq_api_key if s.llm_provider == "groq" else s.openai_api_key),
        "web_search": web_search_available(),
        "vector_store": vector_store.kind,
        "embeddings": s.resolved_embedding_provider,
        "chunks": _safe_count(),
        "uploads_locked": bool(s.admin_token),
    }
def _safe_count() -> int:
    try:
        return vector_store.count()
    except Exception:
        log.exception("Vector store unavailable")
        return 0


# Serve the frontend too, so a single Render service can host everything.
if FRONTEND_DIR.exists():
    app.mount("/", StaticFiles(directory=FRONTEND_DIR, html=True), name="frontend")
