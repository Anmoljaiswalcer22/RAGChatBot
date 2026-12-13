import asyncio
import tempfile
from pathlib import Path

from fastapi import APIRouter, Depends, File, HTTPException, UploadFile

from app.api.deps import require_admin
from app.api.schemas import IngestResponse, YouTubeRequest
from app.core.config import get_settings
from app.ingestion.loaders import SUPPORTED_EXTENSIONS, IngestionError
from app.ingestion.pipeline import ingest_file, ingest_youtube
from app.vectorstore.store import vector_store

router = APIRouter(prefix="/api", tags=["ingestion"])


@router.post("/ingest/file", response_model=IngestResponse, dependencies=[Depends(require_admin)])
async def upload_file(file: UploadFile = File(...)):
    name = Path(file.filename or "upload").name
    if Path(name).suffix.lower() not in SUPPORTED_EXTENSIONS:
        raise HTTPException(400, "Supported: PDF, TXT, MD, or a saved YouTube transcript (.json).")

    # Stream the upload to disk in 1 MB pieces instead of holding the whole file in memory.
    limit = get_settings().max_upload_mb * 1024 * 1024
    size = 0
    with tempfile.NamedTemporaryFile(suffix=Path(name).suffix, delete=False) as tmp:
        tmp_path = Path(tmp.name)
        while piece := await file.read(1024 * 1024):
            size += len(piece)
            if size > limit:
                tmp.close()
                tmp_path.unlink(missing_ok=True)
                raise HTTPException(413, f"File is larger than {get_settings().max_upload_mb} MB. "
                                         "Split it, or add it to backend/data/docs and push.")
            tmp.write(piece)
    try:
        added = await asyncio.to_thread(ingest_file, tmp_path, name)
    except IngestionError as exc:
        raise HTTPException(400, str(exc)) from exc
    finally:
        tmp_path.unlink(missing_ok=True)
    return IngestResponse(source=name, chunks_added=added, total_chunks=vector_store.count())


@router.post("/ingest/youtube", response_model=IngestResponse, dependencies=[Depends(require_admin)])
async def add_youtube(req: YouTubeRequest):
    try:
        added = await asyncio.to_thread(ingest_youtube, req.url)
    except IngestionError as exc:
        raise HTTPException(400, str(exc)) from exc
    return IngestResponse(source=req.url, chunks_added=added, total_chunks=vector_store.count())


@router.get("/sources")
async def list_sources():
    return {"sources": vector_store.sources(), "total_chunks": vector_store.count()}


@router.delete("/sources", dependencies=[Depends(require_admin)])
async def clear_sources():
    vector_store.reset()
    return {"status": "cleared"}
