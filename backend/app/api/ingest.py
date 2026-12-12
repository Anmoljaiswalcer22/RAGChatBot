"""Build or extend the FAISS index from the command line.

Run from the backend/ folder:
    python -m scripts.ingest                      # index everything in data/docs
    python -m scripts.ingest --file paper.pdf     # add one file
    python -m scripts.ingest --youtube URL        # add a YouTube transcript
    python -m scripts.ingest --save-youtube URL   # save transcript to data/docs (for Render) + index it
    python -m scripts.ingest --reset              # wipe the index first
    python -m scripts.ingest --if-empty           # build only if no index exists
"""
import argparse

from app.core.logging import setup_logging
from app.core.config import get_settings
from app.ingestion.loaders import save_youtube_transcript
from app.ingestion.pipeline import ingest_directory, ingest_file, ingest_youtube
from app.vectorstore.store import vector_store


def main() -> None:
    setup_logging()
    p = argparse.ArgumentParser(description="RAGnarok ingestion")
    p.add_argument("--file", action="append", default=[], help="PDF/TXT/MD file (repeatable)")
    p.add_argument("--youtube", action="append", default=[], help="YouTube URL (repeatable)")
    p.add_argument("--save-youtube", action="append", default=[],
                   help="Fetch a YouTube transcript, save it into data/docs (commit it for Render) and index it")
    p.add_argument("--dir", help="Folder to index (default: data/docs)")
    p.add_argument("--reset", action="store_true", help="Delete the existing index first")
    p.add_argument("--if-empty", action="store_true",
                   help="Only build from data/docs when no index exists (used by the Render build)")
    a = p.parse_args()

    if a.reset:
        vector_store.reset()
        print("Index cleared.")

    if a.if_empty and not vector_store.is_empty():
        print(f"Index already holds {vector_store.count()} chunks. Skipping.")
        return

    added = 0
    for f in a.file:
        added += ingest_file(f)
    for url in a.youtube:
        added += ingest_youtube(url)
    for url in a.save_youtube:
        saved = save_youtube_transcript(url, get_settings().docs_dir)
        print(f"Saved {saved}  →  commit and push this file so Render indexes it.")
        added += ingest_file(saved)
    if not a.file and not a.youtube and not a.save_youtube:
        added += ingest_directory(a.dir)

    print(f"Added {added} chunks. Index now holds {vector_store.count()} chunks.")


if __name__ == "__main__":
    main()