"""Source loaders: turn PDFs, YouTube videos and text files into LangChain Documents.

Every Document gets consistent metadata so the UI can show citations:
    source_type: "pdf" | "youtube" | "text" | "web"
    source:      file name, video URL or web URL
    title:       human-friendly name
    page / start (optional): page number or timestamp in seconds
"""
from __future__ import annotations

import json
import re
from pathlib import Path

from langchain_core.documents import Document
from pypdf import PdfReader

from app.core.logging import get_logger

log = get_logger("loaders")


class IngestionError(ValueError):
    pass


# ---------------------------------------------------------------- PDF ----
def load_pdf(path: str | Path, display_name: str | None = None) -> list[Document]:
    path = Path(path)
    name = display_name or path.name
    try:
        reader = PdfReader(str(path))
    except Exception as exc:  # corrupted / encrypted files
        raise IngestionError(f"Could not read PDF '{name}': {exc}") from exc

    docs: list[Document] = []
    for i, page in enumerate(reader.pages, start=1):
        text = (page.extract_text() or "").strip()
        if text:
            docs.append(
                Document(
                    page_content=text,
                    metadata={"source_type": "pdf", "source": name, "title": name, "page": i},
                )
            )
    if not docs:
        raise IngestionError(
            f"No extractable text in '{name}'. Scanned/image PDFs need OCR first."
        )
    log.info("Loaded PDF %s (%d pages with text)", name, len(docs))
    return docs


# --------------------------------------------------------------- TEXT ----
def load_text(path: str | Path, display_name: str | None = None) -> list[Document]:
    path = Path(path)
    name = display_name or path.name
    text = path.read_text(encoding="utf-8", errors="ignore").strip()
    if not text:
        raise IngestionError(f"'{name}' is empty.")
    return [Document(page_content=text, metadata={"source_type": "text", "source": name, "title": name})]


# ------------------------------------------------------------ YOUTUBE ----
_YT_PATTERNS = [
    r"(?:v=|/v/)([A-Za-z0-9_-]{11})",
    r"youtu\.be/([A-Za-z0-9_-]{11})",
    r"/(?:shorts|embed|live)/([A-Za-z0-9_-]{11})",
]


def extract_video_id(url_or_id: str) -> str:
    s = url_or_id.strip()
    if re.fullmatch(r"[A-Za-z0-9_-]{11}", s):
        return s
    for pat in _YT_PATTERNS:
        m = re.search(pat, s)
        if m:
            return m.group(1)
    raise IngestionError(f"Not a valid YouTube URL: {url_or_id}")


def _proxy_config():
    """🔌 API INTEGRATION POINT #6 (optional): proxy so a cloud server (Render) can reach YouTube.

    YouTube blocks transcript requests from cloud IPs. Set WEBSHARE_PROXY_USERNAME/PASSWORD
    (residential proxy from webshare.io) or YT_PROXY_URL (any http proxy) to get around it.
    """
    from app.core.config import get_settings

    s = get_settings()
    if s.webshare_proxy_username and s.webshare_proxy_password:
        from youtube_transcript_api.proxies import WebshareProxyConfig

        return WebshareProxyConfig(proxy_username=s.webshare_proxy_username,
                                   proxy_password=s.webshare_proxy_password)
    if s.yt_proxy_url:
        from youtube_transcript_api.proxies import GenericProxyConfig

        return GenericProxyConfig(http_url=s.yt_proxy_url, https_url=s.yt_proxy_url)
    return None


def _fetch_transcript(video_id: str, languages: list[str]) -> list[dict]:
    """Supports youtube-transcript-api >= 1.0 (instance API) and older versions."""
    from youtube_transcript_api import YouTubeTranscriptApi

    if hasattr(YouTubeTranscriptApi, "fetch"):  # v1.x
        fetched = YouTubeTranscriptApi(proxy_config=_proxy_config()).fetch(video_id, languages=languages)
        return [{"text": s.text, "start": s.start} for s in fetched]
    return YouTubeTranscriptApi.get_transcript(video_id, languages=languages)  # v0.x


def fetch_youtube_segments(url: str, languages: list[str] | None = None) -> tuple[str, list[dict]]:
    video_id = extract_video_id(url)
    try:
        return video_id, _fetch_transcript(video_id, languages or ["en", "en-US", "en-GB", "hi"])
    except Exception as exc:
        name = type(exc).__name__
        if name in ("IpBlocked", "RequestBlocked"):
            msg = ("YouTube blocks transcript requests from cloud servers. Fix: on your own computer run "
                   f"`python -m scripts.ingest --save-youtube {video_id}`, then commit and push "
                   "the saved file. Or upload that saved .json file here.")
        elif name in ("TranscriptsDisabled", "NoTranscriptFound"):
            msg = "This video has no captions/transcript available."
        else:
            msg = f"{name}. Check the URL or try again."
        raise IngestionError(f"Could not fetch transcript for {video_id}: {msg}") from exc


def youtube_segments_to_docs(video_id: str, segments: list[dict], window_seconds: int = 60) -> list[Document]:
    """Groups transcript lines into ~60 second windows so citations carry a timestamp."""
    watch_url = f"https://www.youtube.com/watch?v={video_id}"
    docs: list[Document] = []
    buf: list[str] = []
    window_start = 0.0
    for seg in segments:
        if not buf:
            window_start = float(seg["start"])
        buf.append(str(seg["text"]).replace("\n", " "))
        if float(seg["start"]) - window_start >= window_seconds:
            docs.append(_yt_doc(" ".join(buf), video_id, watch_url, window_start))
            buf = []
    if buf:
        docs.append(_yt_doc(" ".join(buf), video_id, watch_url, window_start))
    if not docs:
        raise IngestionError(f"Transcript for {video_id} is empty.")
    log.info("Loaded YouTube %s (%d windows)", video_id, len(docs))
    return docs


def load_youtube(url: str, languages: list[str] | None = None) -> list[Document]:
    video_id, segments = fetch_youtube_segments(url, languages)
    return youtube_segments_to_docs(video_id, segments)


def save_youtube_transcript(url: str, out_dir: str | Path) -> Path:
    """Fetch a transcript (on a home connection) and save it as JSON in out_dir.

    The saved file is indexed like any document, with timestamped citations intact.
    """
    video_id, segments = fetch_youtube_segments(url)
    out = Path(out_dir) / f"youtube_{video_id}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"type": "youtube_transcript", "video_id": video_id, "segments": segments},
                              ensure_ascii=False))
    return out


def load_youtube_json(path: str | Path, display_name: str | None = None) -> list[Document]:
    name = display_name or Path(path).name
    try:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        video_id, segments = data["video_id"], data["segments"]
    except Exception as exc:
        raise IngestionError(f"'{name}' is not a saved YouTube transcript file.") from exc
    return youtube_segments_to_docs(video_id, segments)


def _yt_doc(text: str, video_id: str, url: str, start: float) -> Document:
    t = int(start)
    return Document(
        page_content=text,
        metadata={
            "source_type": "youtube",
            "source": f"{url}&t={t}s",
            "title": f"YouTube {video_id} @ {t // 60}:{t % 60:02d}",
            "start": t,
        },
    )


# ---------------------------------------------------------- DISPATCH ----
SUPPORTED_EXTENSIONS = {".pdf", ".txt", ".md", ".json"}  # .json = saved YouTube transcript


def load_file(path: str | Path, display_name: str | None = None) -> list[Document]:
    path = Path(path)
    ext = Path(display_name or path.name).suffix.lower()
    if ext == ".pdf":
        return load_pdf(path, display_name)
    if ext in {".txt", ".md"}:
        return load_text(path, display_name)
    if ext == ".json":
        return load_youtube_json(path, display_name)
    raise IngestionError(f"Unsupported file type '{ext}'. Use PDF, TXT, MD or a saved YouTube .json.")