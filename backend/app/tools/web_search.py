"""Web search used as the fallback when local context is weak.

Uses Tavily (built for LLM apps, free tier). If TAVILY_API_KEY isn't set the
graph still works; it just answers from local context or says it doesn't know.
"""
from __future__ import annotations

import httpx
from langchain_core.documents import Document

from app.core.config import get_settings
from app.core.logging import get_logger

log = get_logger("web_search")

TAVILY_URL = "https://api.tavily.com/search"


def web_search_available() -> bool:
    return bool(get_settings().tavily_api_key)


def web_search(query: str, max_results: int | None = None) -> list[Document]:
    # 🔌 API INTEGRATION POINT #2: the Tavily key from backend/.env is used here
    s = get_settings()
    if not s.tavily_api_key:
        log.info("Web search skipped: TAVILY_API_KEY not set")
        return []
    try:
        resp = httpx.post(
            TAVILY_URL,
            headers={"Authorization": f"Bearer {s.tavily_api_key}"},
            json={
                "query": query[:400],
                "max_results": max_results or s.web_search_results,
                "search_depth": "basic",
            },
            timeout=20,
        )
        resp.raise_for_status()
        results = resp.json().get("results", [])
    except Exception as exc:
        log.warning("Web search failed: %s", exc)
        return []

    return [
        Document(
            page_content=r.get("content", ""),
            metadata={
                "source_type": "web",
                "source": r.get("url", ""),
                "title": r.get("title") or r.get("url", "Web result"),
            },
        )
        for r in results
        if r.get("content")
    ]
