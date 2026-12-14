"""Helpers for turning LLM grader output into reliable decisions.

Graders are asked for JSON, but small models sometimes wrap it in prose or
code fences. `parse_json` digs the object out; every grader has a safe default
so a malformed reply never crashes the graph.
"""
from __future__ import annotations

import json
import re
from typing import Any

from langchain_core.documents import Document


def parse_json(text: str) -> dict[str, Any]:
    text = text.strip()
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass
    m = re.search(r"\{.*\}", text, re.DOTALL)
    if m:
        try:
            return json.loads(m.group(0))
        except json.JSONDecodeError:
            pass
    return {}


def yes(value: Any, default: bool) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        v = value.strip().lower()
        if v.startswith("y") or v == "true":
            return True
        if v.startswith("n") or v == "false":
            return False
    return default


def format_passages(docs: list[Document], max_chars: int = 1200) -> str:
    return "\n\n".join(
        f"[{i}] ({d.metadata.get('title', 'source')})\n{d.page_content[:max_chars]}"
        for i, d in enumerate(docs, start=1)
    )


def format_history(history: list[dict]) -> str:
    return "\n".join(f"{m['role']}: {m['content'][:500]}" for m in history) or "(none)"


def history_messages(history: list[dict]) -> list[tuple[str, str]]:
    role_map = {"user": "human", "assistant": "ai", "system": "system"}
    return [(role_map.get(m["role"], "human"), m["content"]) for m in history]
