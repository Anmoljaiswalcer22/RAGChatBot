"""Shared state that flows through every node of the Self-RAG graph."""
from __future__ import annotations

import operator
from typing import Annotated, TypedDict

from langchain_core.documents import Document


class GraphState(TypedDict, total=False):
    # ---- input ----
    question: str              # what the user typed
    chat_history: list[dict]   # [{"role": "user"|"assistant", "content": str}]

    # ---- working values ----
    query: str                 # standalone version of the question (follow-ups resolved)
    search_query: str          # what we actually search with (rewritten on retries)
    need_retrieval: bool       # decided by decide_retrieval
    small_talk: bool           # "hi", "how are you"...: answered directly, no search, no graders
    documents: list[Document]  # context for the answer
    answer: str                # current draft
    support: str               # is_sup verdict: "fully" | "partially" | "no"
    useful: bool               # is_use verdict
    revisions: int             # revise_answer count for the current draft
    retrieval_retries: int     # rewrite_question count
    web_used: bool

    # ---- output ----
    citations: list[dict]
    caveat: str
    answer_source: str         # "documents" | "web" | "general" | "none": shown as a badge in the UI
    trace: Annotated[list[dict], operator.add]  # every node appends a step for the UI
    