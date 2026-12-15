"""Small talk must not touch the vector store or the grader LLM."""
import asyncio

import pytest

from app.graph.builder import build_graph
from app.graph.edges import Router
from app.graph.nodes import GraphDeps
from app.graph.smalltalk import is_small_talk
from app.vectorstore import store as store_mod
from tests.fakes import ScriptedChatModel
from tests.test_graph import grader, main_llm


@pytest.mark.parametrize("msg", ["hi", "Hello there!", "how are you?", "How r u", "good morning",
                                 "thanks!", "thank you so much", "ok", "bye", "who are you", "👍"])
def test_detects_small_talk(msg):
    assert is_small_talk(msg)


@pytest.mark.parametrize("msg", ["hi, what is FAISS?", "how are you different from chatgpt",
                                 "thanks, now explain chunking", "summarize the pdf",
                                 "hello can you explain recursion", "who are you citing in that answer"])
def test_real_questions_are_not_small_talk(msg):
    assert not is_small_talk(msg)


def test_small_talk_skips_search_sources_and_graders():
    counts = {"retrieve": 0, "sources": 0}
    grader_llm = ScriptedChatModel(responder=grader(), calls=[])

    def retrieve(q):
        counts["retrieve"] += 1
        return []

    def sources():
        counts["sources"] += 1
        return ["faiss.pdf"]

    deps = GraphDeps(llm=ScriptedChatModel(responder=main_llm, calls=[]), grader_llm=grader_llm,
                     retrieve=retrieve, web_search=lambda q: [], knowledge_sources=sources)
    graph = build_graph(deps, Router(web_available=lambda: True))
    s = asyncio.run(graph.ainvoke({"question": "How are you?", "chat_history": [], "trace": []}))

    assert [t["node"] for t in s["trace"]] == ["decide_retrieval", "generate_direct", "is_use"]
    assert counts == {"retrieve": 0, "sources": 0}
    assert grader_llm.calls == []          # no LLM decision, no usefulness check
    assert s["answer_source"] == "general" and s["useful"] is True


def test_sources_list_is_cached_and_refreshed_after_writes(monkeypatch):
    calls = []

    class Backend:
        def sources(self):
            calls.append(1)
            return [{"name": "a.pdf", "type": "pdf", "chunks": len(calls)}]

        def add_documents(self, chunks):
            return len(chunks)

    lazy = store_mod._LazyStore()
    monkeypatch.setattr(lazy, "_get", lambda: Backend())
    lazy.sources(); lazy.sources(); lazy.sources()
    assert len(calls) == 1                 # cached across questions
    lazy.add_documents([])
    lazy.sources()
    assert len(calls) == 2                 # an upload refreshes it
