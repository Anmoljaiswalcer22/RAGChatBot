"""Tests every path of the architecture diagram with fake LLMs (no API keys needed)."""
import asyncio

from langchain_core.documents import Document

from app.graph.builder import build_graph
from app.graph.edges import Router
from app.graph.graders import parse_json, yes
from app.graph.nodes import GraphDeps
from app.services.chat_service import ChatService
from tests.fakes import ScriptedChatModel

LOCAL = [Document(page_content="FAISS is a library for efficient similarity search.",
                  metadata={"source_type": "pdf", "source": "faiss.pdf", "title": "faiss.pdf", "page": 2})]
WEB = [Document(page_content="Fresh web text.",
                metadata={"source_type": "web", "source": "https://example.com", "title": "Example"})]


def seq(*values):
    """Returns the values one by one, then keeps repeating the last one."""
    it = iter(values)
    last = values[-1]
    return lambda: next(it, last)


def grader(retrieve="yes", relevant=seq("[1]"), support=seq("fully"), useful=seq("yes"), query=None):
    def respond(p: str) -> str:
        if "decide whether a question needs" in p:
            q = f', "query": "{query}"' if query else ""
            return f'{{"retrieve": "{retrieve}"{q}}}'
        if "grade retrieved passages" in p:
            return f'Sure! {{"relevant": {relevant()}}}'  # prose around JSON on purpose
        if "supported by the given context" in p:
            return f'{{"support": "{support()}"}}'
        if "actually resolves the question" in p:
            return f'{{"useful": "{useful()}"}}'
        return "{}"
    return respond


def main_llm(p: str) -> str:
    if "Rewrite the question to" in p:
        return "FAISS similarity search library"
    if "web search query" in p:
        return "FAISS library news"
    if "NOT supported" in p:
        return "Revised: FAISS does similarity search [1]."
    if "did not contain an answer" in p:
        return "From general knowledge: FAISS is a similarity search library."
    if "doesn't need the user's documents" in p:
        return "Hi there!"
    return "FAISS does similarity search [1]."


def make(grader_fn, *, web=True, retrieve=lambda q: list(LOCAL), web_results=lambda q: list(WEB),
         general=True):
    calls = {"retrieve": 0, "web": 0}

    def _retrieve(q):
        calls["retrieve"] += 1
        return retrieve(q)

    def _web(q):
        calls["web"] += 1
        return web_results(q)

    deps = GraphDeps(llm=ScriptedChatModel(responder=main_llm, calls=[]),
                     grader_llm=ScriptedChatModel(responder=grader_fn, calls=[]),
                     retrieve=_retrieve, web_search=_web, knowledge_sources=lambda: ["faiss.pdf"],
                     allow_general_knowledge=general)
    graph = build_graph(deps, Router(web_available=lambda: web, max_retrieval_retries=1, max_revisions=2))
    return graph, calls


def run(graph, question="What is FAISS?", history=None):
    return asyncio.run(graph.ainvoke({"question": question, "chat_history": history or [], "trace": []},
                                     config={"recursion_limit": 60}))


def path(state):
    return [s["node"] for s in state["trace"]]


# ----------------------------------------------------------------------------- paths --
def test_happy_path_retrieve_generate_accept():
    graph, calls = make(grader())
    s = run(graph)
    assert path(s) == ["decide_retrieval", "retrieve", "is_relevant", "generate_from_context",
                       "is_sup", "accept_answer", "is_use"]
    assert s["citations"][0]["title"] == "faiss.pdf" and s["citations"][0]["page"] == 2
    assert calls["web"] == 0 and s["caveat"] == ""


def test_no_retrieval_goes_direct():
    graph, calls = make(grader(retrieve="no"))
    s = run(graph, "hello")
    assert path(s) == ["decide_retrieval", "generate_direct", "is_use"]
    assert calls["retrieve"] == 0 and s["answer"] == "Hi there!"


def test_direct_answer_not_useful_falls_back_to_retrieval():
    graph, calls = make(grader(retrieve="no", useful=seq("no", "yes")))
    s = run(graph)
    assert path(s)[:4] == ["decide_retrieval", "generate_direct", "is_use", "rewrite_question"]
    assert calls["retrieve"] == 1 and s["citations"]


def test_nothing_relevant_uses_web_fallback():
    graph, calls = make(grader(relevant=seq("[]", "[1]")))
    s = run(graph)
    assert path(s)[:5] == ["decide_retrieval", "retrieve", "is_relevant",
                           "rewrite_query_for_web", "web_search"]
    assert calls["web"] == 1 and s["web_used"]
    assert s["citations"][0]["source_type"] == "web"


def test_nothing_relevant_anywhere_ends_in_no_answer():
    graph, calls = make(grader(relevant=seq("[]")), general=False)
    s = run(graph)
    assert path(s)[-1] == "no_answer_found"
    assert calls["web"] == 1 and "couldn't find" in s["answer"] and "web" in s["answer"]


def test_nothing_relevant_without_web_ends_in_no_answer():
    graph, calls = make(grader(relevant=seq("[]")), web=False, general=False)
    s = run(graph)
    assert path(s) == ["decide_retrieval", "retrieve", "is_relevant", "no_answer_found"]
    assert calls["web"] == 0


def test_unsupported_answer_is_revised_then_accepted():
    graph, _ = make(grader(support=seq("partially", "fully")))
    s = run(graph)
    assert path(s).count("revise_answer") == 1
    assert s["answer"].startswith("Revised") and s["caveat"] == ""


def test_revision_budget_then_accept_with_caveat():
    graph, _ = make(grader(support=seq("no")))
    s = run(graph)
    assert path(s).count("revise_answer") == 2       # max_revisions
    assert "could not be fully verified" in s["caveat"]


def test_not_useful_retries_locally_then_web_then_gives_up():
    graph, calls = make(grader(useful=seq("no")), general=False)
    s = run(graph)
    p = path(s)
    assert p.index("rewrite_question") < p.index("rewrite_query_for_web")  # retry first, then web
    assert calls["retrieve"] == 2 and calls["web"] == 1
    assert p[-1] == "no_answer_found"


def test_no_answer_falls_back_to_general_knowledge_with_label():
    graph, _ = make(grader(relevant=seq("[]")))
    s = run(graph)
    assert path(s)[-1] == "no_answer_found"
    assert s["answer"].startswith("From general knowledge")
    assert s["answer_source"] == "general" and "general knowledge" in s["caveat"]
    assert s["citations"] == []


def test_answer_source_labels():
    graph, _ = make(grader())
    assert run(graph)["answer_source"] == "documents"
    graph, _ = make(grader(retrieve="no"))
    assert run(graph, "write a haiku about rain")["answer_source"] == "general"
    graph, _ = make(grader(relevant=seq("[]", "[1]")))   # local empty → web
    assert run(graph)["answer_source"] == "web"


def test_follow_up_becomes_standalone_query():
    graph, _ = make(grader(query="How fast is FAISS?"))
    s = run(graph, "how fast is it?", history=[{"role": "user", "content": "What is FAISS?"},
                                               {"role": "assistant", "content": "A library."}])
    assert s["query"] == "How fast is FAISS?"


def test_stream_emits_steps_tokens_reset_and_final():
    graph, _ = make(grader(support=seq("partially", "fully")))
    svc = ChatService(lambda: graph)

    async def collect():
        return [e async for e in svc.stream("What is FAISS?", [])]
    events = asyncio.run(collect())
    kinds = [e["event"] for e in events]
    assert "step" in kinds and "token" in kinds
    assert kinds.count("reset") == 1          # revise_answer replaced the first draft
    assert kinds[-1] == "final"
    assert events[-1]["data"]["answer"].startswith("Revised")


def test_grader_parsing_is_robust():
    assert parse_json('```json\n{"a": 1}\n```') == {"a": 1}
    assert parse_json("garbage") == {}
    assert yes("Yes", False) and not yes("no", True) and yes(None, True)
