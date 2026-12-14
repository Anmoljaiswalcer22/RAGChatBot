"""Wires the nodes and edges into the LangGraph shown in the architecture diagram."""
from __future__ import annotations

from langgraph.graph import END, START, StateGraph

from app.graph.edges import Router
from app.graph.nodes import GraphDeps, SelfRAGNodes
from app.graph.state import GraphState


def build_graph(deps: GraphDeps, router: Router):
    n = SelfRAGNodes(deps)
    g = StateGraph(GraphState)

    # ---- nodes (boxes) ----
    for name in ["decide_retrieval", "generate_direct", "retrieve", "is_relevant",
                 "generate_from_context", "is_sup", "revise_answer", "accept_answer",
                 "is_use", "rewrite_question", "rewrite_query_for_web", "web_search",
                 "no_answer_found"]:
        g.add_node(name, getattr(n, name))

    # ---- fixed edges (solid arrows) ----
    g.add_edge(START, "decide_retrieval")
    g.add_edge("generate_direct", "is_use")
    g.add_edge("retrieve", "is_relevant")
    g.add_edge("generate_from_context", "is_sup")
    g.add_edge("revise_answer", "is_sup")
    g.add_edge("accept_answer", "is_use")
    g.add_edge("rewrite_question", "retrieve")
    g.add_edge("rewrite_query_for_web", "web_search")
    g.add_edge("web_search", "is_relevant")
    g.add_edge("no_answer_found", END)

    # ---- decisions (dotted arrows) ----
    g.add_conditional_edges("decide_retrieval", router.after_decide,
                            {"retrieve": "retrieve", "generate_direct": "generate_direct"})
    g.add_conditional_edges("is_relevant", router.after_is_relevant,
                            {"generate_from_context": "generate_from_context",
                             "web_fallback": "rewrite_query_for_web",
                             "no_answer_found": "no_answer_found"})
    g.add_conditional_edges("is_sup", router.after_is_sup,
                            {"accept_answer": "accept_answer", "revise_answer": "revise_answer"})
    g.add_conditional_edges("is_use", router.after_is_use,
                            {"END": END,
                             "rewrite_question": "rewrite_question",
                             "web_fallback": "rewrite_query_for_web",
                             "no_answer_found": "no_answer_found"})
    return g.compile()


def build_default_graph():
    """The real graph: Groq/OpenAI LLMs, the FAISS store and Tavily web search."""
    from app.core.config import get_settings
    from app.core.llm import get_grader_llm, get_llm
    from app.tools.web_search import web_search, web_search_available
    from app.vectorstore.store import vector_store

    s = get_settings()
    deps = GraphDeps(
        llm=get_llm(),
        grader_llm=get_grader_llm(),
        retrieve=lambda q: vector_store.search(q, k=s.retrieval_k),
        web_search=web_search,
        knowledge_sources=lambda: [src["name"] for src in vector_store.sources()],
        history_turns=s.history_turns,
        allow_general_knowledge=s.allow_general_knowledge,
    )
    router = Router(
        web_available=web_search_available,
        max_retrieval_retries=s.max_retrieval_retries,
        max_revisions=s.max_revisions,
    )
    return build_graph(deps, router)
