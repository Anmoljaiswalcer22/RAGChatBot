"""Graph nodes: one method per box in the architecture diagram.

Each node reads the state and returns only the keys it changes.
LLMs, retriever and web search are injected (GraphDeps), so the whole graph
can be tested offline with fake models.
"""
from __future__ import annotations

import asyncio
import re
from dataclasses import dataclass
from typing import Callable

from langchain_core.documents import Document
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.output_parsers import StrOutputParser

from app.core.logging import get_logger
from app.graph import prompts
from app.graph.graders import format_history, format_passages, history_messages, parse_json, yes
from app.graph.smalltalk import is_small_talk
from app.graph.state import GraphState

log = get_logger("graph")


@dataclass
class GraphDeps:
    llm: BaseChatModel                                # writes answers and rewrites queries
    grader_llm: BaseChatModel                         # small/fast model for yes/no decisions
    retrieve: Callable[[str], list[Document]]         # vector search
    web_search: Callable[[str], list[Document]]       # Tavily search
    knowledge_sources: Callable[[], list[str]]        # names of indexed sources
    history_turns: int = 6
    allow_general_knowledge: bool = True              # LLM may answer from its own knowledge as a last resort


def step(node: str, detail: str) -> dict:
    """Adds one line to the trace shown in the UI."""
    return {"trace": [{"node": node, "detail": detail}]}


class SelfRAGNodes:
    def __init__(self, deps: GraphDeps):
        self.d = deps
        self.text = StrOutputParser()

    # ---------------------------------------------------------- helpers --
    async def _write(self, prompt, **kwargs) -> str:
        """Call the main LLM and return plain text."""
        return (await (prompt | self.d.llm | self.text).ainvoke(kwargs)).strip()

    async def _judge(self, prompt, **kwargs) -> dict:
        """Call the grader LLM and return parsed JSON ({} if it fails)."""
        try:
            return parse_json(await (prompt | self.d.grader_llm | self.text).ainvoke(kwargs))
        except Exception as exc:  # a grader failure must never crash the chat
            log.warning("Grader error (using a safe default decision): %s", exc)
            return {}

    def _history(self, state: GraphState) -> list[dict]:
        """Recent messages, always keeping the memory summary (a leading system message) if present."""
        msgs = state.get("chat_history", [])
        summary = [m for m in msgs[:1] if m.get("role") == "system"]
        rest = [m for m in msgs if m.get("role") != "system"]
        return summary + rest[-self.d.history_turns:]

    # ----------------------------------------------------- 1. decide_retrieval --
    async def decide_retrieval(self, state: GraphState) -> dict:
        question = state["question"].strip()
        reset = {"documents": [], "revisions": 0, "retrieval_retries": 0, "web_used": False}

        # Fast path: obvious small talk skips the LLM decision, the vector store and the graders.
        if is_small_talk(question):
            return {"query": question, "search_query": question, "need_retrieval": False,
                    "small_talk": True, **reset,
                    **step("decide_retrieval", "Small talk, so no search needed")}

        sources = self.d.knowledge_sources()
        data = await self._judge(
            prompts.DECIDE_RETRIEVAL,
            question=question,
            history=format_history(self._history(state)),
            sources=", ".join(sources[:30]) or "(empty)",
        )
        query = str(data.get("query") or question).strip()
        need = yes(data.get("retrieve"), default=True)
        return {
            "query": query, "search_query": query, "need_retrieval": need, "small_talk": False, **reset,
            **step("decide_retrieval", f"Retrieval {'needed' if need else 'not needed'}"
                                       + (f" · “{query}”" if query != question else "")),
        }

    # ------------------------------------------------------ 2. generate_direct --
    async def generate_direct(self, state: GraphState) -> dict:
        answer = await self._write(prompts.GENERATE_DIRECT, question=state["question"],
                                   history=history_messages(self._history(state)))
        return {"answer": answer, "support": "fully", "answer_source": "general",
                **step("generate_direct", "Answered from the model's own knowledge")}

    # ------------------------------------------------------------- 3. retrieve --
    async def retrieve(self, state: GraphState) -> dict:
        docs = await asyncio.to_thread(self.d.retrieve, state["search_query"])
        return {"documents": docs, **step("retrieve", f"{len(docs)} chunks for “{state['search_query']}”")}

    # ---------------------------------------------------------- 4. is_relevant --
    async def is_relevant(self, state: GraphState) -> dict:
        docs = state.get("documents", [])
        if not docs:
            return step("is_relevant", "No documents to grade")
        data = await self._judge(prompts.IS_RELEVANT, question=state["query"],
                                 passages=format_passages(docs, max_chars=700))
        picked = data.get("relevant")
        if isinstance(picked, list):
            keep = {int(i) for i in picked if str(i).isdigit()}
            relevant = [d for i, d in enumerate(docs, start=1) if i in keep]
        else:
            relevant = docs  # grader failed -> keep everything rather than lose context
        return {"documents": relevant, **step("is_relevant", f"{len(relevant)}/{len(docs)} relevant")}

    # ------------------------------------------------ 5. generate_from_context --
    async def generate_from_context(self, state: GraphState) -> dict:
        docs = state["documents"]
        answer = await self._write(prompts.GENERATE_FROM_CONTEXT, context=format_passages(docs),
                                   question=state["query"], history=history_messages(self._history(state)))
        return {"answer": answer, "revisions": 0,
                **step("generate_from_context", f"Drafted from {len(docs)} sources")}

    # --------------------------------------------------------------- 6. is_sup --
    async def is_sup(self, state: GraphState) -> dict:
        data = await self._judge(prompts.IS_SUP, context=format_passages(state["documents"], max_chars=900),
                                 answer=state["answer"])
        support = str(data.get("support", "fully")).lower()
        if support not in ("fully", "partially", "no"):
            support = "fully"
        return {"support": support, **step("is_sup", f"Answer is {support} supported")}

    # -------------------------------------------------------- 7. revise_answer --
    async def revise_answer(self, state: GraphState) -> dict:
        answer = await self._write(prompts.REVISE_ANSWER, context=format_passages(state["documents"]),
                                   question=state["query"], answer=state["answer"])
        n = state.get("revisions", 0) + 1
        return {"answer": answer, "revisions": n, **step("revise_answer", f"Revision #{n}")}

    # -------------------------------------------------------- 8. accept_answer --
    async def accept_answer(self, state: GraphState) -> dict:
        answer = state["answer"]
        docs = state.get("documents", []) if state.get("need_retrieval") else []
        cited = {int(n) for n in re.findall(r"\[(\d+)\]", answer)}
        citations = [
            {
                "id": i,
                "title": d.metadata.get("title", "Source"),
                "source": d.metadata.get("source", ""),
                "source_type": d.metadata.get("source_type", "text"),
                "page": d.metadata.get("page"),
                "snippet": d.page_content[:280],
            }
            for i, d in enumerate(docs, start=1)
            if not cited or i in cited
        ]
        caveat = ""
        if state.get("support") in ("partially", "no"):
            caveat = "Some parts of this answer could not be fully verified against the sources."
        if not state.get("need_retrieval"):
            source = "general"
        else:
            local = any(c["source_type"] != "web" for c in citations)
            source = "documents" if local or not citations else "web"
        return {"citations": citations, "caveat": caveat, "answer_source": source,
                **step("accept_answer", "Answer accepted")}

    # --------------------------------------------------------------- 9. is_use --
    async def is_use(self, state: GraphState) -> dict:
        if state.get("small_talk"):  # nothing to verify in "I'm good, thanks!"
            return {"useful": True, **step("is_use", "Skipped for small talk")}
        data = await self._judge(prompts.IS_USE, question=state["query"], answer=state["answer"])
        useful = yes(data.get("useful"), default=True)
        return {"useful": useful, **step("is_use", "Useful" if useful else "Not useful")}

    # ----------------------------------------------------- 10. rewrite_question --
    async def rewrite_question(self, state: GraphState) -> dict:
        new_q = await self._write(prompts.REWRITE_QUESTION, question=state["query"],
                                  search_query=state["search_query"])
        new_q = new_q.strip('"') or state["search_query"]
        return {"search_query": new_q, "need_retrieval": True,
                "retrieval_retries": state.get("retrieval_retries", 0) + 1,
                **step("rewrite_question", f"Retrying with “{new_q}”")}

    # ------------------------------------------------ 11. rewrite_query_for_web --
    async def rewrite_query_for_web(self, state: GraphState) -> dict:
        web_q = (await self._write(prompts.REWRITE_QUERY_FOR_WEB, question=state["query"])).strip('"')
        return {"search_query": web_q or state["query"], "need_retrieval": True,
                **step("rewrite_query_for_web", f"Web query: “{web_q}”")}

    # ---------------------------------------------------------- 12. web_search --
    async def web_search(self, state: GraphState) -> dict:
        results = await asyncio.to_thread(self.d.web_search, state["search_query"])
        local = [d for d in state.get("documents", []) if d.metadata.get("source_type") != "web"]
        return {"documents": local + results, "web_used": True,
                **step("web_search", f"{len(results)} web results")}

    # ------------------------------------------------------ 13. no_answer_found --
    async def no_answer_found(self, state: GraphState) -> dict:
        web = " or on the web" if state.get("web_used") else ""
        if not self.d.allow_general_knowledge:
            return {"answer": prompts.NO_ANSWER.format(web=web), "citations": [], "caveat": "",
                    "answer_source": "none", **step("no_answer_found", "No reliable answer found")}
        answer = await self._write(prompts.GENERAL_FALLBACK, web=web, question=state.get("query") or state["question"],
                                   history=history_messages(self._history(state)))
        return {"answer": answer, "citations": [], "answer_source": "general",
                "caveat": f"Not found in your documents{web}. This answer comes from the model's general "
                          "knowledge, so double-check important details.",
                **step("no_answer_found", "Not in sources, answered from general knowledge")}