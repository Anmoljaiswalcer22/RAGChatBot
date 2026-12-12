"""Runs the graph and turns its progress into a stream of UI events.

Event types sent to the frontend (as Server-Sent Events):
    step    {"node", "detail"}        a node finished (shows the Self-RAG trace)
    token   {"text"}                  a piece of the answer being written
    reset   {}                        a new draft replaces the previous one (e.g. revise_answer)
    final   {"answer", "citations", "caveat", "retrieved", "web_used", "trace"}
    error   {"message"}
"""
from __future__ import annotations

import json
from typing import Any, AsyncIterator

from app.core.logging import get_logger

log = get_logger("chat")

RECURSION_LIMIT = 60
DRAFT_NODES = {"generate_direct", "generate_from_context", "revise_answer"}  # nodes whose tokens we stream


class ChatService:
    def __init__(self, graph_factory):
        self._graph_factory = graph_factory
        self._graph = None

    @property
    def graph(self):
        if self._graph is None:
            self._graph = self._graph_factory()
        return self._graph

    @staticmethod
    def _inputs(question: str, history: list[dict]) -> dict:
        return {"question": question, "chat_history": history, "trace": []}

    async def answer(self, question: str, history: list[dict]) -> dict[str, Any]:
        state = await self.graph.ainvoke(self._inputs(question, history),
                                         config={"recursion_limit": RECURSION_LIMIT})
        return self._final_payload(state)

    async def stream(self, question: str, history: list[dict]) -> AsyncIterator[dict]:
        final_state: dict[str, Any] = {}
        drafting = False      # are tokens of a draft currently flowing?
        draft_done = False    # has at least one draft been completed?
        try:
            async for mode, chunk in self.graph.astream(
                self._inputs(question, history),
                config={"recursion_limit": RECURSION_LIMIT},
                stream_mode=["messages", "updates"],
            ):
                if mode == "messages":
                    msg, meta = chunk
                    if meta.get("langgraph_node") not in DRAFT_NODES:
                        continue
                    text = getattr(msg, "content", "")
                    if not isinstance(text, str) or not text:
                        continue
                    if not drafting:
                        if draft_done:
                            yield {"event": "reset", "data": {}}
                        drafting = True
                    yield {"event": "token", "data": {"text": text}}

                elif mode == "updates":
                    for node, update in chunk.items():
                        if not isinstance(update, dict):
                            continue
                        final_state.update(update)
                        if node in DRAFT_NODES:
                            drafting, draft_done = False, True
                        for step in update.get("trace", []):
                            yield {"event": "step", "data": step}

            yield {"event": "final", "data": self._final_payload(final_state)}
        except Exception as exc:
            log.exception("Chat failed")
            yield {"event": "error", "data": {"message": _friendly_error(exc)}}

    @staticmethod
    def _final_payload(state: dict) -> dict:
        return {
            "answer": state.get("answer", ""),
            "citations": state.get("citations", []),
            "caveat": state.get("caveat", ""),
            "retrieved": bool(state.get("need_retrieval")),
            "web_used": bool(state.get("web_used")),
            "trace": state.get("trace", []),
        }


def _friendly_error(exc: Exception) -> str:
    text = str(exc)
    if "API_KEY" in text or "api_key" in text.lower():
        return text
    if "rate" in text.lower() and "limit" in text.lower():
        return "The LLM provider's rate limit was hit. Wait a minute and try again."
    return f"Something went wrong: {type(exc).__name__}. Check the server logs."


def to_sse(event: dict) -> str:
    return f"event: {event['event']}\ndata: {json.dumps(event['data'], ensure_ascii=False)}\n\n"
