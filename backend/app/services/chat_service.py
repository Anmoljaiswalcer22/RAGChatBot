"""Runs the graph and turns its progress into a stream of UI events.

Event types sent to the frontend (as Server-Sent Events):
    step    {"node", "detail"}        a node finished (shows the Self-RAG trace)
    token   {"text"}                  a piece of the answer being written
    reset   {}                        a new draft replaces the previous one (e.g. revise_answer)
    final   {"answer", "citations", "caveat", "answer_source", "retrieved", "web_used", "trace"}
    error   {"message"}

Memory: when a session_id is given, the conversation history comes from ChatMemory (server side)
and every finished turn is saved back to it. Without a session_id, the caller's `history` is used.
"""
from __future__ import annotations

import json
import re
from typing import Any, AsyncIterator

from app.core.logging import get_logger
from app.services.memory import ChatMemory

log = get_logger("chat")

RECURSION_LIMIT = 60
DRAFT_NODES = {"generate_direct", "generate_from_context", "revise_answer", "no_answer_found"}  # nodes whose tokens we stream


class ChatService:
    def __init__(self, graph_factory, memory: ChatMemory | None = None):
        self._graph_factory = graph_factory
        self._graph = None
        self.memory = memory

    @property
    def graph(self):
        if self._graph is None:
            self._graph = self._graph_factory()
        return self._graph

    @staticmethod
    def _inputs(question: str, history: list[dict]) -> dict:
        return {"question": question, "chat_history": history, "trace": []}

    def _history_for(self, session_id: str | None, history: list[dict]) -> list[dict]:
        if session_id and self.memory is not None:
            return self.memory.history(session_id)
        return history

    async def _remember(self, session_id: str | None, question: str, payload: dict) -> None:
        if not (session_id and self.memory is not None and payload.get("answer")):
            return
        meta = {k: payload[k] for k in ("citations", "caveat", "answer_source")}
        self.memory.add_turn(session_id, question, payload["answer"], meta)
        await self.memory.compact(session_id)

    async def answer(self, question: str, history: list[dict] | None = None,
                     session_id: str | None = None) -> dict[str, Any]:
        state = await self.graph.ainvoke(self._inputs(question, self._history_for(session_id, history or [])),
                                         config={"recursion_limit": RECURSION_LIMIT})
        payload = self._final_payload(state)
        await self._remember(session_id, question, payload)
        return payload

    async def stream(self, question: str, history: list[dict] | None = None,
                     session_id: str | None = None) -> AsyncIterator[dict]:
        history = self._history_for(session_id, history or [])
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

            payload = self._final_payload(final_state)
            yield {"event": "final", "data": payload}
            await self._remember(session_id, question, payload)  # after the user already has the answer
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
            "answer_source": state.get("answer_source", "documents"),
            "web_used": bool(state.get("web_used")),
            "trace": state.get("trace", []),
        }


def _friendly_error(exc: Exception) -> str:
    text = str(exc)
    if "model_not_found" in text or "does not exist" in text:
        m = re.search(r"model `([^`]+)`", text)
        name = m.group(1) if m else "configured"
        return (f"The {name} model isn't available on your LLM provider (it may have been retired). "
                "Set GROQ_MODEL / GROQ_GRADER_MODEL in backend/.env to a current model from "
                "https://console.groq.com/docs/models and restart the server.")
    if "API_KEY" in text or "api_key" in text.lower():
        return text
    if "rate" in text.lower() and "limit" in text.lower():
        return "The LLM provider's rate limit was hit. Wait a minute and try again."
    return f"Something went wrong: {type(exc).__name__}. Check the server logs."


def to_sse(event: dict) -> str:
    return f"event: {event['event']}\ndata: {json.dumps(event['data'], ensure_ascii=False)}\n\n"