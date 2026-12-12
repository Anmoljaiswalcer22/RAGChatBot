"""Conditional edges: the decisions between nodes (dotted arrows in the diagram).

    decide_retrieval ─► generate_direct            (small talk)
                     └► retrieve                   (everything else)

    is_relevant      ─► generate_from_context      (found relevant docs)
                     └► web_fallback               (nothing relevant, web not tried yet)
                     └► no_answer_found            (nothing relevant anywhere)

    is_sup           ─► accept_answer              (fully supported, or revision budget used up)
                     └► revise_answer ─► is_sup    (hallucination loop)

    is_use           ─► END                        (useful answer)
                     └► rewrite_question           (retry local retrieval once)
                     └► web_fallback               (then try the web)
                     └► no_answer_found            (out of options)
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

from app.graph.state import GraphState


@dataclass
class Router:
    web_available: Callable[[], bool]
    max_retrieval_retries: int = 1   # rewrite_question attempts
    max_revisions: int = 2           # revise_answer attempts per draft

    def _can_use_web(self, state: GraphState) -> bool:
        return self.web_available() and not state.get("web_used")

    def after_decide(self, state: GraphState) -> str:
        return "retrieve" if state["need_retrieval"] else "generate_direct"

    def after_is_relevant(self, state: GraphState) -> str:
        if state.get("documents"):
            return "generate_from_context"
        if self._can_use_web(state):
            return "web_fallback"
        return "no_answer_found"

    def after_is_sup(self, state: GraphState) -> str:
        if state["support"] == "fully" or state.get("revisions", 0) >= self.max_revisions:
            return "accept_answer"
        return "revise_answer"

    def after_is_use(self, state: GraphState) -> str:
        if state["useful"]:
            return "END"
        if state.get("retrieval_retries", 0) < self.max_retrieval_retries and not state.get("web_used"):
            return "rewrite_question"
        if self._can_use_web(state):
            return "web_fallback"
        return "no_answer_found"
