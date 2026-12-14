"""Short-term (temporal) memory for the current chat.

Each browser tab gets a session ID. For every session we keep:
  - the full transcript (for restoring the chat after a page refresh), capped at MAX_TRANSCRIPT
  - a sliding window of the last `window_turns` question/answer pairs, sent to the LLM word for word
  - a rolling summary of everything older than the window, written by the small grader model

So the LLM always "remembers" the whole conversation, while the prompt stays small.
Memory lives in the server's RAM: it is cleared after `ttl_minutes` of inactivity, when the
user starts a new chat, or when the server restarts.
"""
from __future__ import annotations

import threading
import time
from collections import OrderedDict
from dataclasses import dataclass, field
from typing import Awaitable, Callable

from app.core.logging import get_logger

log = get_logger("memory")

MAX_TRANSCRIPT = 100  # messages kept for display per session

Summarizer = Callable[[str, list[dict]], Awaitable[str]]


@dataclass
class Session:
    messages: list[dict] = field(default_factory=list)  # {"role", "content", optional "meta"}
    summary: str = ""
    summarized_upto: int = 0                             # messages before this index live in `summary`
    updated: float = field(default_factory=time.time)


class ChatMemory:
    def __init__(self, window_turns: int = 6, ttl_minutes: int = 120, max_sessions: int = 500,
                 summarizer: Summarizer | None = None):
        self.window = max(1, window_turns) * 2  # messages (user + assistant per turn)
        self.ttl = ttl_minutes * 60
        self.max_sessions = max_sessions
        self.summarizer = summarizer
        self._sessions: OrderedDict[str, Session] = OrderedDict()
        self._lock = threading.Lock()

    # ------------------------------------------------------------ helpers --
    def _evict(self) -> None:
        now = time.time()
        for sid in [k for k, s in self._sessions.items() if now - s.updated > self.ttl]:
            del self._sessions[sid]
        while len(self._sessions) > self.max_sessions:
            self._sessions.popitem(last=False)  # least recently used

    def _get(self, sid: str, create: bool = False) -> Session | None:
        with self._lock:
            self._evict()
            s = self._sessions.get(sid)
            if s is None and create:
                s = self._sessions[sid] = Session()
            if s is not None:
                self._sessions.move_to_end(sid)
            return s

    # --------------------------------------------------------------- API --
    def history(self, sid: str) -> list[dict]:
        """What the LLM sees: the summary of older turns + the recent window."""
        s = self._get(sid)
        if s is None:
            return []
        recent = [{"role": m["role"], "content": m["content"]} for m in s.messages[s.summarized_upto:]]
        if s.summary:
            return [{"role": "system", "content": f"Summary of the earlier conversation: {s.summary}"}] + recent
        return recent

    def transcript(self, sid: str) -> list[dict]:
        s = self._get(sid)
        return list(s.messages) if s else []

    def add_turn(self, sid: str, question: str, answer: str, meta: dict | None = None) -> None:
        s = self._get(sid, create=True)
        with self._lock:
            s.messages.append({"role": "user", "content": question})
            s.messages.append({"role": "assistant", "content": answer, "meta": meta or {}})
            s.updated = time.time()
            overflow = len(s.messages) - MAX_TRANSCRIPT
            if overflow > 0:  # drop the oldest messages (already summarized)
                s.messages = s.messages[overflow:]
                s.summarized_upto = max(0, s.summarized_upto - overflow)

    async def compact(self, sid: str) -> None:
        """Folds turns that fell out of the window into the rolling summary."""
        s = self._get(sid)
        if s is None or len(s.messages) - s.summarized_upto <= self.window:
            return
        cut = len(s.messages) - self.window
        old = [{"role": m["role"], "content": m["content"]} for m in s.messages[s.summarized_upto:cut]]
        try:
            summary = await self.summarizer(s.summary, old) if self.summarizer else ""
        except Exception as exc:
            log.warning("Summarizing memory failed: %s", exc)
            summary = ""
        if not summary:  # fallback: keep a trimmed plain-text record
            summary = (s.summary + " " + " ".join(f"{m['role']}: {m['content'][:200]}" for m in old)).strip()[-3000:]
        with self._lock:
            s.summary = summary
            s.summarized_upto = cut

    def clear(self, sid: str) -> None:
        with self._lock:
            self._sessions.pop(sid, None)

    def __len__(self) -> int:
        return len(self._sessions)