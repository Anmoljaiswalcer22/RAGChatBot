"""Boots the real FastAPI app with fake LLMs/embeddings, for offline UI testing.

    python -m tests.fake_server   (from backend/)  →  http://127.0.0.1:8765
"""
import os
import tempfile
import time

os.environ.setdefault("DATA_DIR", tempfile.mkdtemp())
os.environ.setdefault("GROQ_API_KEY", "fake")
os.environ.setdefault("TAVILY_API_KEY", "fake")

import uvicorn  # noqa: E402
from langchain_core.embeddings import DeterministicFakeEmbedding  # noqa: E402

from app.core import llm as llm_mod  # noqa: E402
from app.vectorstore import store  # noqa: E402
from tests.fakes import ScriptedChatModel  # noqa: E402
from tests.test_graph import main_llm  # noqa: E402

store.get_embeddings = lambda: DeterministicFakeEmbedding(size=32)
_sup = {"n": 0}


def grader(p: str) -> str:
    if "decide whether a question needs" in p:
        latest = p.lower().split("latest message:")[-1]
        return '{"retrieve": "no"}' if ("hello" in latest or "recursion" in latest) else '{"retrieve": "yes"}'
    if "grade retrieved passages" in p:
        return '{"relevant": [1, 2]}'
    if "supported by the given context" in p:
        _sup["n"] += 1  # first draft "partially" → shows the revise loop in the UI
        return '{"support": "partially"}' if _sup["n"] % 2 == 1 else '{"support": "fully"}'
    return '{"useful": "yes"}'


llm_mod.get_llm = lambda: ScriptedChatModel(responder=main_llm, calls=[])
llm_mod.get_grader_llm = lambda: ScriptedChatModel(responder=grader, calls=[])

_orig = ScriptedChatModel._stream


def _slow(self, *a, **k):  # slow the fake stream so streaming is visible
    for c in _orig(self, *a, **k):
        time.sleep(0.03)
        yield c


ScriptedChatModel._stream = _slow

if __name__ == "__main__":
    from app.main import app
    uvicorn.run(app, host="127.0.0.1", port=8765, log_level="warning")
