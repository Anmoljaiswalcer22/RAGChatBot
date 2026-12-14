from fastapi import Header, HTTPException

from app.core.config import get_settings
from app.graph.builder import build_default_graph
from app.services.chat_service import ChatService
from app.services.memory import ChatMemory


async def _summarize(summary: str, messages: list[dict]) -> str:
    """Rolling summary of older chat turns, written by the small grader model."""
    from langchain_core.output_parsers import StrOutputParser

    from app.core.llm import get_grader_llm
    from app.graph.prompts import SUMMARIZE_MEMORY

    text = "\n".join(f"{m['role']}: {m['content'][:1500]}" for m in messages)
    chain = SUMMARIZE_MEMORY | get_grader_llm() | StrOutputParser()
    return (await chain.ainvoke({"summary": summary or "(none)", "messages": text})).strip()


_s = get_settings()
memory = ChatMemory(window_turns=_s.memory_window_turns, ttl_minutes=_s.memory_ttl_minutes,
                    max_sessions=_s.memory_max_sessions, summarizer=_summarize)
chat_service = ChatService(build_default_graph, memory)


def require_admin(x_admin_token: str | None = Header(default=None)) -> None:
    """Protects write endpoints when ADMIN_TOKEN is set (recommended for public demos)."""
    token = get_settings().admin_token
    if token and x_admin_token != token:
        raise HTTPException(status_code=401, detail="Uploads are locked on this demo. Admin token required.")