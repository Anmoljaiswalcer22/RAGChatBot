from fastapi import APIRouter, HTTPException, Path
from fastapi.responses import StreamingResponse

from app.api.deps import chat_service, memory
from app.api.schemas import SESSION_ID, ChatRequest
from app.core.llm import LLMConfigError
from app.services.chat_service import to_sse

router = APIRouter(prefix="/api", tags=["chat"])


@router.post("/chat")
async def chat(req: ChatRequest):
    """Non-streaming: returns the whole answer as JSON (handy for testing/curl)."""
    try:
        return await chat_service.answer(req.question, [m.model_dump() for m in req.history], req.session_id)
    except LLMConfigError as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@router.post("/chat/stream")
async def chat_stream(req: ChatRequest):
    """Streaming: Server-Sent Events with the Self-RAG trace and answer tokens."""
    history = [m.model_dump() for m in req.history]

    async def events():
        async for ev in chat_service.stream(req.question, history, req.session_id):
            yield to_sse(ev)

    return StreamingResponse(
        events(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


@router.get("/chat/{session_id}/history")
async def chat_history(session_id: str = Path(pattern=SESSION_ID)):
    """The current chat's messages, so the UI can restore them after a page refresh."""
    return {"messages": memory.transcript(session_id)}


@router.delete("/chat/{session_id}")
async def clear_chat(session_id: str = Path(pattern=SESSION_ID)):
    """Forget this chat (the "New chat" button)."""
    memory.clear(session_id)
    return {"status": "cleared"}