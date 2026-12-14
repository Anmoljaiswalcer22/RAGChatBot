from typing import Literal

from pydantic import BaseModel, Field


class ChatMessage(BaseModel):
    role: Literal["user", "assistant"]
    content: str = Field(max_length=8000)


SESSION_ID = r"^[A-Za-z0-9_-]{8,64}$"


class ChatRequest(BaseModel):
    question: str = Field(min_length=1, max_length=2000)
    # With a session_id the server remembers the conversation; otherwise pass `history` yourself.
    session_id: str | None = Field(default=None, pattern=SESSION_ID)
    history: list[ChatMessage] = Field(default_factory=list, max_length=40)


class YouTubeRequest(BaseModel):
    url: str = Field(min_length=5, max_length=300)


class IngestResponse(BaseModel):
    source: str
    chunks_added: int
    total_chunks: int