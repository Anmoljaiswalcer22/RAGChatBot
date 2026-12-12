from fastapi import Header, HTTPException

from app.core.config import get_settings
from app.graph.builder import build_default_graph
from app.services.chat_service import ChatService

chat_service = ChatService(build_default_graph)


def require_admin(x_admin_token: str | None = Header(default=None)) -> None:
    """Protects write endpoints when ADMIN_TOKEN is set (recommended for public demos)."""
    token = get_settings().admin_token
    if token and x_admin_token != token:
        raise HTTPException(status_code=401, detail="Uploads are locked on this demo. Admin token required.")
