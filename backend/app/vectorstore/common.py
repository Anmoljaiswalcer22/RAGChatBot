"""Helpers shared by the FAISS and Pinecone stores."""


def source_name(meta: dict) -> str:
    """The name shown in the sources list: file name for documents, video URL for YouTube."""
    if meta.get("source_type") == "youtube":
        return str(meta.get("source", "")).split("&t=")[0]
    if meta.get("source_type") == "pdf":
        return str(meta.get("title") or meta.get("source", "document"))
    return str(meta.get("source") or meta.get("title") or "document")