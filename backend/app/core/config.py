"""Central configuration.

Every setting is read from environment variables (or the local `backend/.env` file),
so the same code runs on your laptop and on Render without changes.

API KEYS DO NOT GO IN THIS FILE.
Paste them into backend/.env (local) or Render -> Environment (live).
The fields marked "API INTEGRATION POINT" below read them from there.
"""
from functools import lru_cache
from pathlib import Path

from pydantic import field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

BACKEND_DIR = Path(__file__).resolve().parents[2]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=BACKEND_DIR / ".env", env_file_encoding="utf-8", extra="ignore"
    )

    # ---- LLM -------------------------------------------------------------
    llm_provider: str = "groq"                          # "groq" or "openai"

    # API INTEGRATION POINT #1 (required): Groq key -> GROQ_API_KEY in backend/.env
    groq_api_key: str = ""
    # Model IDs change over time; current list: https://console.groq.com/docs/models
    groq_model: str = "openai/gpt-oss-120b"             # writes answers
    groq_grader_model: str = "openai/gpt-oss-20b"       # fast yes/no graders
    groq_reasoning_effort: str = "low"                  # gpt-oss: low | medium | high ("" to omit)

    # API INTEGRATION POINT #3 (optional): OpenAI key -> OPENAI_API_KEY in backend/.env
    openai_api_key: str = ""
    openai_model: str = "gpt-4o-mini"
    openai_grader_model: str = "gpt-4o-mini"
    llm_temperature: float = 0.0

    # ---- Vector store ----------------------------------------------------
    # "auto" = Pinecone when PINECONE_API_KEY is set, otherwise a local FAISS index.
    vector_store: str = "auto"                          # "auto" | "pinecone" | "faiss"

    # API INTEGRATION POINT #8 (recommended for Render): Pinecone key -> PINECONE_API_KEY
    #    Free Starter plan: https://app.pinecone.io. Stores vectors in the cloud AND embeds text there,
    #    so Render runs no embedding model (fixes the memory limit) and uploads survive restarts.
    pinecone_api_key: str = ""
    pinecone_index: str = "ragnarok"                    # created automatically if it doesn't exist
    pinecone_namespace: str = "default"
    pinecone_cloud: str = "aws"                         # free Starter plan: aws / us-east-1
    pinecone_region: str = "us-east-1"
    pinecone_embed_model: str = "multilingual-e5-large" # hosted by Pinecone, 1024 dimensions
    pinecone_embed_dimension: int = 1024

    # ---- Embeddings ------------------------------------------------------
    # "auto" = Pinecone's hosted model when PINECONE_API_KEY is set, otherwise FastEmbed (local).
    embedding_provider: str = "auto"                    # "auto" | "pinecone" | "fastembed" | "openai"
    fastembed_model: str = "BAAI/bge-small-en-v1.5"
    fastembed_cache_dir: Path = BACKEND_DIR / ".cache" / "fastembed"
    # Memory knobs: small batches + 1 thread keep uploads inside Render's free 512 MB
    embed_batch_size: int = 16                          # chunks embedded at once (library default: 256)
    embed_threads: int = 1                              # CPU threads for the embedding model
    index_batch_size: int = 32                          # chunks added to FAISS per step during uploads
    openai_embedding_model: str = "text-embedding-3-small"

    # ---- Web search (fallback) -------------------------------------------
    # API INTEGRATION POINT #2 (recommended): Tavily key -> TAVILY_API_KEY in backend/.env
    tavily_api_key: str = ""
    web_search_results: int = 4

    # ---- YouTube transcripts on cloud servers ------------------------------
    # API INTEGRATION POINT #7 (recommended for Render): Supadata key -> SUPADATA_API_KEY
    #    Free: 100 transcripts/month at https://supadata.ai. Used only when YouTube blocks the server.
    supadata_api_key: str = ""
    supadata_mode: str = "native"                       # native = existing captions (1 credit); auto = AI fallback

    # ---- YouTube proxy (optional alternative to Supadata) -------------------
    # API INTEGRATION POINT #6 (optional): lets Render fetch YouTube transcripts
    webshare_proxy_username: str = ""
    webshare_proxy_password: str = ""
    yt_proxy_url: str = ""                              # or any http(s) proxy URL

    # ---- Self-RAG knobs --------------------------------------------------
    chunk_size: int = 900
    chunk_overlap: int = 150
    retrieval_k: int = 5
    max_retrieval_retries: int = 1   # rewrite_question attempts before the web fallback
    max_revisions: int = 2           # revise_answer attempts when an answer isn't fully supported
    history_turns: int = 12          # recent chat messages given to the LLM (plus the memory summary)

    # ---- LLM knowledge ---------------------------------------------------
    # When nothing in your documents or the web answers a question, let the LLM answer from its
    # own knowledge (clearly labelled). False = say "no reliable answer found" instead.
    allow_general_knowledge: bool = True

    # ---- Chat memory (current conversation) --------------------------------
    memory_window_turns: int = 6     # recent question/answer pairs kept word for word
    memory_ttl_minutes: int = 120    # a chat is forgotten after this long without messages
    memory_max_sessions: int = 500   # oldest chats are dropped beyond this (keeps RAM small)

    # ---- Storage ---------------------------------------------------------
    data_dir: Path = BACKEND_DIR / "data"                # where the FAISS index is written
    seed_docs_dir: Path = BACKEND_DIR / "data" / "docs"  # files indexed on first boot
    seed_on_startup: bool = True

    # ---- API server ------------------------------------------------------
    # API INTEGRATION POINT #5 (deploy): your Vercel URL -> CORS_ORIGINS on Render
    cors_origins: str = "*"
    max_upload_mb: int = 10
    admin_token: str = ""            # if set, uploads need header X-Admin-Token

    @field_validator("groq_api_key", "openai_api_key", "tavily_api_key", "supadata_api_key", "pinecone_api_key",
                     "webshare_proxy_password", "admin_token", mode="before")
    @classmethod
    def _ignore_placeholders(cls, v):
        """Treat the placeholder text from .env.example (e.g. 'paste_your_..._here') as empty."""
        v = (v or "").strip()
        return "" if v.lower().startswith(("paste_", "your_", "<")) else v

    @property
    def use_pinecone(self) -> bool:
        if self.vector_store == "auto":
            return bool(self.pinecone_api_key)
        return self.vector_store == "pinecone"

    @property
    def resolved_embedding_provider(self) -> str:
        if self.embedding_provider == "auto":
            return "pinecone" if self.pinecone_api_key else "fastembed"
        return self.embedding_provider

    @property
    def docs_dir(self) -> Path:
        return self.seed_docs_dir

    @property
    def index_dir(self) -> Path:
        return self.data_dir / "index"

    @property
    def cors_origin_list(self) -> list[str]:
        return [o.strip() for o in self.cors_origins.split(",") if o.strip()]


@lru_cache
def get_settings() -> Settings:
    return Settings()