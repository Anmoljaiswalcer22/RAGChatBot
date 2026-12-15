# ⚡ RAGnarok: Adaptive Self-RAG Chatbot

**A chatbot that retrieves, verifies and revises its own answers before replying.**

🔗 **Live Demo:** [Live Link](https://ragnarok-api-vpwb.onrender.com/) · 💻 **GitHub:** [your-repo-link](https://github.com/Anmoljaiswalcer22/RAGChatBot)

---

## 📖 About

Standard RAG pipelines retrieve documents once and trust whatever comes back, which is where hallucinations creep in.
RAGnarok is built on the **Self-RAG** approach: it reflects on its own work at three checkpoints and changes course
when something is wrong.

1. **Is the retrieved context relevant?** Irrelevant chunks are filtered out.
2. **Is the answer supported by the sources?** Unsupported claims are revised and re-checked.
3. **Is the answer actually useful?** If not, the system retries with a better query or falls back to the web.

If nothing works, it says so honestly instead of making something up.

## ✨ Features

- **13-node Self-RAG pipeline** in LangGraph with conditional routing
- **Adaptive retrieval:** skips the vector search for greetings and small talk
- **Hallucination-mitigation loop:** answers not fully supported by sources are revised (up to 2×)
- **Retry-then-fallback:** rewrites weak queries locally, then escalates to web search only when needed
- **Multi-source knowledge base:** PDFs, YouTube transcripts and web results in one FAISS index
- **Citations:** page numbers for PDFs, clickable timestamps for YouTube videos, links for web results
- **Streaming answers** with a live trace of every reasoning step
- **Conversation memory:** follow-up questions are understood in context

## 🧠 Architecture

```mermaid
flowchart TD
    S([__start__]) --> D[decide_retrieval]
    D -.-> GD[generate_direct]
    D -.-> R[retrieve]
    GD --> U[is_use]
    R --> REL[is_relevant]
    REL -.-> G[generate_from_context]
    REL -. web_fallback .-> RW[rewrite_query_for_web]
    REL -.-> N[no_answer_found]
    RW --> W[web_search] --> REL
    G --> SUP[is_sup]
    SUP -.-> REV[revise_answer] --> SUP
    SUP -.-> A[accept_answer] --> U
    U -. END .-> E([__end__])
    U -.-> RQ[rewrite_question] --> R
    U -. web_fallback .-> RW
    U -.-> N
    N --> E
```

### Nodes

| Node | Role |
|---|---|
| `decide_retrieval` | Decides whether the question needs documents; turns follow-ups into standalone questions |
| `generate_direct` | Answers small talk without retrieval |
| `retrieve` | Top-k similarity search in FAISS |
| `is_relevant` | **ISREL**: keeps only chunks relevant to the question |
| `generate_from_context` | Writes the answer from the retrieved context with inline citations |
| `is_sup` | **ISSUP**: checks if the answer is fully, partially or not supported |
| `revise_answer` | Removes unsupported claims from the answer |
| `accept_answer` | Attaches citations to the final answer |
| `is_use` | **ISUSE**: checks if the answer actually resolves the question |
| `rewrite_question` | Rewrites the query for a better local search |
| `rewrite_query_for_web` | Turns the question into a concise web search query |
| `web_search` | Fetches web results via Tavily |
| `no_answer_found` | Returns an honest "no reliable answer" message |

### Decision logic

| After | Condition | Next step |
|---|---|---|
| `decide_retrieval` | Small talk / needs documents | `generate_direct` / `retrieve` |
| `is_relevant` | Relevant chunks found | `generate_from_context` |
| | None relevant, web not tried | `web_fallback` |
| | None relevant anywhere | `no_answer_found` |
| `is_sup` | Fully supported (or 2 revisions used) | `accept_answer` |
| | Partially / not supported | `revise_answer` |
| `is_use` | Useful | `END` |
| | Not useful, retry available | `rewrite_question` |
| | Not useful, web not tried | `web_fallback` |
| | Out of options | `no_answer_found` |

Retry and revision budgets guarantee the graph always terminates.

### System overview

```mermaid
flowchart LR
    subgraph Sources
        P[PDF files]
        Y[YouTube videos]
        T[Text / Markdown]
    end
    subgraph Ingestion
        L[Loaders] --> C[Chunking] --> EM[FastEmbed embeddings]
    end
    P & Y & T --> L
    EM --> F[(FAISS index)]
    UI[Chat UI] <-->|SSE streaming| API[FastAPI]
    API <--> G[LangGraph Self-RAG]
    G <--> F
    G <--> LLM[Groq LLMs]
    G <--> WS[Tavily web search]
```

## 🛠️ Tech Stack

| Layer | Tools |
|---|---|
| Orchestration | LangGraph, LangChain |
| LLMs | Groq (`openai/gpt-oss-120b` for answers, `openai/gpt-oss-20b` for graders) |
| Vector store | FAISS |
| Embeddings | FastEmbed (`BAAI/bge-small-en-v1.5`) |
| Web search | Tavily API |
| YouTube transcripts | youtube-transcript-api, Supadata API |
| PDF parsing | pypdf |
| Backend | FastAPI, Server-Sent Events |
| Frontend | HTML, CSS, JavaScript |
| Testing & CI | pytest, GitHub Actions |
| Deployment | Render (backend), Vercel (frontend) |

## 📂 Project Structure

```
ragnarok/
├── backend/
│   ├── app/
│   │   ├── graph/          # Self-RAG: state, prompts, nodes, edges, builder
│   │   ├── ingestion/      # loaders, chunking, ingestion pipeline
│   │   ├── vectorstore/    # FAISS manager
│   │   ├── tools/          # web search
│   │   ├── services/       # graph runner + streaming
│   │   ├── api/            # chat and ingestion endpoints
│   │   └── core/           # config, LLM and embedding factories
│   ├── scripts/            # CLI ingestion, graph diagram
│   ├── data/docs/          # default knowledge base
│   └── tests/              # offline tests for every graph path
├── frontend/               # chat UI
└── render.yaml             # deployment config
```
