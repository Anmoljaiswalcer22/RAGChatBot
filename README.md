# ⚡ RAGnarok: Adaptive Self-RAG Chatbot

A modified **Self-RAG** chatbot that adaptively retrieves, verifies and revises its own answers.
It is built as a **13-node LangGraph pipeline** with Self-RAG reflection graders (`is_relevant`, `is_sup`, `is_use`),
a **hallucination-mitigation loop** and a **retry-then-fallback** strategy that uses web search only when local context is weak.
PDFs, YouTube transcripts and web results all flow into one **FAISS** index, so answers stay grounded and cited.

**Live demo:** `https://<your-app>.vercel.app` · **API:** `https://<your-api>.onrender.com/docs`

---

## ✨ Features

| Feature | Where in the code |
|---|---|
| 13-node Self-RAG graph in LangGraph with conditional routing | `backend/app/graph/builder.py`, `edges.py` |
| **Adaptive retrieval**: `decide_retrieval` skips search for small talk | `nodes.py → decide_retrieval` |
| **Reflection graders** from the Self-RAG paper: `is_relevant`, `is_sup`, `is_use` | `nodes.py`, `prompts.py` |
| **Hallucination-mitigation loop**: unsupported answers go through `revise_answer` (up to 2×) | `edges.py → after_is_sup` |
| **Retry-then-fallback**: `rewrite_question` retries locally, then `web_fallback` → web search | `edges.py → after_is_use`, `after_is_relevant` |
| Honest failure: `no_answer_found` instead of guessing | `nodes.py → no_answer_found` |
| PDF (page citations) + YouTube (timestamp citations) + web, all in FAISS | `backend/app/ingestion/`, `vectorstore/` |
| Streaming answers + live reflection trace in the UI | `services/chat_service.py`, `frontend/app.js` |
| Chat history: follow-ups are rewritten into standalone questions | `decide_retrieval` |
| Offline tests for every path in the diagram + GitHub Actions CI | `backend/tests/` |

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
Regenerate this diagram from the code any time with `python -m scripts.draw_graph`.

| Node | What it does |
|---|---|
| `decide_retrieval` | Small LLM decides if the question needs documents (no for "hi", "thanks") and turns follow-ups into standalone questions |
| `generate_direct` | Answers small talk without retrieval |
| `retrieve` | Top-5 similarity search in FAISS |
| `is_relevant` | **ISREL**: grades each chunk and keeps only relevant ones |
| `generate_from_context` | Writes the answer from numbered context with `[n]` citations |
| `is_sup` | **ISSUP**: is the answer *fully*, *partially* or *not* supported by the context? |
| `revise_answer` | Rewrites the answer to remove unsupported claims (hallucination loop, max 2) |
| `accept_answer` | Attaches citations (and a caveat if support is still incomplete) |
| `is_use` | **ISUSE**: does the answer actually resolve the question? |
| `rewrite_question` | Retry: rewrites the query for better vector search (max 1) |
| `rewrite_query_for_web` → `web_search` | Fallback: a short Google-style query → Tavily |
| `no_answer_found` | Says honestly that no reliable answer exists |

**Decisions (dotted arrows):**
- `is_relevant`: relevant chunks → generate · none + web unused → `web_fallback` · otherwise → `no_answer_found`
- `is_sup`: fully supported (or 2 revisions used) → accept · otherwise → revise
- `is_use`: useful → END · not useful → `rewrite_question` (once) → `web_fallback` → `no_answer_found`

## 🗂️ Project structure

```
ragnarok/
├── backend/
│   ├── app/
│   │   ├── main.py                 # FastAPI app (also serves the frontend)
│   │   ├── core/                   # config, logging, LLM + embedding factories
│   │   ├── ingestion/              # loaders (PDF/YouTube/text), chunking, pipeline
│   │   ├── vectorstore/store.py    # FAISS manager (persisted, thread-safe)
│   │   ├── tools/web_search.py     # Tavily fallback
│   │   ├── graph/                  # ⭐ Self-RAG: state, prompts, nodes, edges, builder
│   │   ├── services/chat_service.py# runs the graph, streams events (SSE)
│   │   └── api/                    # routes: chat, ingest, schemas
│   ├── scripts/ingest.py           # CLI to build the index
│   ├── scripts/draw_graph.py       # prints the architecture diagram from the code
│   ├── data/docs/                  # files indexed automatically on first boot
│   ├── tests/                      # offline tests with fake LLMs
│   ├── requirements.txt
│   └── .env.example                # 🔌 API key slots (copy to .env)
├── frontend/                       # static chat UI (HTML/CSS/JS, no build step)
│   ├── index.html  styles.css  app.js
│   ├── config.js                   # 🔌 backend URL slot (for Vercel)
│   └── vendor/                     # marked + DOMPurify (bundled, no CDN)
├── render.yaml                     # Render Blueprint (backend)
└── .github/workflows/tests.yml     # CI
```

**Tech stack:** Python 3.12 · FastAPI · LangGraph · LangChain · FAISS · FastEmbed (`bge-small-en-v1.5`) ·
Groq (`llama-3.3-70b-versatile` + `llama-3.1-8b-instant`) · Tavily · vanilla JS frontend.

---

# 🚀 Step-by-step: from zero to live

You'll do this in five parts: **A** API keys, **B** run locally, **C** push to GitHub,
**D** deploy the backend on Render, **E** deploy the frontend on Vercel.

> **Why Render + Vercel?** The backend keeps a FAISS index in memory, runs an embedding model and streams
> long multi-step responses. That needs a long-running server (Render). Vercel's serverless functions have
> short time limits and no persistent memory, so they're a poor fit for the backend but perfect for the static frontend.
> (The Render service also serves the frontend, so Part E is optional. It gives you a faster-loading `vercel.app` link.)

## Part A: API integration (get the keys and know where they go) (5 min)

The project has **5 marked API integration points**. Every one is a blank slot (`paste_your_..._here` or `""`)
labelled `🔌 API INTEGRATION POINT #n`, so you can find them all with your editor's search.

| # | What | Required? | Where you paste it (local) | Where you paste it (live) | Where the code uses it |
|---|---|---|---|---|---|
| **1** | Groq API key | ✅ Yes | `backend/.env` → `GROQ_API_KEY=` | Render → Environment → `GROQ_API_KEY` | `app/core/llm.py` |
| **2** | Tavily API key | ⭐ Recommended | `backend/.env` → `TAVILY_API_KEY=` | Render → Environment → `TAVILY_API_KEY` | `app/tools/web_search.py` |
| **3** | OpenAI API key | Optional (alternative to Groq) | `backend/.env` → `OPENAI_API_KEY=` + `LLM_PROVIDER=openai` | Render → Environment | `app/core/llm.py` |
| **4** | Backend URL for the frontend | Only for Vercel | leave `""` | `frontend/config.js` → `RAGNAROK_API_URL` | `frontend/app.js` |
| **5** | Allowed frontend URL (CORS) | Only for Vercel | leave `*` | Render → Environment → `CORS_ORIGINS` | `app/main.py` |

> ⚠️ **Keys go in `.env` / Render, never directly in `.py` or `.js` files.** Anything in code ends up public on
> GitHub, and bots scrape leaked keys within minutes. `config.py` reads the slots for you, and `.gitignore`
> keeps `.env` off GitHub.

### Step A1: Get the Groq key (#1)
1. Open <https://console.groq.com/keys> and sign in with Google or GitHub.
2. Click **Create API Key**, name it `ragnarok`, then **Submit**.
3. Copy the key (starts with `gsk_`). It's shown only once, so save it in a notes app for now.

### Step A2: Get the Tavily key (#2)
1. Open <https://app.tavily.com> and sign up (free plan: 1,000 searches/month).
2. Your key is on the dashboard (starts with `tvly-`). Copy it.
3. Skip this step and the app still works; the `web_fallback` path just goes straight to `no_answer_found`.

### Step A3 (optional): OpenAI key (#3)
Only if you'd rather use OpenAI: <https://platform.openai.com/api-keys> → **Create new secret key** (paid, needs billing).

### Step A4: Plug the keys in
You'll do this in **Part B, step 4** (local) and **Part D, step 3** (Render). Points #4 and #5 come in **Part E**.

### Checklist
- [ ] `GROQ_API_KEY` in `backend/.env` (local) **and** in Render
- [ ] `TAVILY_API_KEY` in `backend/.env` (local) **and** in Render
- [ ] `frontend/config.js` has your Render URL (only if using Vercel)
- [ ] `CORS_ORIGINS` on Render = your Vercel URL (only if using Vercel)
- [ ] Health check shows `"llm_configured": true` and `"web_search": true`

## Part B: Run it on your computer (10 min)

**Prerequisites:** [Python 3.12](https://www.python.org/downloads/) (3.11–3.13 work) and [Git](https://git-scm.com/downloads).
Check with `python --version` and `git --version`.

**1. Open a terminal in the project folder** (unzip it first if needed):
```bash
cd ragnarok/backend
```

**2. Create and activate a virtual environment:**
```bash
# Windows (PowerShell)
python -m venv .venv
.venv\Scripts\Activate.ps1
# If PowerShell blocks it, run once:  Set-ExecutionPolicy -Scope CurrentUser RemoteSigned

# macOS / Linux
python3 -m venv .venv
source .venv/bin/activate
```
Your prompt should now start with `(.venv)`.

**3. Install dependencies:**
```bash
pip install -r requirements.txt
```

**4. Add your keys (🔌 integration points #1 and #2):**
```bash
# Windows
copy .env.example .env
# macOS / Linux
cp .env.example .env
```
Open `backend/.env` in any editor (VS Code, Notepad) and replace the placeholders:
```diff
- GROQ_API_KEY=paste_your_groq_api_key_here
+ GROQ_API_KEY=gsk_xxxxxxxxxxxxxxxxxxxxxxxx
- TAVILY_API_KEY=paste_your_tavily_api_key_here
+ TAVILY_API_KEY=tvly-xxxxxxxxxxxxxxxxxxxxxxxx
```
No quotes, no spaces around `=`. Save the file.

**5. Build the index** (downloads the ~130 MB embedding model the first time):
```bash
python -m scripts.ingest
```
You should see `Added 8 chunks...`. To add your own files now:
```bash
python -m scripts.ingest --file "C:\path\to\paper.pdf"
python -m scripts.ingest --youtube "https://www.youtube.com/watch?v=VIDEO_ID"
```

**6. Start the server:**
```bash
uvicorn app.main:app --reload
```

**7. Open <http://localhost:8000>.** The status pill should be green. Try a suggested question, then upload a PDF.
API docs are at <http://localhost:8000/docs>.

**8. (Optional) run the tests:**
```bash
pip install -r requirements-dev.txt
python -m pytest -q
```

## Part C: Push to GitHub (5 min)

**1.** Go to <https://github.com/new> → Repository name `ragnarok` → **Public** → *don't* add a README → **Create repository**.

**2.** In a terminal at the **project root** (the `ragnarok/` folder, not `backend/`):
```bash
cd ..            # if you're still inside backend/
git init
git add .
git status       # ⚠️ make sure .env is NOT listed. .gitignore excludes it
git commit -m "RAGnarok: adaptive Self-RAG chatbot"
git branch -M main
git remote add origin https://github.com/<your-username>/ragnarok.git
git push -u origin main
```
If Git asks for a password, use a **Personal Access Token** (GitHub → Settings → Developer settings →
Personal access tokens → Tokens (classic) → Generate, with the `repo` scope) instead of your account password.

**3.** Refresh the repo page. You'll see your code, and the **Actions** tab will run the tests automatically ✅.

## Part D: Deploy the backend on Render (10 min)

**1.** Go to <https://dashboard.render.com> → sign up **with GitHub** → allow access to the `ragnarok` repo.

**2.** Click **New + → Blueprint** → select your `ragnarok` repo. Render reads `render.yaml` and shows a
service called `ragnarok-api`.

**3.** It will ask for the secret values (🔌 integration points #1 and #2 on the live server):
- `GROQ_API_KEY` → your Groq key
- `TAVILY_API_KEY` → your Tavily key
- `ADMIN_TOKEN` → make up a password (e.g. `my-secret-123`). This stops strangers uploading files to your public demo.
  Leave it empty if you want anyone to be able to upload.

**4.** Click **Apply**. The first build takes ~5–8 minutes (it installs packages, downloads the embedding model
and builds the FAISS index from `backend/data/docs`). Watch the **Logs** tab.

**5.** When it says **Live**, open `https://ragnarok-api-xxxx.onrender.com/api/health`. You should see
`"status":"ok"` and `"llm_configured":true`. Open the root URL and the full app works there already. 🎉

> **Free tier notes:** the service sleeps after ~15 minutes without traffic and takes ~1 minute to wake
> (the UI shows "Waking up the server…"). The disk is temporary: files uploaded through the UI are lost on
> restart or redeploy. To keep documents **permanently**, put them in `backend/data/docs/`, commit and push.
> Render rebuilds and indexes them automatically.

<details>
<summary>Prefer to set it up manually instead of using the Blueprint?</summary>

New + → **Web Service** → pick the repo, then set:
- **Runtime:** Python 3 · **Instance type:** Free
- **Build command:** `pip install -r backend/requirements.txt && cd backend && python -m scripts.ingest --if-empty`
- **Start command:** `cd backend && uvicorn app.main:app --host 0.0.0.0 --port $PORT`
- **Health check path:** `/api/health`
- **Environment variables:** `PYTHON_VERSION=3.12.8`, `GROQ_API_KEY`, `TAVILY_API_KEY`, `ADMIN_TOKEN`, `CORS_ORIGINS=*`
</details>

## Part E: Deploy the frontend on Vercel (5 min)

**1. 🔌 Integration point #4:** edit `frontend/config.js` and put in your Render URL (no trailing slash):
```js
window.RAGNAROK_API_URL = "https://ragnarok-api-xxxx.onrender.com";
```
Commit and push:
```bash
git add frontend/config.js
git commit -m "Point frontend at Render API"
git push
```
(The Render-hosted copy keeps working too, since the frontend and API are on the same domain there.)

**2.** Go to <https://vercel.com/new> → sign in **with GitHub** → **Import** the `ragnarok` repo.

**3.** On the configure screen:
- **Root Directory:** click *Edit* → choose `frontend`
- **Framework Preset:** `Other`
- Leave build/output settings empty → **Deploy**

**4.** In ~30 seconds you get `https://ragnarok-xxxx.vercel.app`. Open it and the status pill should turn green
(give the Render server a minute if it was asleep).

**5. 🔌 Integration point #5, lock down CORS:** in Render → `ragnarok-api` → **Environment** → set
`CORS_ORIGINS=https://ragnarok-xxxx.vercel.app` → **Save** (it redeploys). Now only your frontend can call the API.

**6.** Put the links on your resume: **Live Demo** → your Vercel URL, **GitHub** → your repo URL.
Every `git push` to `main` now redeploys both automatically.

---

## 📚 Adding knowledge

| Method | Persists on Render? | How |
|---|---|---|
| Commit files to `backend/data/docs/` | ✅ Yes | Add PDF/TXT/MD, push. Indexed at build time |
| Upload in the UI (sidebar) | ❌ Until restart | Drag a PDF in, or paste a YouTube URL |
| CLI locally | Local only | `python -m scripts.ingest --file x.pdf` |

To rebuild the index from scratch locally: `python -m scripts.ingest --reset`.

## 📡 API endpoints

| Method | Endpoint | Description |
|---|---|---|
| `GET` | `/api/health` | Status, chunk count, whether keys are configured |
| `POST` | `/api/chat` | `{"question", "history"}` → full JSON answer |
| `POST` | `/api/chat/stream` | Same, as Server-Sent Events: `step`, `token`, `reset`, `final`, `error` |
| `POST` | `/api/ingest/file` | multipart `file` (PDF/TXT/MD) · needs `X-Admin-Token` if set |
| `POST` | `/api/ingest/youtube` | `{"url"}` · needs `X-Admin-Token` if set |
| `GET` | `/api/sources` | Indexed sources and chunk counts |
| `DELETE` | `/api/sources` | Clear the index · needs `X-Admin-Token` if set |

Interactive docs: `/docs`.

```bash
curl -X POST https://<your-api>.onrender.com/api/chat \
  -H "Content-Type: application/json" \
  -d '{"question": "What is Self-RAG?"}'
```

## ⚙️ Configuration

All settings are environment variables (see `backend/.env.example`). API keys are covered in **Part A**.

| Variable | Default | Meaning |
|---|---|---|
| `LLM_PROVIDER` | `groq` | `groq` or `openai` |
| `GROQ_MODEL` / `GROQ_GRADER_MODEL` | `llama-3.3-70b-versatile` / `llama-3.1-8b-instant` | answer model / grader model |
| `EMBEDDING_PROVIDER` | `fastembed` | `fastembed` (local) or `openai` |
| `RETRIEVAL_K` | `5` | chunks retrieved per search |
| `MAX_RETRIEVAL_RETRIES` | `1` | `rewrite_question` attempts before `web_fallback` |
| `MAX_REVISIONS` | `2` | `revise_answer` attempts before accepting with a caveat |
| `CHUNK_SIZE` / `CHUNK_OVERLAP` | `900` / `150` | chunking strategy |
| `CORS_ORIGINS` | `*` | comma-separated allowed frontend URLs |
| `ADMIN_TOKEN` | empty | if set, uploads require header `X-Admin-Token` |

If you change `EMBEDDING_PROVIDER` or the embedding model, delete `backend/data/index/` and re-ingest.

## 🛠️ Troubleshooting

| Problem | Fix |
|---|---|
| Status pill says **LLM key missing** | Integration point #1 isn't filled: check `GROQ_API_KEY` in `backend/.env` (no quotes, placeholder replaced) or Render → Environment, then restart the server |
| Health shows `"web_search": false` | Integration point #2 (`TAVILY_API_KEY`) is empty or still the placeholder |
| **Waking up the server…** for a while | Normal on Render free tier after idling; wait ~60 s |
| Frontend on Vercel shows **Server unreachable** | Check `frontend/config.js` has the exact Render URL and `CORS_ORIGINS` includes your Vercel URL |
| **Rate limit** error | Groq's free tier limits requests per minute; each question uses ~5–8 LLM calls. Wait a minute |
| YouTube: *Could not fetch transcript* | Captions may be off, or YouTube blocks cloud server IPs (common on Render). Ingest the video locally, or save the transcript as a `.txt` in `backend/data/docs/` and push |
| PDF: *No extractable text* | It's a scanned image PDF; run OCR on it first |
| Render build fails on memory / instance restarts | Free tier has 512 MB RAM. Set `EMBEDDING_PROVIDER=openai` + `OPENAI_API_KEY` to skip the local model, or upgrade to Starter |
| `git push` rejected for password | Use a GitHub Personal Access Token as the password |
| PowerShell won't activate venv | `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned` |

## 🎤 Talking points for interviews

- **Why Self-RAG over plain RAG?** Plain RAG always retrieves and trusts whatever comes back. Here the model
  reflects at three checkpoints, like the Self-RAG paper's reflection tokens: **ISREL** (are these chunks relevant?),
  **ISSUP** (is the answer supported?) and **ISUSE** (does it actually help?). Each checkpoint can change the path.
- **Adaptive retrieval:** `decide_retrieval` skips the vector search for small talk, saving latency and tokens.
- **Hallucination mitigation:** partially supported answers aren't thrown away. `revise_answer` edits out the
  unsupported claims, and `is_sup` re-checks them, up to 2 times.
- **Retry-then-fallback:** an unhelpful answer first triggers a local query rewrite; only if that fails does the
  graph spend a web search. If everything fails, it says so (`no_answer_found`) instead of guessing.
- **Bounded loops:** retry and revision budgets guarantee the graph always terminates.
- **Cost/latency:** graders use a small 8B model; only answer writing uses the 70B model.
- **Testability:** LLMs, retriever and web search are injected, so every arrow in the diagram has an offline unit test.
