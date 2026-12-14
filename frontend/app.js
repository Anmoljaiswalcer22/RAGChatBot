// RAGnarok frontend: plain JavaScript, no build step.
const API = (window.RAGNAROK_API_URL || "").replace(/\/$/, "");
const $ = (id) => document.getElementById(id);

function newSessionId() {
  try { return crypto.randomUUID().replace(/-/g, ""); }
  catch { return Math.random().toString(36).slice(2) + Date.now().toString(36); }
}
function loadSessionId() {
  try {
    let id = sessionStorage.getItem("ragnarok_session");
    if (!id) { id = newSessionId(); sessionStorage.setItem("ragnarok_session", id); }
    return id;
  } catch { return newSessionId(); }  // storage blocked: memory still works until reload
}

const state = {
  sessionId: loadSessionId(),
  busy: false,
  uploadsLocked: false,
};

const STEP_LABELS = {
  decide_retrieval: "decide",
  generate_direct: "direct",
  retrieve: "retrieve",
  is_relevant: "isREL",
  generate_from_context: "generate",
  is_sup: "isSUP",
  revise_answer: "revise",
  accept_answer: "accept",
  is_use: "isUSE",
  rewrite_question: "rewrite",
  rewrite_query_for_web: "web query",
  web_search: "web",
  no_answer_found: "no answer",
};

// ------------------------------------------------------------ helpers --
function adminHeaders() {
  const t = $("adminToken").value.trim();
  return t ? { "X-Admin-Token": t } : {};
}

function setStatus(kind, text) {
  $("statusDot").className = "dot " + kind;
  $("statusText").textContent = text;
}

function escapeHtml(s) {
  return s.replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
}

function renderMarkdown(text) {
  const html = DOMPurify.sanitize(marked.parse(text || ""));
  // turn [1] into clickable citation chips (but not inside links/code)
  return html.replace(/\[(\d{1,2})\](?![^<]*<\/(a|code)>)/g, '<span class="cite-ref" data-ref="$1">$1</span>');
}

function scrollDown() {
  const m = $("messages");
  m.scrollTop = m.scrollHeight;
}

// ------------------------------------------------------- health/sources --
async function checkHealth(attempt = 0) {
  try {
    const r = await fetch(`${API}/api/health`);
    if (!r.ok) throw new Error(r.status);
    const h = await r.json();
    state.uploadsLocked = h.uploads_locked;
    $("adminBox").hidden = !h.uploads_locked;
    if (!h.llm_configured) {
      setStatus("bad", `LLM key missing (${h.llm_provider})`);
    } else {
      const store = h.vector_store === "pinecone" ? "Pinecone" : "FAISS";
      setStatus("ok", `Online · ${store} · ${h.chunks} chunks · web ${h.web_search ? "on" : "off"}`);
    }
    loadSources();
    // the index seeds in the background on first boot, so refresh once more
    if (h.chunks === 0 && attempt < 5) setTimeout(() => checkHealth(attempt + 1), 6000);
  } catch {
    // Render's free tier sleeps; first request can take ~50s to wake it up.
    setStatus("", attempt ? `Waking up the server… (${attempt})` : "Waking up the server…");
    if (attempt < 20) setTimeout(() => checkHealth(attempt + 1), 4000);
    else setStatus("bad", "Server unreachable");
  }
}

async function loadSources() {
  try {
    const r = await fetch(`${API}/api/sources`);
    const { sources, total_chunks } = await r.json();
    $("chunkCount").textContent = total_chunks ? `${total_chunks} chunks` : "";
    const list = $("sourceList");
    if (!sources.length) {
      list.innerHTML = '<li class="muted">No sources yet</li>';
      return;
    }
    const icon = { pdf: "📄", youtube: "▶️", text: "📝", web: "🌐" };
    list.innerHTML = sources
      .map((s) => `<li title="${escapeHtml(s.name)}"><span>${icon[s.type] || "📝"}</span>
        <span class="name">${escapeHtml(s.name)}</span><span class="n">${s.chunks}</span></li>`)
      .join("");
  } catch { /* health check reports connectivity */ }
}

// ------------------------------------------------------------- upload --
function uploadMsg(text, kind = "") {
  const el = $("uploadMsg");
  el.textContent = text;
  el.className = "upload-msg " + kind;
}

async function uploadFiles(files) {
  for (const file of files) {
    uploadMsg(`Indexing ${file.name}…`);
    const fd = new FormData();
    fd.append("file", file);
    try {
      const r = await fetch(`${API}/api/ingest/file`, { method: "POST", body: fd, headers: adminHeaders() });
      const data = await r.json();
      if (!r.ok) throw new Error(data.detail || r.statusText);
      uploadMsg(`✓ ${file.name}: ${data.chunks_added} chunks added`, "ok");
    } catch (e) {
      uploadMsg(`✗ ${file.name}: ${e.message}`, "err");
    }
  }
  loadSources();
  checkHealth();
}

async function addYouTube(url) {
  uploadMsg("Fetching transcript…");
  try {
    const r = await fetch(`${API}/api/ingest/youtube`, {
      method: "POST",
      headers: { "Content-Type": "application/json", ...adminHeaders() },
      body: JSON.stringify({ url }),
    });
    const data = await r.json();
    if (!r.ok) throw new Error(data.detail || r.statusText);
    uploadMsg(`✓ Video added: ${data.chunks_added} chunks`, "ok");
    $("ytInput").value = "";
  } catch (e) {
    uploadMsg(`✗ ${e.message}`, "err");
  }
  loadSources();
  checkHealth();
}

// --------------------------------------------------------------- chat --
function addUserMessage(text) {
  $("welcome")?.remove();
  const div = document.createElement("div");
  div.className = "msg user";
  div.innerHTML = `<div class="bubble">${escapeHtml(text)}</div>`;
  $("messages").appendChild(div);
  scrollDown();
}

function addBotMessage() {
  const node = $("botTemplate").content.firstElementChild.cloneNode(true);
  $("messages").appendChild(node);
  scrollDown();
  return {
    root: node,
    trace: node.querySelector(".trace"),
    traceTitle: node.querySelector(".trace-title"),
    steps: node.querySelector(".steps"),
    bubble: node.querySelector(".bubble"),
    caveat: node.querySelector(".caveat"),
    badge: node.querySelector(".source-badge"),
    citations: node.querySelector(".citations"),
  };
}

function addStep(ui, step) {
  const li = document.createElement("li");
  li.innerHTML = `<span class="tag ${step.node}">${STEP_LABELS[step.node] || step.node}</span>
                  <span class="detail">${escapeHtml(step.detail)}</span>`;
  ui.steps.appendChild(li);
  ui.traceTitle.textContent = `${STEP_LABELS[step.node] || step.node}: ${step.detail}`.slice(0, 80);
  scrollDown();
}

function renderCitations(ui, citations) {
  const icon = { pdf: "📄", youtube: "▶️", text: "📝", web: "🌐" };
  ui.citations.innerHTML = citations
    .map((c) => {
      const isLink = /^https?:\/\//.test(c.source);
      const tag = isLink ? "a" : "div";
      const href = isLink ? ` href="${escapeHtml(c.source)}" target="_blank" rel="noopener"` : "";
      const page = c.page ? ` · p.${c.page}` : "";
      return `<${tag} class="citation" data-id="${c.id}"${href}>
        <span class="head"><span class="num">[${c.id}]</span><span>${icon[c.source_type] || "📝"}</span>
        <span class="title">${escapeHtml(c.title)}${page}</span></span>
        <span class="snip">${escapeHtml(c.snippet)}</span></${tag}>`;
    })
    .join("");
}

const SOURCE_BADGES = {
  documents: "📄 From your documents",
  web: "🌐 From the web",
  general: "🧠 General knowledge",
};

function renderFinal(ui, data) {
  ui.bubble.innerHTML = renderMarkdown(data.answer || "");
  ui.bubble.classList.remove("cursor");
  renderCitations(ui, data.citations || []);
  if (data.caveat) { ui.caveat.textContent = "⚠ " + data.caveat; ui.caveat.hidden = false; }
  const badge = SOURCE_BADGES[data.answer_source];
  if (badge) { ui.badge.textContent = badge; ui.badge.className = `source-badge ${data.answer_source}`; ui.badge.hidden = false; }
}

// Restore the current chat after a page refresh (the server keeps it in memory).
async function restoreChat() {
  try {
    const r = await fetch(`${API}/api/chat/${state.sessionId}/history`);
    if (!r.ok) return;
    const { messages } = await r.json();
    for (const m of messages) {
      if (m.role === "user") { addUserMessage(m.content); continue; }
      const ui = addBotMessage();
      ui.trace.remove();
      renderFinal(ui, { answer: m.content, ...(m.meta || {}) });
    }
  } catch { /* server asleep or unreachable: start fresh */ }
}

async function newChat() {
  try { await fetch(`${API}/api/chat/${state.sessionId}`, { method: "DELETE" }); } catch { /* ignore */ }
  try { sessionStorage.setItem("ragnarok_session", newSessionId()); } catch { /* ignore */ }
  location.reload();
}


function parseSSE(buffer, onEvent) {
  const parts = buffer.split("\n\n");
  const rest = parts.pop();
  for (const part of parts) {
    let event = "message", data = "";
    for (const line of part.split("\n")) {
      if (line.startsWith("event:")) event = line.slice(6).trim();
      else if (line.startsWith("data:")) data += line.slice(5).trim();
    }
    if (data) onEvent(event, JSON.parse(data));
  }
  return rest;
}

async function ask(question) {
  if (state.busy || !question.trim()) return;
  state.busy = true;
  $("sendBtn").disabled = true;
  addUserMessage(question);
  const ui = addBotMessage();
  let draft = "";
  let finalAnswer = "";

  const render = (text, typing) => {
    ui.bubble.innerHTML = renderMarkdown(text);
    ui.bubble.classList.toggle("cursor", typing);
    scrollDown();
  };

  try {
    const r = await fetch(`${API}/api/chat/stream`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ question, session_id: state.sessionId }),
    });
    if (!r.ok || !r.body) throw new Error(`Server returned ${r.status}`);

    const reader = r.body.getReader();
    const decoder = new TextDecoder();
    let buffer = "";
    while (true) {
      const { value, done } = await reader.read();
      if (done) break;
      buffer += decoder.decode(value, { stream: true });
      buffer = parseSSE(buffer, (event, data) => {
        if (event === "step") addStep(ui, data);
        else if (event === "token") { draft += data.text; render(draft, true); }
        else if (event === "reset") { draft = ""; render("", true); }
                else if (event === "final") {
          finalAnswer = data.answer;
          renderFinal(ui, data);
        } else if (event === "error") throw new Error(data.message);
      });
    }
    ui.trace.classList.add("done");
    ui.trace.open = false;
    ui.traceTitle.textContent = `Self-RAG trace · ${ui.steps.children.length} steps`;
  } catch (e) {
    ui.trace.classList.add("done");
    ui.traceTitle.textContent = "Stopped";
    ui.bubble.innerHTML = `<p class="error">⚠ ${escapeHtml(e.message || String(e))}</p>`;
    ui.bubble.classList.remove("cursor");
  } finally {
    state.busy = false;
    $("sendBtn").disabled = false;
    $("input").focus();
  }
}

// ------------------------------------------------------------- events --
$("composer").addEventListener("submit", (e) => {
  e.preventDefault();
  const q = $("input").value;
  $("input").value = "";
  $("input").style.height = "auto";
  ask(q);
});

$("input").addEventListener("keydown", (e) => {
  if (e.key === "Enter" && !e.shiftKey) {
    e.preventDefault();
    $("composer").requestSubmit();
  }
});
$("input").addEventListener("input", (e) => {
  e.target.style.height = "auto";
  e.target.style.height = Math.min(e.target.scrollHeight, 180) + "px";
});

document.querySelectorAll(".suggestions button").forEach((b) =>
  b.addEventListener("click", () => ask(b.textContent))
);

// clicking an inline [n] highlights its citation card
$("messages").addEventListener("click", (e) => {
  const ref = e.target.closest(".cite-ref");
  if (!ref) return;
  const card = ref.closest(".msg").querySelector(`.citation[data-id="${ref.dataset.ref}"]`);
  if (card) {
    card.scrollIntoView({ behavior: "smooth", block: "nearest" });
    card.classList.add("flash");
    setTimeout(() => card.classList.remove("flash"), 1200);
  }
});

const dz = $("dropzone");
$("fileInput").addEventListener("change", (e) => { uploadFiles([...e.target.files]); e.target.value = ""; });
["dragenter", "dragover"].forEach((ev) => dz.addEventListener(ev, (e) => { e.preventDefault(); dz.classList.add("drag"); }));
["dragleave", "drop"].forEach((ev) => dz.addEventListener(ev, (e) => { e.preventDefault(); dz.classList.remove("drag"); }));
dz.addEventListener("drop", (e) => uploadFiles([...e.dataTransfer.files]));

$("ytForm").addEventListener("submit", (e) => { e.preventDefault(); addYouTube($("ytInput").value.trim()); });

$("newChat").addEventListener("click", newChat);
$("menuBtn").addEventListener("click", () => $("sidebar").classList.toggle("open"));

checkHealth();
restoreChat();
