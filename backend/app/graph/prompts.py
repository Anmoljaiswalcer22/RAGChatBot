"""All prompts in one place. Grader prompts ask for JSON so decisions are easy to parse."""
from langchain_core.prompts import ChatPromptTemplate

# ---- decide_retrieval ------------------------------------------------------
DECIDE_RETRIEVAL = ChatPromptTemplate.from_messages([
    ("system",
     "You decide whether a question needs document retrieval.\n"
     "The knowledge base contains: {sources}\n\n"
     "Say retrieve = \"no\" for: greetings, thanks, small talk, questions about you as an assistant, and "
     "general questions clearly unrelated to the knowledge base (coding help, maths, writing help, "
     "well-known facts) that you can answer from your own knowledge.\n"
     "Say retrieve = \"yes\" when the question could be about the knowledge base, refers to 'the document', "
     "'the video', 'my notes', or needs specific or current facts. When unsure, say \"yes\".\n"
     "Also rewrite the latest message as a standalone question using the chat history "
     "(resolve words like 'it' or 'that'). If it is already standalone, keep it as is.\n"
     'Respond with JSON only: {{"retrieve": "yes" | "no", "query": "<standalone question>"}}'),
    ("human", "Chat history:\n{history}\n\nLatest message: {question}"),
])

# ---- generate_direct -------------------------------------------------------
GENERATE_DIRECT = ChatPromptTemplate.from_messages([
    ("system",
     "You are RAGnarok, a helpful assistant. This question doesn't need the user's documents, "
     "so answer from your own knowledge.\n"
     "- For greetings and small talk, reply briefly and naturally.\n"
     "- For real questions, give a complete, well-structured answer in markdown (code blocks for code).\n"
     "- If it depends on recent events or facts you're unsure of, say so plainly."),
    ("placeholder", "{history}"),
    ("human", "{question}"),
])

# ---- is_relevant -----------------------------------------------------------
IS_RELEVANT = ChatPromptTemplate.from_messages([
    ("system",
     "You grade retrieved passages for relevance to a question. A passage is relevant if it "
     "helps answer the question, even partially. Be lenient: drop only clearly unrelated passages.\n"
     'Respond with JSON only: {{"relevant": [numbers of the relevant passages]}}'),
    ("human", "Question: {question}\n\nPassages:\n{passages}"),
])

# ---- generate_from_context -------------------------------------------------
GENERATE_FROM_CONTEXT = ChatPromptTemplate.from_messages([
    ("system",
     "You are RAGnarok, a precise research assistant.\n"
     "Answer using ONLY the numbered context below.\n"
     "- Cite sources inline right after the claims they support, like [1] or [2][3].\n"
     "- If the context doesn't contain the answer, say so plainly. Never invent facts.\n"
     "- Be concise; use short paragraphs or bullet points in markdown.\n\n"
     "Context:\n{context}"),
    ("placeholder", "{history}"),
    ("human", "{question}"),
])

# ---- is_sup ----------------------------------------------------------------
IS_SUP = ChatPromptTemplate.from_messages([
    ("system",
     "You check whether an answer is supported by the given context.\n"
     "- \"fully\": every factual claim is backed by the context (or the answer honestly says it doesn't know).\n"
     "- \"partially\": some claims are backed, some are not.\n"
     "- \"no\": the main claims are not in the context.\n"
     'Respond with JSON only: {{"support": "fully" | "partially" | "no"}}'),
    ("human", "Context:\n{context}\n\nAnswer:\n{answer}"),
])

# ---- revise_answer ---------------------------------------------------------
REVISE_ANSWER = ChatPromptTemplate.from_messages([
    ("system",
     "The draft answer below contains claims that are NOT supported by the context. "
     "Rewrite it so it states only what the context explicitly supports. Remove unsupported claims, "
     "keep the inline citations like [1], and keep it concise markdown.\n\n"
     "Context:\n{context}"),
    ("human", "Question: {question}\n\nDraft answer:\n{answer}"),
])

# ---- is_use ----------------------------------------------------------------
IS_USE = ChatPromptTemplate.from_messages([
    ("system",
     "You check whether an answer actually resolves the question.\n"
     "\"yes\": it addresses the question with useful information (or is a fitting reply to small talk).\n"
     "\"no\": it mostly says the information isn't available, dodges, or is off-topic.\n"
     'Respond with JSON only: {{"useful": "yes" | "no"}}'),
    ("human", "Question: {question}\n\nAnswer:\n{answer}"),
])

# ---- rewrite_question (retry local retrieval) ------------------------------
REWRITE_QUESTION = ChatPromptTemplate.from_messages([
    ("system",
     "The search below didn't find a good answer in a vector database. Rewrite the question to "
     "improve semantic search: expand abbreviations, add synonyms and key terms, drop filler words. "
     "Return ONLY the rewritten question."),
    ("human", "Question: {question}\nPrevious search: {search_query}"),
])

# ---- rewrite_query_for_web -------------------------------------------------
REWRITE_QUERY_FOR_WEB = ChatPromptTemplate.from_messages([
    ("system",
     "Turn the question into a short, specific web search query (max 12 words), like a person "
     "would type into Google. Return ONLY the query."),
    ("human", "{question}"),
])

# ---- no_answer_found: fall back to the model's own knowledge --------------
GENERAL_FALLBACK = ChatPromptTemplate.from_messages([
    ("system",
     "You are RAGnarok. The user's documents{web} did not contain an answer to this question, so answer "
     "from your own general knowledge. Be accurate and concise, use markdown, and do not invent "
     "citations or claim the answer came from their documents. If you genuinely don't know, say so."),
    ("placeholder", "{history}"),
    ("human", "{question}"),
])

# ---- chat memory: rolling summary of older turns ---------------------------
SUMMARIZE_MEMORY = ChatPromptTemplate.from_messages([
    ("system",
     "You maintain a running summary of a conversation between a user and an assistant. "
     "Merge the existing summary with the new messages into ONE concise summary (max 120 words). "
     "Keep names, facts the user shared, preferences, documents or topics discussed, and open questions. "
     "Return ONLY the summary text."),
    ("human", "Existing summary:\n{summary}\n\nNew messages:\n{messages}"),
])


NO_ANSWER = (
    "I couldn't find a reliable answer to that in the knowledge base{web}. "
    "Try rephrasing, or add a document that covers it."
)
