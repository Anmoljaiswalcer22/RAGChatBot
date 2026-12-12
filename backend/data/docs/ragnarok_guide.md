# RAGnarok Knowledge Base: Retrieval-Augmented Generation Guide

This starter document is indexed automatically so the demo can answer questions as soon as it starts.
Replace it, or add your own PDFs, YouTube videos and notes through the sidebar.

## What is Retrieval-Augmented Generation (RAG)?

Retrieval-Augmented Generation is a technique that improves the answers of a Large Language Model (LLM)
by giving it relevant passages from an external knowledge base at question time. Instead of relying only
on what the model memorised during training, the system first searches a document collection, then asks the
model to answer using the retrieved text. This reduces hallucinations, lets the model use private or recent
information, and makes it possible to cite sources.

A RAG system has two pipelines:

1. The data ingestion pipeline loads raw sources (PDFs, web pages, transcripts, databases), converts them into
   documents with metadata, splits them into chunks, converts each chunk into an embedding vector, and stores
   the vectors in a vector database.
2. The retrieval pipeline converts the user's question into an embedding, runs a similarity search to find the
   closest chunks, and passes those chunks as context to the LLM, which generates the final answer.

## Chunking

Chunking splits long documents into smaller passages so each embedding captures a focused idea. RAGnarok uses
recursive character splitting: it tries to split on paragraphs first, then lines, then sentences, then words.
The default chunk size is 900 characters with an overlap of 150 characters. Overlap keeps sentences that sit on
a boundary from losing their context. Smaller chunks give more precise retrieval; larger chunks give the model
more surrounding context.

## Embeddings and FAISS

An embedding is a list of numbers that represents the meaning of a piece of text. Texts with similar meaning
have embeddings that are close together. RAGnarok uses the BAAI bge-small-en-v1.5 embedding model through
FastEmbed, which runs on a CPU without any API key.

FAISS (Facebook AI Similarity Search) is an open-source library for fast nearest-neighbour search over vectors.
RAGnarok stores every chunk embedding in a FAISS index saved to disk, and retrieves the top 5 closest chunks for
each query using L2 distance, where a lower score means a closer match.

## What is Self-RAG?

Standard RAG always retrieves and always trusts what it retrieved. Self-RAG adds self-reflection: the system
judges its own intermediate results and changes course when they are poor. The original Self-RAG paper uses
reflection tokens called Retrieve, ISREL, ISSUP and ISUSE. RAGnarok implements a modified Self-RAG as a
LangGraph state machine with the same checkpoints:

- decide_retrieval (Retrieve): decides whether the question needs documents at all. Greetings and small talk
  are answered directly by generate_direct without searching. It also rewrites follow-up questions into
  standalone questions using the chat history.
- is_relevant (ISREL): after retrieval, a grader model marks each chunk as relevant or irrelevant, and
  irrelevant chunks are discarded.
- is_sup (ISSUP): checks whether the drafted answer is fully, partially, or not supported by the context.
- is_use (ISUSE): checks whether the answer actually resolves the user's question.

## Hallucination-mitigation loop

When is_sup finds that an answer is only partially supported or not supported, the revise_answer node rewrites
the answer to remove the unsupported claims, and is_sup checks it again. This loop runs at most two times
(MAX_REVISIONS = 2). After that the answer is accepted with a caveat telling the user that parts could not be
fully verified.

## Retry-then-fallback strategy

If is_use decides an answer is not useful, RAGnarok first retries locally: rewrite_question rewrites the query
for better semantic search and retrieval runs again (MAX_RETRIEVAL_RETRIES = 1). If the answer is still not
useful, it escalates to the web fallback: rewrite_query_for_web turns the question into a short search-engine
query and web_search fetches results from the Tavily API. The same web fallback is used when is_relevant finds
no relevant chunks at all. Web search is used only when local context is weak. If nothing works, the
no_answer_found node tells the user honestly that no reliable answer was found instead of guessing.

## LangGraph

LangGraph is a library for building stateful, multi-step LLM applications as graphs. Each node is a function that
reads and updates a shared state, and conditional edges decide which node runs next based on that state. This
makes loops such as "rewrite the query and retrieve again" or "revise until supported" easy to express and debug.
RAGnarok's graph has thirteen nodes: decide_retrieval, generate_direct, retrieve, is_relevant,
generate_from_context, is_sup, revise_answer, accept_answer, is_use, rewrite_question, rewrite_query_for_web,
web_search and no_answer_found.

## Sources RAGnarok can use

- PDF files: text is extracted page by page, and citations include the page number.
- YouTube videos: transcripts are fetched and grouped into roughly 60-second windows, and citations link to the
  exact timestamp.
- Text and Markdown files.
- Web search through the Tavily API, used as a fallback when the knowledge base cannot answer.

## Chat history and follow-up questions

RAGnarok remembers the recent conversation. Before retrieving, a follow-up such as "how does it work?" is
rewritten into a standalone question like "how does FAISS work?" so the search finds the right chunks.
