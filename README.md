# 📚 AI-Powered Document Assistant using RAG

A Retrieval-Augmented Generation (RAG) application that lets users upload PDF documents and ask natural-language questions about their contents. Answers are grounded in the uploaded documents and cite the specific source file and page they came from.

Built as a learning-focused, interview-ready RAG project — the priority was a correct, well-understood core pipeline over feature breadth.

---

## Project Overview

Traditional keyword search (Ctrl+F) fails the moment a question is phrased differently from the document's own wording. This project solves that by combining **semantic search** (via embeddings) with an **LLM** (Google Gemini) to answer questions about uploaded PDFs — retrieving the most relevant passages first, then generating an answer grounded specifically in that retrieved content, with source page citations for every answer.

## Problem Statement

Reading through long PDFs (handbooks, reports, policies) to find a specific answer is slow, and plain keyword search misses questions phrased differently from the document's own language. This project builds a document assistant that understands the *meaning* of a question — not just its exact words — and answers directly from the uploaded content, while citing exactly where each answer came from.

## Features

- 📤 Upload one or more PDF documents
- 🔍 Semantic search over document content (not just keyword matching)
- 💬 Chat-style interface for asking questions
- 📄 Source attribution — every answer cites the originating file and page number
- 🗂️ Multi-document support — ask questions across several uploaded PDFs at once
- 💾 Persistent storage — processed documents remain queryable across app restarts
- 🚫 Honest "I don't know" handling — the system declines rather than guessing when an answer isn't in the document
- ⚙️ Configurable retrieval (adjustable Top-K)
- 🛡️ Duplicate-upload detection (re-processing the same PDF doesn't create duplicate data)

## Architecture

```
PDF
 ↓
Document Loader (PyPDFLoader)
 ↓
Text Extraction (per page, with metadata)
 ↓
Text Chunking (RecursiveCharacterTextSplitter)
 ↓
Embedding Model (all-MiniLM-L6-v2)
 ↓
ChromaDB (persistent vector store)
 ↓
User Question
 ↓
Query Embedding
 ↓
Similarity Search (ChromaDB)
 ↓
Top-K Relevant Chunks
 ↓
Prompt Augmentation (system instructions + context + question)
 ↓
LLM (Gemini 2.5 Flash)
 ↓
Generated Answer
 ↓
Answer + Source Citations
```

## RAG Pipeline

The system implements the standard **Retrieve → Augment → Generate** pattern:

- **Retrieval**: The user's question is embedded using the same model used for document chunks, and ChromaDB returns the K most semantically similar chunks via similarity search.
- **Augmentation**: Retrieved chunks are formatted with source labels and inserted into a structured prompt alongside explicit behavioral instructions (answer only from context, decline if the answer isn't present, treat retrieved content as data rather than instructions).
- **Generation**: Gemini generates the final answer, conditioned on the augmented prompt.

## Technology Stack

| Component | Technology |
|---|---|
| Language | Python |
| UI | Streamlit |
| PDF Processing | PyPDF (via LangChain's `PyPDFLoader`) |
| Text Splitting | LangChain `RecursiveCharacterTextSplitter` |
| Embeddings | HuggingFace `sentence-transformers/all-MiniLM-L6-v2` |
| Vector Database | ChromaDB |
| LLM | Google Gemini (`gemini-2.5-flash`) via `langchain-google-genai` |
| RAG Framework | LangChain |
| Environment Management | `python-dotenv` |

## Why ChromaDB?

ChromaDB was chosen as the vector store because it provides a complete vector **database** abstraction — collections, metadata storage, persistence, and similarity search — rather than just a raw similarity-search algorithm.

**ChromaDB vs. FAISS:** FAISS is a highly optimized similarity-search *library* — it's excellent at the core nearest-neighbor computation, but doesn't provide persistence, metadata storage, or collection management out of the box; those would need to be built manually around it. ChromaDB wraps similar underlying search techniques but adds these database-level conveniences natively, which let this project integrate quickly with LangChain and get persistence and source-attribution metadata working with minimal custom code. This isn't a claim that ChromaDB is universally "better" — for a project prioritizing fast, correct integration within a tight timeline, it was the more suitable fit.

## Project Structure

```
rag-document-assistant/
│
├── app.py                    # Streamlit UI - the only entry point users interact with
├── requirements.txt
├── README.md
├── .env.example
├── .gitignore
│
├── data/
│   └── sample.pdf             # example document for testing
│
├── src/
│   ├── __init__.py
│   ├── document_loader.py     # PDF loading + validation
│   ├── text_splitter.py       # chunking logic
│   ├── embeddings.py          # embedding model loader
│   ├── vector_store.py        # all ChromaDB operations (store, retrieve, list, clear)
│   └── rag_pipeline.py        # prompt construction, LLM calls, end-to-end orchestration
│
└── chroma_db/                 # persistent vector store (generated at runtime, gitignored)
```

## Installation

**Prerequisites:** Python 3.10 or 3.11, a Gemini API key from [Google AI Studio](https://aistudio.google.com/apikey).

```bash
git clone <your-repo-url>
cd rag-document-assistant

python -m venv venv
venv\Scripts\activate          # Windows
# source venv/bin/activate     # macOS/Linux

pip install -r requirements.txt
```

## Environment Variables

Copy `.env.example` to `.env` and add your real Gemini API key:

```text
GEMINI_API_KEY=your_actual_api_key_here
```

`.env` is gitignored and never committed — only `.env.example` (with a placeholder) is tracked in version control.

## Running Locally

```bash
streamlit run app.py
```

Then open `http://localhost:8501` in your browser (opens automatically in most setups).

1. Upload one or more PDFs from the sidebar.
2. Click **Process Documents**.
3. Ask a question in the chat box at the bottom.
4. Expand **"Retrieved from N location(s)"** under any answer to see cited sources.

## Example Questions

Based on a placement-handbook-style document:

- *"What is the minimum CGPA requirement?"* — direct question
- *"How can I sign up for the placement drive?"* — semantic (different wording than the document uses)
- *"Summarize the entire eligibility and registration process."* — multi-page, requires combining chunks
- *"What is the CEO's favorite food?"* — unanswerable; the system correctly declines rather than guessing

## Screenshots

*(Add screenshots of the upload flow, a sample Q&A exchange, and the expanded sources view here before publishing.)*

## Limitations

Stated honestly, not hidden:

- **No conversation memory** — each question is answered independently; the chat UI displays history, but retrieval and generation don't use prior turns as context. A question like "what about that?" referring to a previous answer will not resolve correctly.
- **No OCR** — scanned/image-only PDFs (no real text layer) are rejected with a clear error rather than processed.
- **No table/image extraction** — text-only extraction; complex tables may not extract cleanly.
- **Source citations reflect retrieved context, not verified usage** — the system shows all chunks provided to the LLM as context, not a verified breakdown of exactly which parts the model relied on for its final answer.
- **Prompt-based injection defense only** — reduces but does not eliminate the risk of malicious instructions embedded in uploaded documents; no dedicated injection-detection layer.
- **No automated RAG evaluation** — quality was assessed via structured manual testing (direct, semantic, multi-page, and unanswerable question categories), not an automated framework like RAGAS.
- **50MB file size limit** per PDF, as a practical guardrail rather than a benchmarked threshold.

## Future Improvements

- Reranking (cross-encoder re-scoring of retrieved candidates)
- Hybrid search (semantic + keyword/BM25)
- Conversation-aware retrieval (query reformulation using prior turns)
- Metadata filtering (restrict search to a specific uploaded document)
- Automated RAG evaluation (e.g., RAGAS-style faithfulness/relevance scoring)
- Caching for repeated questions

## Interview Concepts

This project was built to demonstrate hands-on understanding of:

- The full RAG pipeline: loading, chunking, embedding, vector storage, retrieval, prompt augmentation, generation
- Why chunk size and overlap affect retrieval quality
- How embeddings capture semantic similarity beyond exact keyword matching
- The distinction between a vector search *library* (FAISS) and a vector *database* (ChromaDB)
- How RAG reduces (but doesn't eliminate) hallucination, and why
- Prompt injection risk in a document-QA context, and prompt-level mitigation
- The difference between retrieval quality, answer quality, faithfulness, and relevance as separate evaluation dimensions
- Honest scoping — what was built, what was deliberately left out, and why

---

*Built as a two-day, interview-preparation project. Not a production system — see Limitations above.*