"""
app.py

Streamlit UI for the AI-Powered Document Assistant.

This file is INTENTIONALLY thin - it only handles:
  - rendering the interface
  - reading user input
  - calling the two pipeline entry points (ingest_documents, answer_question)
  - displaying results

All actual RAG logic lives in src/rag_pipeline.py and its dependencies.
This separation means the UI can be redesigned without touching pipeline
logic, and the pipeline can be tested (as we did in Stages 2-9) without
ever launching Streamlit.
"""

import os
import tempfile
import streamlit as st

from src.rag_pipeline import ingest_documents, answer_question, GeminiConfigError, GeminiAPIError
from src.vector_store import clear_vector_store, get_collection_count, list_source_documents


# -----------------------------------------------------------------------
# PAGE CONFIG
# -----------------------------------------------------------------------
st.set_page_config(page_title="AI Document Assistant", page_icon="📚", layout="wide")


# -----------------------------------------------------------------------
# SESSION STATE
# -----------------------------------------------------------------------
# Streamlit re-runs this entire script top-to-bottom on every interaction
# (every button click, every text input). session_state is how we persist
# data ACROSS those re-runs - without it, chat history would reset itself
# every time the user asked a new question.
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []  # list of {"role": "user"/"assistant", "content": ..., "sources": [...]}

if "documents_processed" not in st.session_state:
    st.session_state.documents_processed = get_collection_count() > 0  # survives app restart, since Chroma persists


# -----------------------------------------------------------------------
# HEADER
# -----------------------------------------------------------------------
st.title("📚 AI Document Assistant")
st.caption("Upload PDFs and ask questions about their contents — answers are grounded in your documents, with sources cited.")


# -----------------------------------------------------------------------
# SIDEBAR
# -----------------------------------------------------------------------
with st.sidebar:
    st.header("Documents")

    uploaded_files = st.file_uploader(
        "Upload PDF file(s)",
        type=["pdf"],
        accept_multiple_files=True,
        help="You can upload one or more PDFs. All will be searchable together.",
    )

    top_k = st.slider(
        "Number of chunks to retrieve (Top-K)",
        min_value=2, max_value=8, value=4, step=1,
        help="How many document excerpts to retrieve per question. Higher = more context, but more noise.",
    )

    process_clicked = st.button("🔄 Process Documents", type="primary", use_container_width=True)

    st.divider()

    new_chat_clicked = st.button("💬 New Chat", use_container_width=True,
                                   help="Clears the conversation, keeps your processed documents.")
    reset_clicked = st.button("🗑️ Clear All Documents", use_container_width=True,
                                help="Deletes ALL processed documents and the conversation.")

    st.divider()
    chunk_count = get_collection_count()
    st.caption(f"📊 {chunk_count} chunk(s) currently stored")

    # Show which documents are actually in the collection right now -
    # important once multiple PDFs can be loaded together, and
    # especially useful after an app restart (Chroma persists, so a
    # user might see chunks are stored but not remember from which files).
    if chunk_count > 0:
        source_counts = list_source_documents()
        with st.expander(f"📁 Loaded documents ({len(source_counts)})"):
            for filename, count in source_counts.items():
                st.caption(f"• {filename} — {count} chunk(s)")


# -----------------------------------------------------------------------
# SIDEBAR ACTIONS
# -----------------------------------------------------------------------
if process_clicked:
    if not uploaded_files:
        st.sidebar.error("Please upload at least one PDF before processing.")
    else:
        # Quick client-side size check for immediate feedback, before
        # we even write temp files or start the (slower) ingestion
        # pipeline. document_loader.py enforces the same limit again
        # server-side as the authoritative check.
        oversized = [f.name for f in uploaded_files if f.size > 50 * 1024 * 1024]
        if oversized:
            st.sidebar.error(
                f"These file(s) exceed the 50MB limit: {', '.join(oversized)}. "
                f"Please upload smaller files."
            )
        else:
            with st.spinner("Processing document(s)... this may take a moment."):
                # Streamlit's uploaded_file objects live in memory, but our
                # document_loader expects file PATHS on disk (PyPDFLoader
                # reads from a path). So we write each upload to a temp file
                # first, process it, then it's cleaned up automatically.
                temp_paths = []
                try:
                    for uploaded_file in uploaded_files:
                        # Use the ORIGINAL filename (not a random temp name)
                        # so that metadata["source"] shown to the user later
                        # is something recognizable, like "handbook.pdf" -
                        # not "tmp8f2k1a.pdf".
                        temp_dir = tempfile.mkdtemp()
                        temp_path = os.path.join(temp_dir, uploaded_file.name)
                        with open(temp_path, "wb") as f:
                            f.write(uploaded_file.getbuffer())
                        temp_paths.append(temp_path)

                    result = ingest_documents(temp_paths)

                    st.session_state.documents_processed = True

                    if result["load_errors"]:
                        st.sidebar.warning(
                            f"Processed with some issues:\n"
                            + "\n".join(f"- {err}" for err in result["load_errors"])
                        )
                    st.sidebar.success(
                        f"✅ Processed {result['pages_loaded']} page(s), "
                        f"{result['chunks_added']} new chunk(s) added "
                        f"(collection: {get_collection_count()} total chunks)."
                    )

                except ValueError as e:
                    st.sidebar.error(f"Could not process document(s): {e}")
                except Exception as e:
                    st.sidebar.error(
                        f"An unexpected error occurred while processing your "
                        f"document(s). Please try again. ({type(e).__name__})"
                    )

if new_chat_clicked:
    st.session_state.chat_history = []
    st.rerun()

if reset_clicked:
    clear_vector_store()
    st.session_state.documents_processed = False
    st.session_state.chat_history = []
    st.sidebar.success("All documents cleared.")
    st.rerun()


# -----------------------------------------------------------------------
# MAIN AREA - CHAT HISTORY
# -----------------------------------------------------------------------
if not st.session_state.documents_processed:
    st.info("👈 Upload and process a PDF from the sidebar to get started.")

for message in st.session_state.chat_history:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])
        if message["role"] == "assistant" and message.get("sources"):
            with st.expander(f"📄 Retrieved from {len(message['sources'])} location(s) — click to view"):
                st.caption("These are the document excerpts provided to the AI as context. "
                           "The answer above may draw from some or all of them.")
                for src in message["sources"]:
                    st.markdown(f"**{src['source']} — Page {src['page']}**")
                    st.caption(src["preview"] + "...")

if st.session_state.documents_processed:
    st.caption("💡 Each question is answered independently based on your documents — "
               "for best results, ask complete, standalone questions rather than "
               "follow-ups like \"what about that?\"")


# -----------------------------------------------------------------------
# MAIN AREA - CHAT INPUT
# -----------------------------------------------------------------------
user_question = st.chat_input("Ask a question about your document...")

if user_question:
    if not st.session_state.documents_processed:
        st.error("Please upload and process a document first.")
    else:
        # Show the user's message immediately
        st.session_state.chat_history.append({"role": "user", "content": user_question})
        with st.chat_message("user"):
            st.markdown(user_question)

        # Generate and show the assistant's response
        with st.chat_message("assistant"):
            with st.spinner("Thinking..."):
                try:
                    response = answer_question(user_question, k=top_k)
                    st.markdown(response["answer"])

                    if response["sources"]:
                        with st.expander(f"📄 Retrieved from {len(response['sources'])} location(s) — click to view"):
                            st.caption("These are the document excerpts provided to the AI as context. "
                                       "The answer above may draw from some or all of them.")
                            for src in response["sources"]:
                                st.markdown(f"**{src['source']} — Page {src['page']}**")
                                st.caption(src["preview"] + "...")

                    st.session_state.chat_history.append({
                        "role": "assistant",
                        "content": response["answer"],
                        "sources": response["sources"],
                    })

                except GeminiConfigError as e:
                    st.error(f"⚙️ Configuration issue: {e}")
                except GeminiAPIError as e:
                    st.error(f"🔌 Gemini API issue: {e}")
                except ValueError as e:
                    st.error(f"⚠️ {e}")
                except Exception as e:
                    st.error(
                        f"An unexpected error occurred. Please try again. "
                        f"({type(e).__name__})"
                    )