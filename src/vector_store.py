"""
vector_store.py

Responsible for creating, populating, and querying the ChromaDB
persistent vector store. This is the storage + retrieval backbone
of the RAG pipeline.
"""

import os
import hashlib
from langchain_chroma import Chroma
from src.embeddings import get_embedding_model

PERSIST_DIRECTORY = "chroma_db"
COLLECTION_NAME = "document_assistant"


def _generate_chunk_id(chunk):
    """
    Generate a stable, unique ID for a chunk based on its content and
    metadata. Using a content hash (rather than e.g. a random UUID or
    a simple counter) means re-processing the SAME document produces
    the SAME IDs - which lets Chroma overwrite/deduplicate instead of
    creating endless duplicate entries every time a user re-uploads
    the same PDF.

    Args:
        chunk (Document): a single chunked Document object.

    Returns:
        str: a stable unique ID string.
    """
    source = chunk.metadata.get("source", "unknown")
    page = chunk.metadata.get("page", 0)
    content = chunk.page_content

    # Hash the actual content + source + page, so:
    #  - identical chunks from the same file/page always get the same ID
    #  - different chunks (even from the same page) get different IDs
    raw_id_string = f"{source}_{page}_{content}"
    return hashlib.md5(raw_id_string.encode("utf-8")).hexdigest()


def get_vector_store():
    """
    Load (or create, if it doesn't exist yet) the persistent Chroma
    vector store / collection.

    Returns:
        Chroma: a LangChain-wrapped Chroma vector store instance,
        backed by the embedding model, persisted to PERSIST_DIRECTORY.
    """
    embedding_model = get_embedding_model()

    vector_store = Chroma(
        collection_name=COLLECTION_NAME,
        embedding_function=embedding_model,
        persist_directory=PERSIST_DIRECTORY,
    )
    return vector_store


def add_chunks_to_store(chunks: list, vector_store=None):
    """
    Embed and store a list of chunked Document objects in ChromaDB.

    Args:
        chunks (list[Document]): output of text_splitter.split_documents().
        vector_store (Chroma, optional): an existing store to add to.
            If not provided, one is loaded/created automatically.

    Returns:
        Chroma: the vector store the chunks were added to.
        int: number of NEW chunks actually added (duplicates skipped).
    """
    if not chunks:
        raise ValueError("No chunks provided to store.")

    if vector_store is None:
        vector_store = get_vector_store()

    # Generate stable IDs for every chunk.
    ids = [_generate_chunk_id(chunk) for chunk in chunks]

    # Check which of these IDs already exist in the collection, so we
    # don't re-embed and re-store duplicate content if the same PDF
    # gets processed twice (Stage 14: duplicate document handling).
    existing = vector_store.get(ids=ids)
    existing_ids = set(existing["ids"]) if existing and existing.get("ids") else set()

    new_chunks = []
    new_ids = []
    for chunk, chunk_id in zip(chunks, ids):
        if chunk_id not in existing_ids:
            new_chunks.append(chunk)
            new_ids.append(chunk_id)

    if new_chunks:
        # This single call does THREE things internally:
        #   1. runs embedding_model.embed_documents() on all new chunk texts
        #   2. stores the resulting vectors in the collection
        #   3. stores page_content + metadata alongside each vector
        vector_store.add_documents(documents=new_chunks, ids=new_ids)

    return vector_store, len(new_chunks)


def get_collection_count(vector_store=None):
    """
    Return how many chunks are currently stored in the collection.
    Useful for debugging and for showing stats in the UI.
    """
    if vector_store is None:
        vector_store = get_vector_store()
    return vector_store._collection.count()


def list_source_documents(vector_store=None):
    """
    Return the distinct set of source filenames currently stored in
    the collection, with a per-document chunk count.

    This lets the UI show "which documents are currently loaded" -
    useful once multiple PDFs are in the same collection and a user
    might not remember exactly what they've already processed,
    especially across app restarts (since Chroma persists).

    Args:
        vector_store (Chroma, optional): store to inspect.

    Returns:
        dict[str, int]: {filename: chunk_count}, sorted by filename.
    """
    if vector_store is None:
        vector_store = get_vector_store()

    if get_collection_count(vector_store) == 0:
        return {}

    # .get() with no filter returns everything in the collection,
    # including each entry's metadata - we just need the "source"
    # field out of each one and tally counts per filename.
    all_data = vector_store.get(include=["metadatas"])

    counts = {}
    for metadata in all_data["metadatas"]:
        source = metadata.get("source", "unknown")
        counts[source] = counts.get(source, 0) + 1

    return dict(sorted(counts.items()))


def clear_vector_store():
    """
    Delete all data in the collection. Used by the "Clear/Reset" button
    in the UI (Stage 10) so users can start fresh with new documents.
    """
    if os.path.exists(PERSIST_DIRECTORY):
        vector_store = get_vector_store()
        vector_store.delete_collection()


def retrieve_relevant_chunks(question: str, vector_store=None, k: int = 4):
    """
    Embed a user's question and retrieve the Top-K most semantically
    similar chunks from ChromaDB, along with a similarity score for each.

    Args:
        question (str): the user's natural-language question.
        vector_store (Chroma, optional): store to search. Loaded fresh
            if not provided.
        k (int): number of chunks to retrieve (Top-K).

    Returns:
        list[tuple[Document, float]]: (chunk, similarity_score) pairs,
            ordered from most to least relevant. Score is a distance
            value from Chroma - LOWER means MORE similar (it's a
            distance metric, not a similarity percentage - see note
            below).

    Raises:
        ValueError: if the question is empty or the store has no data.
    """
    if not question or not question.strip():
        raise ValueError("Question cannot be empty.")

    if vector_store is None:
        vector_store = get_vector_store()

    if get_collection_count(vector_store) == 0:
        raise ValueError(
            "No documents in the vector store yet. Please upload and "
            "process a PDF before asking questions."
        )

    # similarity_search_with_score embeds the question internally
    # (using the SAME embedding_function the store was configured with)
    # and returns the k closest stored chunks plus a distance score.
    results = vector_store.similarity_search_with_score(question, k=k)

    return results