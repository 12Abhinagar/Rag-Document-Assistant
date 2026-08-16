"""
embeddings.py

Responsible for loading the embedding model used to convert text
(document chunks AND user questions) into numeric vectors.

We use a single shared embedding model instance for BOTH:
  - embedding document chunks at ingestion time
  - embedding the user's question at query time

This is critical: both sides of a similarity search MUST use the exact
same model, otherwise the vectors don't live in a comparable space and
similarity scores become meaningless.
"""

from langchain_huggingface import HuggingFaceEmbeddings

# Model choice: sentence-transformers/all-MiniLM-L6-v2
#   - Small (~80MB), fast, runs on CPU with no GPU required
#   - Produces 384-dimensional vectors
#   - Trained specifically for sentence-level semantic similarity
#   - Free and runs entirely locally (no API calls, no per-embedding cost)
EMBEDDING_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"


def get_embedding_model():
    """
    Load and return the shared HuggingFace embedding model.

    This is a factory function rather than a module-level global so
    that it's explicit where the model gets instantiated, and easy to
    swap out later (e.g. for a different model) without hunting through
    the codebase.

    Returns:
        HuggingFaceEmbeddings: LangChain-compatible embedding model
        object. This object exposes:
            - embed_documents(list[str]) -> list[list[float]]
            - embed_query(str) -> list[float]
    """
    embedding_model = HuggingFaceEmbeddings(
        model_name=EMBEDDING_MODEL_NAME,
        model_kwargs={"device": "cpu"},       # no GPU assumed
        encode_kwargs={"normalize_embeddings": True},
        # Normalizing embeddings to unit length makes cosine similarity
        # and dot product equivalent, and is standard practice for
        # sentence-transformers models - keeps similarity scores
        # well-behaved and comparable.
    )
    return embedding_model