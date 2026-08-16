"""
text_splitter.py

Responsible for splitting page-level Document objects into smaller,
overlapping chunks suitable for embedding and semantic retrieval.
"""

from langchain.text_splitter import RecursiveCharacterTextSplitter


def split_documents(documents: list, chunk_size: int = 1000, chunk_overlap: int = 200):
    """
    Split a list of page-level Document objects into smaller chunks.

    Each resulting chunk is still a Document object, and INHERITS the
    metadata (source, page) of the page it was split from. This is what
    lets us trace a chunk back to its exact source page later.

    Args:
        documents (list[Document]): page-level documents (from document_loader).
        chunk_size (int): target maximum characters per chunk.
        chunk_overlap (int): characters shared between consecutive chunks.

    Returns:
        list[Document]: chunked documents, each with inherited metadata.

    Raises:
        ValueError: if documents list is empty.
    """
    if not documents:
        raise ValueError("No documents provided to split.")

    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        # Try to split on paragraph breaks first, then sentences, then
        # words, then characters as a last resort. This is what makes
        # the splitter "recursive" - it tries the most natural boundary
        # first and falls back only if the chunk is still too big.
        separators=["\n\n", "\n", ". ", " ", ""],
        length_function=len,
    )

    # split_documents() (LangChain's built-in method) automatically
    # copies each source Document's metadata onto every chunk produced
    # from it - we don't have to manually re-attach source/page info.
    chunks = text_splitter.split_documents(documents)

    if not chunks:
        raise ValueError("Splitting produced no chunks - check input documents.")

    return chunks