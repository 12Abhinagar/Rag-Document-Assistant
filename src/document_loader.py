"""
document_loader.py

Responsible for loading a PDF file and extracting its text content
page-by-page, preserving metadata (source filename + page number).
"""

import os
from langchain_community.document_loaders import PyPDFLoader

# Practical upper bound on a single PDF's file size. This isn't a hard
# technical limit of pypdf or Chroma - it's a deliberate guardrail so
# that a huge, unexpected file doesn't cause very slow chunking/embedding
# or hang the Streamlit app during a demo. 50MB comfortably covers a
# large handbook or report; genuinely massive PDFs are out of scope for
# this project's intended use case.
MAX_PDF_SIZE_MB = 50


def load_pdf(file_path: str):
    """
    Load a single PDF file and return a list of LangChain Document objects.

    Each Document object corresponds to ONE PAGE of the PDF and contains:
        - page_content: the extracted text of that page
        - metadata: {"source": filename, "page": page_number}

    Args:
        file_path (str): path to the PDF file on disk.

    Returns:
        list[Document]: one Document per page.

    Raises:
        FileNotFoundError: if the file does not exist.
        ValueError: if the PDF is invalid, too large, or contains no
            extractable text.
    """
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"File not found: {file_path}")

    file_size_mb = os.path.getsize(file_path) / (1024 * 1024)
    if file_size_mb > MAX_PDF_SIZE_MB:
        raise ValueError(
            f"'{os.path.basename(file_path)}' is {file_size_mb:.1f}MB, "
            f"which exceeds the {MAX_PDF_SIZE_MB}MB limit for this "
            f"application. Please upload a smaller file."
        )

    # PyPDFLoader reads the PDF and automatically creates one Document
    # per page, with page number already placed in metadata["page"].
    try:
        loader = PyPDFLoader(file_path)
        documents = loader.load()
    except Exception as e:
        # A genuinely corrupted or malformed PDF can raise several
        # different exception types from the underlying pypdf library
        # (e.g. PdfReadError, or generic parsing exceptions) depending
        # on exactly what's wrong with the file. Rather than let one
        # of those raw, library-specific exceptions bubble all the way
        # up to the Streamlit UI, we catch broadly here and translate
        # into our own clear, user-facing error.
        raise ValueError(
            f"Could not read '{os.path.basename(file_path)}' - the file "
            f"may be corrupted, password-protected, or not a valid PDF."
        ) from e

    if len(documents) == 0:
        raise ValueError(f"No pages found in PDF: {file_path}")

    # Check whether ANY page actually has extractable text.
    # Scanned/image-only PDFs will load "successfully" but every
    # page_content will be an empty string - we want to catch that.
    total_text_length = sum(len(doc.page_content.strip()) for doc in documents)
    if total_text_length == 0:
        raise ValueError(
            f"No extractable text found in PDF: {file_path}. "
            "This may be a scanned/image-only PDF."
        )

    # Normalize metadata: keep only what we actually need, and make sure
    # "source" is a clean filename (not a full temp file path) and "page"
    # is 1-indexed (more natural for humans than PyPDFLoader's 0-indexed
    # default).
    filename = os.path.basename(file_path)
    for doc in documents:
        original_page = doc.metadata.get("page", 0)
        doc.metadata = {
            "source": filename,
            "page": original_page + 1,  # convert 0-indexed -> 1-indexed
        }

    return documents


def load_multiple_pdfs(file_paths: list):
    """
    Load multiple PDF files and combine them into a single list of
    Document objects. Each document still carries its own "source"
    metadata, so documents from different files remain distinguishable.

    Args:
        file_paths (list[str]): paths to PDF files.

    Returns:
        list[Document]: combined documents from all PDFs.

    Raises:
        ValueError: if file_paths is empty, or if every file fails to load.
    """
    if not file_paths:
        raise ValueError("No files provided to load.")

    all_documents = []
    errors = []

    for path in file_paths:
        try:
            docs = load_pdf(path)
            all_documents.extend(docs)
        except (FileNotFoundError, ValueError) as e:
            # We don't want one bad PDF to kill the whole batch -
            # collect the error and keep processing the rest.
            errors.append(str(e))

    if errors and not all_documents:
        # Every single file failed - this is a hard failure.
        raise ValueError(f"All PDFs failed to load: {'; '.join(errors)}")

    return all_documents, errors