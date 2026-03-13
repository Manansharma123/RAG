"""
models/embeddings.py
~~~~~~~~~~~~~~~~~~~~
RAG pipeline:
  - Load uploaded documents (PDF, TXT, DOCX)
  - Chunk them
  - Embed with HuggingFace sentence-transformers
  - Store / search with FAISS

All public functions have try/except wrappers.
"""

import os
import sys
import tempfile

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_community.document_loaders import (
    PyPDFLoader,
    TextLoader,
    Docx2txtLoader,
)
from config.config import EMBEDDING_MODEL, CHUNK_SIZE, CHUNK_OVERLAP, TOP_K_RESULTS


# ─────────────────────────────────────────────
#  Embedding model (cached so it loads once)
# ─────────────────────────────────────────────

_embedding_model: HuggingFaceEmbeddings | None = None


def get_embedding_model() -> HuggingFaceEmbeddings:
    """Return a cached HuggingFace embedding model."""
    global _embedding_model
    try:
        if _embedding_model is None:
            _embedding_model = HuggingFaceEmbeddings(
                model_name=EMBEDDING_MODEL,
                model_kwargs={"device": "cpu"},
                encode_kwargs={"normalize_embeddings": True},
            )
        return _embedding_model
    except Exception as e:
        raise RuntimeError(f"Failed to load embedding model: {e}")


# ─────────────────────────────────────────────
#  Document loading
# ─────────────────────────────────────────────

def load_document(file_bytes: bytes, filename: str) -> list:
    """
    Save uploaded bytes to a temp file and load with the appropriate loader.

    Args:
        file_bytes: Raw bytes from st.file_uploader.
        filename:   Original filename (used to pick the loader).

    Returns:
        List of LangChain Document objects.
    """
    try:
        ext = os.path.splitext(filename)[-1].lower()
        suffix = ext if ext else ".txt"

        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
            tmp.write(file_bytes)
            tmp_path = tmp.name

        if ext == ".pdf":
            loader = PyPDFLoader(tmp_path)
        elif ext == ".docx":
            loader = Docx2txtLoader(tmp_path)
        else:
            loader = TextLoader(tmp_path, encoding="utf-8")

        docs = loader.load()
        os.unlink(tmp_path)
        return docs

    except Exception as e:
        raise RuntimeError(f"Failed to load document '{filename}': {e}")


# ─────────────────────────────────────────────
#  Chunking
# ─────────────────────────────────────────────

def chunk_documents(docs: list) -> list:
    """Split documents into overlapping chunks."""
    try:
        splitter = RecursiveCharacterTextSplitter(
            chunk_size=CHUNK_SIZE,
            chunk_overlap=CHUNK_OVERLAP,
            separators=["\n\n", "\n", ".", " ", ""],
        )
        chunks = splitter.split_documents(docs)
        return chunks
    except Exception as e:
        raise RuntimeError(f"Failed to chunk documents: {e}")


# ─────────────────────────────────────────────
#  Vector store build / update
# ─────────────────────────────────────────────

def build_vectorstore(chunks: list) -> FAISS:
    """Create a FAISS vector store from document chunks."""
    try:
        embeddings = get_embedding_model()
        vectorstore = FAISS.from_documents(chunks, embeddings)
        return vectorstore
    except Exception as e:
        raise RuntimeError(f"Failed to build vector store: {e}")


def add_to_vectorstore(vectorstore: FAISS, chunks: list) -> FAISS:
    """Add new chunks to an existing FAISS vector store."""
    try:
        embeddings = get_embedding_model()
        vectorstore.add_documents(chunks)
        return vectorstore
    except Exception as e:
        raise RuntimeError(f"Failed to update vector store: {e}")


# ─────────────────────────────────────────────
#  Retrieval
# ─────────────────────────────────────────────

def retrieve_context(vectorstore: FAISS, query: str, k: int = TOP_K_RESULTS) -> str:
    """
    Retrieve the top-k most relevant chunks for a query.

    Returns:
        A single string of concatenated relevant passages,
        or an empty string if nothing is found.
    """
    try:
        if vectorstore is None:
            return ""
        results = vectorstore.similarity_search(query, k=k)
        if not results:
            return ""
        context = "\n\n---\n\n".join(doc.page_content for doc in results)
        return context
    except Exception as e:
        return f"[RAG retrieval error: {e}]"


# ─────────────────────────────────────────────
#  High-level helper used by app.py
# ─────────────────────────────────────────────

def process_uploaded_file(file_bytes: bytes, filename: str, vectorstore=None) -> FAISS:
    """
    Full pipeline: load → chunk → embed → store (or extend existing store).

    Args:
        file_bytes:   Raw file bytes.
        filename:     Original filename.
        vectorstore:  Existing FAISS store to extend, or None to create fresh.

    Returns:
        Updated FAISS vector store.
    """
    try:
        docs = load_document(file_bytes, filename)
        chunks = chunk_documents(docs)
        if vectorstore is None:
            vs = build_vectorstore(chunks)
        else:
            vs = add_to_vectorstore(vectorstore, chunks)
        return vs
    except Exception as e:
        raise RuntimeError(f"Failed to process file '{filename}': {e}")
