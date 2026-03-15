"""
Vector database abstraction — supports Chroma and FAISS.

Provides document ingestion (chunking + embedding) and retrieval.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

from configs.settings import settings

logger = logging.getLogger(__name__)

_vectorstore_instance = None


def _get_embeddings():
    """Return an embeddings model, falling back to a deterministic fake."""
    if settings.openai_api_key:
        from langchain_openai import OpenAIEmbeddings

        return OpenAIEmbeddings(
            model=settings.embedding_model,
            api_key=settings.openai_api_key,
        )

    logger.warning("No OpenAI key — using deterministic fake embeddings for demo.")
    from langchain_community.embeddings import FakeEmbeddings

    return FakeEmbeddings(size=384)


def get_text_splitter() -> RecursiveCharacterTextSplitter:
    return RecursiveCharacterTextSplitter(
        chunk_size=settings.chunk_size,
        chunk_overlap=settings.chunk_overlap,
        separators=["\n\n", "\n", ". ", " ", ""],
    )


def get_vectorstore(collection_name: str = "research_docs"):
    """Singleton accessor for the vector store."""
    global _vectorstore_instance
    if _vectorstore_instance is not None:
        return _vectorstore_instance

    embeddings = _get_embeddings()

    if settings.vector_db == "chroma":
        from langchain_chroma import Chroma

        persist_dir = settings.chroma_persist_dir
        Path(persist_dir).mkdir(parents=True, exist_ok=True)

        _vectorstore_instance = Chroma(
            collection_name=collection_name,
            embedding_function=embeddings,
            persist_directory=persist_dir,
        )
    else:
        from langchain_community.vectorstores import FAISS

        _vectorstore_instance = FAISS.from_texts(
            ["initialisation placeholder"],
            embeddings,
        )

    logger.info("Vector store initialised (%s)", settings.vector_db)
    return _vectorstore_instance


def ingest_documents(file_paths: list[str | Path]) -> int:
    """
    Load files, chunk them, embed, and store in the vector DB.
    Returns the number of chunks ingested.
    """
    from langchain_community.document_loaders import (
        PyPDFLoader,
        TextLoader,
    )

    all_docs: list[Document] = []

    for fp in file_paths:
        fp = Path(fp)
        if not fp.exists():
            logger.warning("File not found, skipping: %s", fp)
            continue

        if fp.suffix.lower() == ".pdf":
            loader = PyPDFLoader(str(fp))
        else:
            loader = TextLoader(str(fp), encoding="utf-8")

        docs = loader.load()
        for doc in docs:
            doc.metadata["source"] = str(fp.name)
        all_docs.extend(docs)

    if not all_docs:
        logger.warning("No documents loaded.")
        return 0

    splitter = get_text_splitter()
    chunks = splitter.split_documents(all_docs)

    vs = get_vectorstore()
    vs.add_documents(chunks)

    logger.info("Ingested %d chunks from %d files.", len(chunks), len(file_paths))
    return len(chunks)


def retrieve(query: str, k: int | None = None) -> list[Document]:
    """Retrieve the top-k most relevant chunks for a query."""
    k = k or settings.max_research_results
    vs = get_vectorstore()
    try:
        results = vs.similarity_search(query, k=k)
    except Exception as exc:
        logger.error("Retrieval failed: %s", exc)
        results = []
    return results


def format_retrieved_context(docs: list[Document]) -> str:
    """Format a list of Documents into a single string for prompt injection."""
    if not docs:
        return "(No relevant documents found in the knowledge base.)"

    parts: list[str] = []
    for i, doc in enumerate(docs, 1):
        source = doc.metadata.get("source", "unknown")
        parts.append(f"[Source {i}: {source}]\n{doc.page_content}")
    return "\n\n---\n\n".join(parts)
