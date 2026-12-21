"""PDF ingestion and per-thread retrievers.

Each chat thread gets its own FAISS index. Indexes are kept in memory and also
saved to disk, so a thread's PDF is still searchable after the app restarts.
"""
from __future__ import annotations

import json
import os
import re
import tempfile
from pathlib import Path
from typing import Any, Dict, Optional

from langchain_community.document_loaders import PyPDFLoader
from langchain_community.vectorstores import FAISS
from langchain_text_splitters import RecursiveCharacterTextSplitter

from backend.config import CHUNK_OVERLAP, CHUNK_SIZE, RETRIEVER_K, VECTORSTORE_DIR
from backend.llm import get_embeddings

_THREAD_RETRIEVERS: Dict[str, Any] = {}
_THREAD_METADATA: Dict[str, dict] = {}


def _thread_dir(thread_id: str) -> Path:
    # Sanitise the id so it can never escape the vectorstore directory.
    safe = re.sub(r"[^A-Za-z0-9_-]", "_", str(thread_id))
    return Path(VECTORSTORE_DIR) / safe


def _make_retriever(vector_store: FAISS):
    return vector_store.as_retriever(
        search_type="similarity", search_kwargs={"k": RETRIEVER_K}
    )


def _load_metadata_from_disk(thread_id: str) -> dict:
    meta_path = _thread_dir(thread_id) / "metadata.json"
    if meta_path.exists():
        try:
            return json.loads(meta_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return {}
    return {}


def _get_retriever(thread_id: Optional[str]):
    """Return the retriever for a thread: from memory, else from disk, else None."""
    if not thread_id:
        return None
    key = str(thread_id)
    if key in _THREAD_RETRIEVERS:
        return _THREAD_RETRIEVERS[key]

    folder = _thread_dir(key)
    if (folder / "index.faiss").exists():
        try:
            # These index files are written by this app itself, so loading the
            # pickled docstore is safe here.
            store = FAISS.load_local(
                str(folder), get_embeddings(), allow_dangerous_deserialization=True
            )
        except Exception:
            return None
        _THREAD_RETRIEVERS[key] = _make_retriever(store)
        _THREAD_METADATA[key] = _load_metadata_from_disk(key)
        return _THREAD_RETRIEVERS[key]
    return None


def ingest_pdf(file_bytes: bytes, thread_id: str, filename: Optional[str] = None) -> dict:
    """Build a FAISS index for the uploaded PDF and attach it to the thread.

    Returns a summary dict that can be surfaced in the UI.
    """
    if not file_bytes:
        raise ValueError("No bytes received for ingestion.")

    with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as temp_file:
        temp_file.write(file_bytes)
        temp_path = temp_file.name

    try:
        docs = PyPDFLoader(temp_path).load()

        splitter = RecursiveCharacterTextSplitter(
            chunk_size=CHUNK_SIZE,
            chunk_overlap=CHUNK_OVERLAP,
            separators=["\n\n", "\n", " ", ""],
        )
        chunks = splitter.split_documents(docs)

        vector_store = FAISS.from_documents(chunks, get_embeddings())

        key = str(thread_id)
        summary = {
            "filename": filename or os.path.basename(temp_path),
            "documents": len(docs),
            "chunks": len(chunks),
        }

        # Persist so the index survives an app restart.
        folder = _thread_dir(key)
        folder.mkdir(parents=True, exist_ok=True)
        vector_store.save_local(str(folder))
        (folder / "metadata.json").write_text(json.dumps(summary), encoding="utf-8")

        _THREAD_RETRIEVERS[key] = _make_retriever(vector_store)
        _THREAD_METADATA[key] = summary
        return summary
    finally:
        # The FAISS store keeps copies of the text, so the temp file is safe to remove.
        try:
            os.remove(temp_path)
        except OSError:
            pass


def thread_has_document(thread_id: str) -> bool:
    return _get_retriever(thread_id) is not None


def thread_document_metadata(thread_id: str) -> dict:
    key = str(thread_id)
    if key in _THREAD_METADATA:
        return _THREAD_METADATA[key]
    return _load_metadata_from_disk(key)
