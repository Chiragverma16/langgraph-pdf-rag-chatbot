"""Helpers for listing conversations and their attached documents."""
from backend.graph import checkpointer
from backend.ingestion import thread_document_metadata, thread_has_document  # noqa: F401


def retrieve_all_threads() -> list:
    all_threads = set()
    for checkpoint in checkpointer.list(None):
        all_threads.add(checkpoint.config["configurable"]["thread_id"])
    return list(all_threads)
