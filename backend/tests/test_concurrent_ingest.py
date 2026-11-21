"""Concurrent writes to one collection.

Saving runs in a worker thread, so the store is reachable from more than one
thread and writes take a lock. Nothing exercised that under load, which is
where a change to the locking would break things quietly.
"""
import asyncio
import json

import pytest

from app.core import config
from services.rag_service import RAGService


def body(marker: str) -> bytes:
    # Distinct sentences, so a duplicate chunk means a lost write rather than
    # repeated source text.
    return " ".join(f"Sentence {i} about {marker}." for i in range(12)).encode()


@pytest.fixture
def service(monkeypatch, tmp_path):
    monkeypatch.setattr(config.settings, "chroma_persist_dir", str(tmp_path))
    monkeypatch.setattr(config.settings, "chunk_size", 60)
    monkeypatch.setattr(config.settings, "chunk_overlap", 10)

    async def embed_batch(texts):
        await asyncio.sleep(0)  # a real await, so the ingests interleave
        return [[float(len(t)), 1.0] for t in texts]

    monkeypatch.setattr("services.rag_service.ollama_service.embed_batch", embed_batch)
    return RAGService()


def stored_sources(service, name):
    return {c["metadata"]["source"] for c in service.store.collections[name]}


def on_disk(service, name):
    return json.loads((service.store.persist_dir / f"{name}.json").read_text())


@pytest.mark.asyncio
async def test_concurrent_documents_all_survive(service):
    names = [f"doc{i}.txt" for i in range(12)]

    await asyncio.gather(
        *(service.ingest_document(name, body(name), "shared") for name in names)
    )

    assert stored_sources(service, "shared") == set(names)


@pytest.mark.asyncio
async def test_what_is_in_memory_is_what_reached_the_disk(service):
    names = [f"doc{i}.txt" for i in range(12)]

    await asyncio.gather(
        *(service.ingest_document(name, body(name), "shared") for name in names)
    )

    assert len(on_disk(service, "shared")) == len(service.store.collections["shared"])


@pytest.mark.asyncio
async def test_the_same_file_at_once_leaves_one_copy(service):
    # Each ingest replaces that file's chunks, so eight of them racing should
    # end where one of them would.
    _, baseline = await service.ingest_document("same.txt", body("same"), "one")

    await asyncio.gather(
        *(service.ingest_document("same.txt", body("same"), "eight") for _ in range(8))
    )

    assert len(service.store.collections["eight"]) == baseline


@pytest.mark.asyncio
async def test_a_delete_racing_ingests_leaves_a_consistent_store(service):
    await service.ingest_document("a.txt", body("a"), "mixed")

    results = await asyncio.gather(
        service.ingest_document("b.txt", body("b"), "mixed"),
        service.delete_collection("mixed"),
        service.ingest_document("c.txt", body("c"), "mixed"),
        return_exceptions=True,
    )

    assert not [r for r in results if isinstance(r, Exception)]
    # Which of them lands last is not fixed, so the invariant is that memory
    # and disk tell the same story either way.
    collection = service.store.collections.get("mixed")
    path = service.store.persist_dir / "mixed.json"
    if collection is None:
        assert not path.exists()
    else:
        assert path.exists()
        assert len(on_disk(service, "mixed")) == len(collection)
