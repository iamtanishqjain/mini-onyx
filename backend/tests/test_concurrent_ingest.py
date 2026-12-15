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

# A loop that is blocked ticks at most once, so a handful of ticks settles
# it either way. The bar was 10, and an idle 200ms window only manages about
# 13 against a 15.6ms Windows timer, so a busy machine failed it with nothing
# wrong: 9 ticks is a scheduler having a slow moment, not a frozen loop.
UNBLOCKED_TICKS = 3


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


@pytest.mark.asyncio
async def test_reading_a_document_does_not_block_the_event_loop(monkeypatch, tmp_path):
    # Parsing is pure CPU and ran on the loop thread. A 101 KB docx of
    # paragraphs and tables measured 1585ms of it, so every other request
    # waited that out, a chat mid-stream included. Stood in for here by a
    # parser that takes 200ms, with a heartbeat for the requests it would
    # have frozen.
    import time

    monkeypatch.setattr(config.settings, "chroma_persist_dir", str(tmp_path))
    service = RAGService()

    def slow_parse(filename, file_bytes):
        time.sleep(0.2)
        return "a sentence. another sentence."

    async def embed_batch(texts):
        return [[1.0] for _ in texts]

    monkeypatch.setattr("services.rag_service.parse_file", slow_parse)
    monkeypatch.setattr("services.rag_service.ollama_service.embed_batch", embed_batch)

    ticks = 0

    async def heartbeat():
        nonlocal ticks
        while True:
            await asyncio.sleep(0.01)
            ticks += 1

    beat = asyncio.create_task(heartbeat())
    try:
        _, added = await service.ingest_document("report.docx", b"payload", "docs")
    finally:
        beat.cancel()

    assert added > 0
    # 200ms of parsing against a 10ms heartbeat. On the loop thread it got
    # through one tick; off it, most of twenty.
    assert ticks >= UNBLOCKED_TICKS, f"the loop only ticked {ticks} times"


@pytest.mark.asyncio
async def test_scoring_a_query_does_not_block_the_event_loop(monkeypatch, tmp_path):
    # Cosine similarity against every chunk, in pure Python, on the loop
    # thread: 1.76s for a 30,000 chunk collection of 768 number vectors, which
    # is six documents at the chunk limit. Stood in for here by scoring that
    # takes 200ms, with a heartbeat for the requests it would have frozen.
    import time

    monkeypatch.setattr(config.settings, "chroma_persist_dir", str(tmp_path))
    service = RAGService()
    service.store.collections["docs"] = []

    async def embed(text, client=None):
        return [1.0]

    def slow_query(name, query_embedding, top_k):
        time.sleep(0.2)
        return []

    monkeypatch.setattr("services.rag_service.ollama_service.embed", embed)
    monkeypatch.setattr(service.store, "query", slow_query)

    ticks = 0

    async def heartbeat():
        nonlocal ticks
        while True:
            await asyncio.sleep(0.01)
            ticks += 1

    beat = asyncio.create_task(heartbeat())
    try:
        assert await service.query("anything", "docs") == []
    finally:
        beat.cancel()

    assert ticks >= UNBLOCKED_TICKS, f"the loop only ticked {ticks} times"
