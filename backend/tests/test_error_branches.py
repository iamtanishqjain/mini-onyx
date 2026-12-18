"""The failure paths nothing else reaches.

Each of these is a branch the rest of the suite leaves untouched, which is
where a regression would sit unnoticed.
"""
import io

import pytest
from fastapi.testclient import TestClient
from starlette.datastructures import UploadFile

from app.main import app

client = TestClient(app)


@pytest.mark.asyncio
async def test_an_upload_with_no_reported_size_is_still_bounded(monkeypatch):
    # The limit is applied to file.size before the body is read. A parser
    # that reports no size has to fall through to the check after it, which
    # a multipart request never exercises because the size is always there.
    from fastapi import HTTPException

    from app.core import config
    from app.routers.rag import IngestForm, ingest_document

    monkeypatch.setattr(config.settings, "max_upload_mb", 1)
    oversized = UploadFile(
        file=io.BytesIO(b"x" * (2 * 1024 * 1024)), filename="big.txt", size=None
    )

    with pytest.raises(HTTPException) as raised:
        await ingest_document(IngestForm(file=oversized, collection_name="docs"))

    assert raised.value.status_code == 413


def test_an_unexpected_ingestion_failure_is_a_500(monkeypatch):
    from app.routers import rag as rag_route

    async def boom(filename, file_bytes, collection_name):
        raise RuntimeError("the disk went away")

    monkeypatch.setattr(rag_route.rag_service, "ingest_document", boom)

    response = client.post(
        "/rag/ingest", files={"file": ("a.txt", b"hello there", "text/plain")}
    )

    assert response.status_code == 500
    assert "Ingestion failed" in response.json()["detail"]


def test_a_failure_listing_collections_is_a_500(monkeypatch):
    from app.routers import rag as rag_route

    def boom():
        raise RuntimeError("the store went away")

    monkeypatch.setattr(rag_route.rag_service, "list_collections", boom)

    response = client.get("/rag/collections")

    assert response.status_code == 500


@pytest.mark.asyncio
async def test_blank_lines_in_the_stream_are_skipped(monkeypatch):
    # Ollama's NDJSON can carry them, and a blank line is not valid JSON.
    import json

    import httpx

    from services.ollama_service import ollama_service

    body = "\n".join(
        [
            "",
            json.dumps({"message": {"content": "one"}}),
            "",
            "   ",
            json.dumps({"message": {"content": "two"}}),
            json.dumps({"done": True}),
        ]
    )
    transport = httpx.MockTransport(lambda request: httpx.Response(200, text=body))
    original = httpx.AsyncClient
    monkeypatch.setattr(
        httpx, "AsyncClient", lambda *a, **k: original(*a, **{**k, "transport": transport})
    )

    chunks = [
        chunk
        async for chunk in ollama_service.chat_stream([{"role": "user", "content": "hi"}])
    ]

    assert chunks == ["one", "two"]


def test_removing_a_source_from_a_collection_that_does_not_exist(tmp_path):
    from services.rag_service import SimpleVectorStore

    assert SimpleVectorStore(str(tmp_path)).remove_source("nope", "a.txt") == 0


@pytest.mark.asyncio
async def test_deleting_a_collection_that_does_not_exist_returns_false(monkeypatch, tmp_path):
    from app.core import config
    from services.rag_service import RAGService

    monkeypatch.setattr(config.settings, "chroma_persist_dir", str(tmp_path))

    assert await RAGService().delete_collection("nope") is False


@pytest.mark.asyncio
async def test_building_context_from_an_empty_collection(monkeypatch, tmp_path):
    # It exists but every chunk was removed, so there is nothing to ground on
    # and the caller gets the empty pair rather than a half-built prompt.
    from app.core import config
    from services.rag_service import RAGService

    monkeypatch.setattr(config.settings, "chroma_persist_dir", str(tmp_path))
    service = RAGService()

    async def embed(text, client=None):
        return [1.0]

    monkeypatch.setattr("services.rag_service.ollama_service.embed", embed)
    service.store.add(
        name="docs",
        ids=["1"],
        embeddings=[[1.0]],
        documents=["x"],
        metadatas=[{"source": "a.txt"}],
    )
    service.store.remove_source("docs", "a.txt")

    assert await service.build_context("anything", "docs", 5) == ("", [])


def point_at_ollama(monkeypatch, handler):
    """Answer every call to Ollama with this handler."""
    import httpx

    original = httpx.AsyncClient
    monkeypatch.setattr(
        httpx,
        "AsyncClient",
        lambda *a, **k: original(*a, **{**k, "transport": httpx.MockTransport(handler)}),
    )


@pytest.fixture
def a_collection_named_docs(monkeypatch):
    """A query is refused before it embeds if the collection is not there."""
    from app.routers import rag as rag_route

    monkeypatch.setitem(rag_route.rag_service.store.collections, "docs", [])


CALLS = {
    "ingest": lambda: client.post(
        "/rag/ingest",
        files={"file": ("a.txt", b"one sentence.", "text/plain")},
        data={"collection_name": "docs"},
    ),
    "query": lambda: client.post(
        "/rag/query", json={"query": "hi", "collection_name": "docs"}
    ),
    "chat": lambda: client.post(
        "/chat/", json={"messages": [{"role": "user", "content": "hi"}]}
    ),
    "chat stream": lambda: client.post(
        "/chat/stream",
        json={
            "messages": [{"role": "user", "content": "hi"}],
            "use_rag": True,
            "collection_name": "docs",
        },
    ),
}


@pytest.mark.parametrize("call", CALLS.values(), ids=CALLS)
def test_a_stopped_ollama_answers_503(monkeypatch, call, a_collection_named_docs):
    # A 500 reads as this service having a bug, so a stopped Ollama had
    # callers and proxies looking here and not retrying, while /models
    # answered the same condition 503.
    import httpx

    def refuse(request):
        raise httpx.ConnectError("[Errno 111] Connection refused")

    point_at_ollama(monkeypatch, refuse)

    response = call()

    assert response.status_code == 503
    assert "Could not reach Ollama" in response.json()["detail"]


@pytest.mark.parametrize("call", CALLS.values(), ids=CALLS)
def test_an_ollama_that_refuses_the_call_answers_502(
    monkeypatch, call, a_collection_named_docs
):
    # What a model nobody pulled looks like. Ollama answered, so this is not
    # 503, and it is not this service's fault either.
    import httpx

    point_at_ollama(
        monkeypatch,
        lambda request: httpx.Response(
            404, json={"error": "model 'llama3' not found, try pulling it first"}
        ),
    )

    response = call()

    assert response.status_code == 502
    assert "try pulling it first" in response.json()["detail"]


@pytest.mark.parametrize("call", CALLS.values(), ids=CALLS)
def test_a_generation_that_outran_the_timeout_answers_504(
    monkeypatch, call, a_collection_named_docs
):
    # It read as "Could not reach Ollama", which sends whoever asked to look
    # at their networking while Ollama is sitting there generating. The
    # streaming endpoint has no such ceiling on an answer: its timeout
    # applies between tokens, so only the whole-answer calls hit this.
    import httpx

    def too_slow(request):
        raise httpx.ReadTimeout("timed out", request=request)

    point_at_ollama(monkeypatch, too_slow)

    response = call()

    assert response.status_code == 504
    assert "did not finish within the timeout" in response.json()["detail"]


@pytest.mark.parametrize("call", CALLS.values(), ids=CALLS)
def test_a_connect_timeout_is_still_unreachable(
    monkeypatch, call, a_collection_named_docs
):
    # Nothing accepted the connection, so this one is not 504: it is the
    # same as a refused connection.
    import httpx

    def no_answer(request):
        raise httpx.ConnectTimeout("timed out", request=request)

    point_at_ollama(monkeypatch, no_answer)

    assert call().status_code == 503
