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
