import asyncio

import httpx
import pytest

from services.ollama_service import ollama_service


@pytest.fixture
def respond(monkeypatch):
    """Answer every Ollama call with one canned JSON response."""

    def install(payload, status=200):
        transport = httpx.MockTransport(
            lambda request: httpx.Response(status, json=payload)
        )
        original = httpx.AsyncClient

        def client(*args, **kwargs):
            kwargs["transport"] = transport
            return original(*args, **kwargs)

        monkeypatch.setattr(httpx, "AsyncClient", client)

    return install


@pytest.mark.asyncio
async def test_embed_returns_the_vector(respond):
    respond({"embedding": [0.1, 0.2, 0.3]})

    assert await ollama_service.embed("hello") == [0.1, 0.2, 0.3]


@pytest.mark.asyncio
async def test_embed_names_the_model_when_it_cannot_embed(respond):
    # Pointing OLLAMA_EMBED_MODEL at a chat model used to surface as a bare
    # KeyError('embedding') reading "Ingestion failed: 'embedding'".
    respond({"error": "does not support embeddings"})

    with pytest.raises(RuntimeError, match="did not return an embedding"):
        await ollama_service.embed("hello")


@pytest.mark.asyncio
async def test_embed_rejects_an_empty_vector(respond):
    respond({"embedding": []})

    with pytest.raises(RuntimeError, match="did not return an embedding"):
        await ollama_service.embed("hello")


@pytest.mark.asyncio
async def test_embed_batch_keeps_the_input_order(respond):
    respond({"embedding": [1.0]})

    assert await ollama_service.embed_batch(["a", "b", "c"]) == [[1.0], [1.0], [1.0]]


@pytest.mark.asyncio
async def test_chat_returns_the_message_content(respond):
    respond({"message": {"content": "Hello there"}})

    assert await ollama_service.chat([{"role": "user", "content": "hi"}]) == "Hello there"


@pytest.mark.asyncio
async def test_list_models_returns_the_models(respond):
    respond({"models": [{"name": "llama3"}]})

    assert await ollama_service.list_models() == [{"name": "llama3"}]



@pytest.mark.asyncio
async def test_embed_batch_sends_several_at_once(monkeypatch):
    # One request per chunk, strictly sequential, cost the sum of every round
    # trip: 16.8s for 359 chunks at 40ms against 4.2s four at a time.
    from app.core import config

    monkeypatch.setattr(config.settings, "embed_concurrency", 4)
    in_flight, peak = 0, 0

    async def embed(text):
        nonlocal in_flight, peak
        in_flight += 1
        peak = max(peak, in_flight)
        await asyncio.sleep(0.01)
        in_flight -= 1
        return [1.0]

    monkeypatch.setattr(ollama_service, "embed", embed)

    await ollama_service.embed_batch([str(i) for i in range(12)])

    assert peak > 1, "the requests went out one at a time"
    assert peak <= 4, "the concurrency limit was not respected"


@pytest.mark.asyncio
async def test_embed_batch_stops_the_queue_when_one_call_fails(monkeypatch):
    from app.core import config

    monkeypatch.setattr(config.settings, "embed_concurrency", 2)
    started = []

    async def embed(text):
        started.append(text)
        await asyncio.sleep(0.01)
        raise RuntimeError("model gone")

    monkeypatch.setattr(ollama_service, "embed", embed)

    with pytest.raises(RuntimeError, match="model gone"):
        await ollama_service.embed_batch([str(i) for i in range(20)])

    # The ones still waiting on the semaphore are cancelled, not sent.
    assert len(started) < 20


@pytest.mark.asyncio
async def test_ingest_embeds_through_embed_batch(monkeypatch, tmp_path):
    # ingest_document had its own sequential loop, so the helper written for
    # this job was never used and the two could drift.
    from app.core import config
    from services.rag_service import RAGService

    monkeypatch.setattr(config.settings, "chroma_persist_dir", str(tmp_path))
    service = RAGService()
    calls = []

    async def embed_batch(texts):
        calls.append(len(texts))
        return [[1.0] for _ in texts]

    monkeypatch.setattr("services.rag_service.ollama_service.embed_batch", embed_batch)

    _, chunks_added = await service.ingest_document(
        "report.txt", b"one sentence. two sentence.", "docs"
    )

    assert calls == [chunks_added]


NOT_PULLED = "model 'llama3' not found, try pulling it first"


@pytest.mark.asyncio
async def test_a_refused_chat_carries_what_ollama_said(respond):
    # httpx raise_for_status reports the status line and an MDN link and
    # nothing from the body, so this reached the caller as "Client error
    # '404 Not Found'" with no sign of which model or what to run.
    respond({"error": NOT_PULLED}, status=404)

    with pytest.raises(RuntimeError, match=NOT_PULLED):
        await ollama_service.chat([{"role": "user", "content": "hi"}])


@pytest.mark.asyncio
async def test_a_refused_embed_carries_what_ollama_said(respond):
    respond({"error": NOT_PULLED}, status=404)

    with pytest.raises(RuntimeError, match=NOT_PULLED):
        await ollama_service.embed("hello")


@pytest.mark.asyncio
async def test_a_refusal_with_no_error_field_falls_back_to_the_body(respond):
    # A proxy in front of Ollama answers in its own shape, or in HTML.
    respond("upstream connect error", status=502)

    with pytest.raises(RuntimeError, match="upstream connect error"):
        await ollama_service.embed("hello")


@pytest.mark.asyncio
async def test_a_refusal_with_an_empty_body_still_names_the_status(monkeypatch):
    transport = httpx.MockTransport(lambda request: httpx.Response(503, text=""))
    original = httpx.AsyncClient
    monkeypatch.setattr(
        httpx, "AsyncClient", lambda *a, **kw: original(*a, **{**kw, "transport": transport})
    )

    with pytest.raises(RuntimeError, match="503: the body said nothing"):
        await ollama_service.embed("hello")


@pytest.mark.asyncio
async def test_a_refusal_quotes_only_as_much_of_the_body_as_it_needs(respond):
    # An HTML error page from a proxy has no error field, so the fallback is
    # the body itself. In full it became the detail of the 500 and a single
    # SSE error event: a page of markup where the reply belongs.
    respond("<html><body>" + "x" * 4000 + "</body></html>", status=502)

    with pytest.raises(RuntimeError) as raised:
        await ollama_service.embed("hello")

    assert len(str(raised.value)) < 300
