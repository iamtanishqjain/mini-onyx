import asyncio

import httpx
import pytest

from services.ollama_service import SSL_CONTEXT, ollama_service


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

    async def embed(text, client=None):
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

    async def embed(text, client=None):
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
HI = [{"role": "user", "content": "hi"}]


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


@pytest.mark.asyncio
async def test_chat_returns_the_content(respond):
    respond({"message": {"role": "assistant", "content": "hello"}})

    assert await ollama_service.chat([{"role": "user", "content": "hi"}]) == "hello"


@pytest.mark.asyncio
async def test_an_empty_reply_is_content_not_a_failure(respond):
    # A model can legitimately answer with nothing, so "" is a reply.
    respond({"message": {"content": ""}})

    assert await ollama_service.chat([{"role": "user", "content": "hi"}]) == ""


@pytest.mark.asyncio
async def test_chat_reports_an_error_the_body_carries_with_a_200(respond):
    # Ollama answers a context that overflows this way. Indexing straight
    # through raised KeyError('message'), reaching the caller as
    # "Ollama error: 'message'", which names nothing.
    respond({"error": "context length exceeded"})

    with pytest.raises(RuntimeError, match="context length exceeded"):
        await ollama_service.chat([{"role": "user", "content": "hi"}])


@pytest.mark.parametrize(
    "body",
    [
        pytest.param({}, id="nothing at all"),
        pytest.param({"message": {}}, id="a message with no content"),
        pytest.param({"message": None}, id="a null message"),
        pytest.param({"message": {"content": None}}, id="a null content"),
        pytest.param(["not", "an object"], id="not an object"),
    ],
)
@pytest.mark.asyncio
async def test_chat_names_a_reply_it_cannot_read(respond, body):
    # A null content used to get as far as ChatResponse, whose content is a
    # str, so the 500 carried a pydantic validation error as its detail.
    respond(body)

    with pytest.raises(RuntimeError, match="no message"):
        await ollama_service.chat([{"role": "user", "content": "hi"}])


@pytest.mark.parametrize(
    "call",
    [
        pytest.param(lambda: ollama_service.chat([{"role": "user", "content": "hi"}]), id="chat"),
        pytest.param(lambda: ollama_service.embed("hello"), id="embed"),
    ],
)
@pytest.mark.asyncio
async def test_a_reply_that_is_not_json_names_the_url(monkeypatch, call):
    # OLLAMA_BASE_URL pointing at a frontend dev server, which answers 200
    # with HTML. The parse raised before any shape check, so the caller got
    # "Ollama error: Expecting value: line 1 column 1 (char 0)".
    transport = httpx.MockTransport(
        lambda request: httpx.Response(200, text="<!doctype html><title>Vite</title>")
    )
    original = httpx.AsyncClient
    monkeypatch.setattr(
        httpx, "AsyncClient", lambda *a, **kw: original(*a, **{**kw, "transport": transport})
    )

    with pytest.raises(RuntimeError, match="probably not Ollama"):
        await call()


async def drain_stream():
    return [chunk async for chunk in ollama_service.chat_stream(HI)]


@pytest.mark.parametrize(
    "call",
    [
        pytest.param(ollama_service.probe, id="probe"),
        pytest.param(ollama_service.list_models, id="list_models"),
        pytest.param(lambda: ollama_service.chat(HI), id="chat"),
        pytest.param(drain_stream, id="chat_stream"),
        pytest.param(lambda: ollama_service.embed("hello"), id="embed"),
    ],
)
@pytest.mark.asyncio
async def test_every_call_is_handed_the_one_tls_context(monkeypatch, call):
    # Without it httpx builds a context per client, which reads and parses
    # certifi's CA bundle each time: 377ms a client here, and an ingest is one
    # embed call per chunk.
    handed = []
    original = httpx.AsyncClient
    transport = httpx.MockTransport(
        lambda request: httpx.Response(
            200, json={"models": [], "message": {"content": "hi"}, "embedding": [1.0]}
        )
    )

    def client(*args, **kwargs):
        handed.append(kwargs.get("verify"))
        return original(*args, **{**kwargs, "transport": transport})

    monkeypatch.setattr(httpx, "AsyncClient", client)

    await call()

    assert handed == [SSL_CONTEXT]


def counting_clients(monkeypatch, respond):
    """Count the clients the service builds, answering through MockTransport."""
    built = []
    original = httpx.AsyncClient
    transport = httpx.MockTransport(respond)

    def client(*args, **kwargs):
        built.append(1)
        return original(*args, **{**kwargs, "transport": transport})

    monkeypatch.setattr(httpx, "AsyncClient", client)
    return built


@pytest.mark.asyncio
async def test_a_document_embeds_down_one_client(monkeypatch):
    # A client each meant a connection each: a 400 chunk document opened 400
    # and left 400 sockets in TIME_WAIT, and the limit is 5000 chunks.
    built = counting_clients(
        monkeypatch, lambda request: httpx.Response(200, json={"embedding": [1.0]})
    )

    await ollama_service.embed_batch([str(i) for i in range(20)])

    assert len(built) == 1


@pytest.mark.asyncio
async def test_a_single_embed_still_opens_its_own_client(monkeypatch):
    built = counting_clients(
        monkeypatch, lambda request: httpx.Response(200, json={"embedding": [1.0]})
    )

    await ollama_service.embed("hello")

    assert len(built) == 1


@pytest.mark.asyncio
async def test_a_failure_mid_document_reaches_the_caller_as_itself(monkeypatch):
    # The shared client closes when the batch leaves its block, so the
    # cancelled requests are waited on first. Closing it under them would
    # report "the client has been closed" instead of what actually failed.
    from app.core import config

    monkeypatch.setattr(config.settings, "embed_concurrency", 2)
    answered = []

    def respond(request):
        answered.append(1)
        if len(answered) == 3:
            return httpx.Response(500, json={"error": "model gone"})
        return httpx.Response(200, json={"embedding": [1.0]})

    counting_clients(monkeypatch, respond)

    with pytest.raises(RuntimeError, match="model gone"):
        await ollama_service.embed_batch([str(i) for i in range(40)])
