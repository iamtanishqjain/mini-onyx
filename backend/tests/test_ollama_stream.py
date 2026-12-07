import json

import httpx
import pytest

from services.ollama_service import ollama_service


def ndjson(*objects):
    return "".join(json.dumps(o) + "\n" for o in objects)


@pytest.fixture
def stream_body(monkeypatch):
    """Make chat_stream read a canned NDJSON body instead of calling Ollama."""

    def install(body, status=200):
        transport = httpx.MockTransport(lambda request: httpx.Response(status, text=body))
        original = httpx.AsyncClient

        def client(*args, **kwargs):
            kwargs["transport"] = transport
            return original(*args, **kwargs)

        monkeypatch.setattr(httpx, "AsyncClient", client)

    return install


async def collect():
    messages = [{"role": "user", "content": "hi"}]
    return [chunk async for chunk in ollama_service.chat_stream(messages)]


@pytest.mark.asyncio
async def test_tokens_are_yielded_in_order(stream_body):
    stream_body(
        ndjson(
            {"message": {"content": "Hel"}},
            {"message": {"content": "lo"}},
            {"done": True},
        )
    )

    assert await collect() == ["Hel", "lo"]


@pytest.mark.asyncio
async def test_an_error_line_raises_rather_than_ending_the_stream(stream_body):
    # Skipping it ended the stream with no tokens, so the caller showed an
    # empty reply and no sign that anything had failed.
    stream_body(ndjson({"error": "model 'nope' not found"}))

    with pytest.raises(RuntimeError, match="not found"):
        await collect()


@pytest.mark.asyncio
async def test_an_error_after_some_tokens_still_raises(stream_body):
    stream_body(
        ndjson(
            {"message": {"content": "partial"}},
            {"error": "context length exceeded"},
        )
    )

    with pytest.raises(RuntimeError, match="context length"):
        await collect()


@pytest.mark.asyncio
async def test_malformed_lines_are_skipped(stream_body):
    stream_body("not json\n" + ndjson({"message": {"content": "ok"}}, {"done": True}))

    assert await collect() == ["ok"]


@pytest.mark.asyncio
async def test_nothing_is_yielded_after_done(stream_body):
    stream_body(
        ndjson(
            {"message": {"content": "first"}},
            {"done": True},
            {"message": {"content": "should not arrive"}},
        )
    )

    assert await collect() == ["first"]


@pytest.mark.asyncio
async def test_a_refused_stream_carries_what_ollama_said(stream_body):
    # The streaming response has not read its body when the status is
    # checked, so .text raises ResponseNotRead until something reads it.
    # Unread, the refusal arrived as a bare "Client error '404 Not Found'".
    stream_body(json.dumps({"error": "model 'llama3' not found, try pulling it first"}), status=404)

    with pytest.raises(RuntimeError, match="try pulling it first"):
        await collect()


@pytest.mark.parametrize(
    "body",
    [
        pytest.param("<!doctype html><title>Vite</title>", id="html, not Ollama"),
        pytest.param("", id="an empty body"),
        pytest.param(ndjson(None), id="a null line"),
        pytest.param(ndjson("hello"), id="a bare string line"),
        pytest.param(ndjson({"message": None}), id="a null message"),
        pytest.param(ndjson({"message": {"content": ["a", "b"]}}), id="content that is not text"),
    ],
)
@pytest.mark.asyncio
async def test_a_stream_holding_no_reply_says_so(stream_body, body):
    # Every one of these ended the stream with no tokens and no error, so the
    # caller showed an empty reply with nothing to say why. The last three
    # raised AttributeError on .get instead, which reached the caller as one
    # SSE error event about NoneType.
    stream_body(body)

    with pytest.raises(RuntimeError, match="never said it had finished"):
        await collect()


@pytest.mark.asyncio
async def test_the_body_is_quoted_when_nothing_in_it_could_be_read(stream_body):
    stream_body("<!doctype html><title>Vite</title>")

    with pytest.raises(RuntimeError, match="Vite"):
        await collect()


@pytest.mark.asyncio
async def test_an_empty_reply_that_says_it_is_done_is_a_reply(stream_body):
    # The same as the non-streaming path, where "" is content and not a fault.
    stream_body(ndjson({"message": {"content": ""}, "done": True}))

    assert await collect() == []
