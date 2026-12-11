import httpx
import pytest

from app.core import config
from services.ollama_service import ollama_service


@pytest.fixture(autouse=True)
def restore_settings():
    original = config.settings.ollama_base_url
    yield
    config.settings.ollama_base_url = original


def test_the_service_follows_a_changed_base_url():
    # The instance is built at import time, so copying settings in __init__
    # meant a later change never reached it.
    config.settings.ollama_base_url = "http://ollama:11434"

    assert ollama_service.base_url == "http://ollama:11434"


def test_the_service_follows_changed_model_names():
    config.settings.ollama_chat_model = "mistral"
    config.settings.ollama_embed_model = "all-minilm"

    assert ollama_service.chat_model == "mistral"
    assert ollama_service.embed_model == "all-minilm"


@pytest.mark.asyncio
async def test_the_health_probe_gives_up_inside_the_healthcheck_window(monkeypatch):
    # A real socket, because MockTransport ignores timeouts entirely and would
    # pass whatever the probe does. The container healthcheck allows 5s.
    import socket
    import threading
    import time

    from app.core import config
    from services.ollama_service import ollama_service

    listener = socket.socket()
    listener.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    listener.bind(("127.0.0.1", 0))
    listener.listen(5)
    held = []

    def accept_and_hold():
        while True:
            try:
                held.append(listener.accept()[0])
            except OSError:
                return

    threading.Thread(target=accept_and_hold, daemon=True).start()
    monkeypatch.setattr(
        config.settings, "ollama_base_url", f"http://127.0.0.1:{listener.getsockname()[1]}"
    )

    try:
        started = time.perf_counter()
        connected, _, _ = await ollama_service.probe()
        assert connected is False
        took = time.perf_counter() - started
    finally:
        listener.close()
        for conn in held:
            conn.close()

    assert took < 4, f"the probe took {took:.2f}s, outliving the 5s healthcheck"


@pytest.mark.asyncio
async def test_the_probe_names_the_transport_failure(monkeypatch):
    # A bare false read the same for a wrong URL, a name that does not
    # resolve, a refused connection and an Ollama answering an error. Faked
    # rather than aimed at a dead port, which refuses on one platform and
    # hangs until the timeout on another.
    def refuse(request):
        raise httpx.ConnectError("[Errno 111] Connection refused")

    original = httpx.AsyncClient
    monkeypatch.setattr(
        httpx,
        "AsyncClient",
        lambda *a, **k: original(*a, **{**k, "transport": httpx.MockTransport(refuse)}),
    )
    monkeypatch.setattr(config.settings, "ollama_base_url", "http://ollama:11434")

    connected, reason, _ = await ollama_service.probe()

    assert connected is False
    assert "ConnectError" in reason
    assert "http://ollama:11434" in reason


@pytest.mark.asyncio
async def test_the_probe_reports_an_error_status_from_ollama(monkeypatch):
    transport = httpx.MockTransport(lambda request: httpx.Response(503))
    original = httpx.AsyncClient
    monkeypatch.setattr(
        httpx, "AsyncClient", lambda *a, **k: original(*a, **{**k, "transport": transport})
    )

    connected, reason, _ = await ollama_service.probe()

    assert connected is False
    assert "answered 503" in reason


def answering(monkeypatch, listing):
    """Point the service at an Ollama that answers 200 with this body."""
    transport = httpx.MockTransport(lambda request: httpx.Response(200, **listing))
    original = httpx.AsyncClient
    monkeypatch.setattr(
        httpx, "AsyncClient", lambda *a, **k: original(*a, **{**k, "transport": transport})
    )
    monkeypatch.setattr(config.settings, "ollama_chat_model", "llama3")
    monkeypatch.setattr(config.settings, "ollama_embed_model", "nomic-embed-text")


@pytest.mark.asyncio
async def test_the_probe_reports_no_reason_when_ollama_answers(monkeypatch):
    answering(monkeypatch, {"json": {"models": [{"name": "llama3:latest"},
                                                {"name": "nomic-embed-text:latest"}]}})

    assert await ollama_service.probe() == (True, None, [])


@pytest.mark.parametrize(
    ("listing", "missing"),
    [
        pytest.param(
            {"json": {"models": []}},
            ["llama3", "nomic-embed-text"],
            id="an Ollama with nothing pulled",
        ),
        pytest.param(
            {"json": {"models": [{"name": "llama3:latest"}]}},
            ["nomic-embed-text"],
            id="only the chat model pulled",
        ),
        pytest.param(
            {"json": {"models": [{"name": "llama3:8b"}, {"name": "nomic-embed-text:latest"}]}},
            ["llama3"],
            id="a different tag of the chat model",
        ),
        pytest.param({"text": "<html>not ollama</html>"}, [], id="a listing it cannot read"),
        pytest.param({"json": {"models": "not a list"}}, [], id="models of the wrong shape"),
        pytest.param({"json": ["not", "an object"]}, [], id="a listing that is not an object"),
    ],
)
@pytest.mark.asyncio
async def test_the_probe_names_a_configured_model_that_is_not_pulled(
    monkeypatch, listing, missing
):
    # An Ollama that is up but holds nothing to chat or embed with answered
    # the probe as connected, so /health said ok and the first chat failed
    # with Ollama's own "model 'llama3' not found, try pulling it first".
    # A listing this cannot read is no evidence, so it claims nothing.
    answering(monkeypatch, listing)

    assert await ollama_service.probe() == (True, None, missing)


@pytest.mark.asyncio
async def test_one_model_configured_for_both_jobs_is_named_once(monkeypatch):
    answering(monkeypatch, {"json": {"models": []}})
    monkeypatch.setattr(config.settings, "ollama_embed_model", "llama3")

    assert (await ollama_service.probe())[2] == ["llama3"]


@pytest.mark.asyncio
async def test_the_url_a_call_sends_has_no_double_slash(monkeypatch):
    # The whole point of trimming the setting: the request that goes out
    # asks for /api/tags, not //api/tags, whichever way it was written.
    from app.core.config import Settings

    asked = []

    def record(request):
        asked.append(str(request.url))
        return httpx.Response(200, json={"models": []})

    original = httpx.AsyncClient
    monkeypatch.setattr(
        httpx,
        "AsyncClient",
        lambda *a, **k: original(*a, **{**k, "transport": httpx.MockTransport(record)}),
    )
    monkeypatch.setattr(
        config.settings,
        "ollama_base_url",
        Settings(ollama_base_url="http://localhost:11434/").ollama_base_url,
    )

    await ollama_service.probe()

    assert asked == ["http://localhost:11434/api/tags"]
