"""The published contract has to match what the routes actually answer.

Every deliberate error status below is one some earlier change made
meaningful. None of them appeared in the schema, so a client reading /docs
or generating from the spec saw only 200.
"""
import pytest
from fastapi.testclient import TestClient

from app.main import app

client = TestClient(app)


@pytest.fixture(scope="module")
def spec():
    return app.openapi()


@pytest.fixture
def rebuilt_main():
    """Rebuild app.main under different settings, then put it back.

    The middleware is wired while the module is imported, so a setting only
    reaches it through a reload. Left reloaded, the module keeps an app built
    with this test's settings, and the next test to import app.main at call
    time reads them as the app's own.
    """
    import importlib

    import app.main
    from app.core import config

    def rebuild(**settings):
        for name, value in settings.items():
            setattr(config.settings, name, value)
        return importlib.reload(app.main).app

    originals = dict(config.settings.__dict__)
    try:
        yield rebuild
    finally:
        config.settings.__dict__.update(originals)
        importlib.reload(app.main)


@pytest.mark.parametrize(
    ("method", "path", "status"),
    [
        ("post", "/rag/ingest", "400"),   # unsupported type, empty upload
        ("post", "/rag/ingest", "413"),   # over MAX_UPLOAD_MB
        ("post", "/rag/ingest", "422"),   # unreadable, or no text
        ("post", "/rag/query", "404"),    # no such collection
        ("post", "/rag/query", "413"),    # the body limit, ahead of routing
        ("post", "/rag/query", "422"),    # built by another embedding model
        ("delete", "/rag/collections/{collection_name}", "404"),
        ("post", "/chat/", "404"),
        ("post", "/chat/", "413"),
        ("post", "/chat/stream", "404"),
        ("post", "/chat/stream", "413"),
        ("get", "/models/", "502"),       # Ollama answered an error
        ("get", "/models/", "503"),       # Ollama unreachable
        ("get", "/models/", "504"),       # reached, and did not answer in time
        ("post", "/rag/ingest", "502"),   # every route that calls Ollama
        ("post", "/rag/ingest", "503"),   # answers these two the same way
        ("post", "/rag/query", "502"),
        ("post", "/rag/query", "503"),
        ("post", "/chat/", "502"),
        ("post", "/chat/", "503"),
        ("post", "/chat/stream", "502"),
        ("post", "/chat/stream", "503"),
        ("post", "/rag/ingest", "504"),  # Ollama took it and did not finish
        ("post", "/rag/query", "504"),
        ("post", "/chat/", "504"),
        ("post", "/chat/stream", "504")
    ],
)
def test_the_error_statuses_are_documented(spec, method, path, status):
    assert status in spec["paths"][path][method]["responses"]


def test_the_stream_is_declared_as_server_sent_events(spec):
    # It was declared application/json, which is the one thing it never is.
    content = spec["paths"]["/chat/stream"]["post"]["responses"]["200"]["content"]

    assert list(content) == ["text/event-stream"]


def test_a_described_422_still_carries_the_validation_schema(spec):
    # Supplying a 422 replaces FastAPI's entry outright, so a bare
    # description would leave clients without the error's shape.
    response = spec["paths"]["/rag/query"]["post"]["responses"]["422"]

    assert "embedding model" in response["description"]
    schema = response["content"]["application/json"]["schema"]
    assert schema["$ref"].endswith("/HTTPValidationError")
    assert "HTTPValidationError" in spec["components"]["schemas"]


def test_a_documented_status_is_one_the_route_really_answers():
    # 400 on /rag/ingest, straight from the running app.
    response = client.post(
        "/rag/ingest", files={"file": ("notes.exe", b"x", "application/octet-stream")}
    )

    assert response.status_code == 400


def test_a_json_route_really_answers_the_413_it_now_documents(rebuilt_main):
    # The limit is middleware, so it answers for every route that takes a
    # body. Only /rag/ingest said so, and a client generated from the spec
    # had nowhere to put this one.
    small = TestClient(rebuilt_main(max_upload_mb=1))

    response = small.post(
        "/chat/",
        json={"messages": [{"role": "user", "content": "x" * (3 * 1024 * 1024)}]},
    )

    assert response.status_code == 413
    assert "MAX_UPLOAD_MB" in response.json()["detail"]


def documented_paths(readme: str) -> set[str]:
    """The endpoints a README lists, from its tables and its API headings."""
    import pathlib
    import re

    repo = pathlib.Path(__file__).resolve().parents[2]
    text = (repo / readme).read_text(encoding="utf-8")
    rows = [
        line
        for line in text.splitlines()
        if line.startswith("|") or line.startswith("###")
    ]
    spans = [span for row in rows for span in re.findall(r"`([^`]+)`", row)]
    words = [span.split()[-1] for span in spans if span.split()]
    return {word for word in words if word.startswith("/")}


def same_shape(paths) -> set[str]:
    """Paths with their parameter names dropped, since a README shortens them."""
    import re

    return {re.sub(r"\{[^}]*\}", "{}", path) for path in paths}


@pytest.mark.parametrize("readme", ["README.md", "backend/README.md"])
def test_every_endpoint_the_app_serves_is_in_the_readme(spec, readme):
    # POST /chat/ was in neither the root README's table nor its sections.
    # "/" is the welcome payload, which links to /docs and /health rather
    # than being part of the API.
    missing = same_shape(spec["paths"]) - same_shape(documented_paths(readme)) - {"/"}

    assert missing == set(), f"{readme} does not list {sorted(missing)}"


@pytest.mark.parametrize("readme", ["README.md", "backend/README.md"])
def test_the_readme_lists_no_endpoint_the_app_does_not_serve(spec, readme):
    # /chat and /models, as the backend README had them, answer 307 to the
    # real path with an empty body, so curl without -L shows nothing.
    unknown = same_shape(documented_paths(readme)) - same_shape(spec["paths"])

    assert unknown == set(), f"{readme} lists {sorted(unknown)}"
