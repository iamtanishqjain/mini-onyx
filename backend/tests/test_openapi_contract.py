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


@pytest.mark.parametrize(
    ("method", "path", "status"),
    [
        ("post", "/rag/ingest", "400"),   # unsupported type, empty upload
        ("post", "/rag/ingest", "413"),   # over MAX_UPLOAD_MB
        ("post", "/rag/ingest", "422"),   # unreadable, or no text
        ("post", "/rag/query", "404"),    # no such collection
        ("post", "/rag/query", "422"),    # built by another embedding model
        ("delete", "/rag/collections/{collection_name}", "404"),
        ("post", "/chat/", "404"),
        ("post", "/chat/stream", "404"),
        ("get", "/models/", "502"),       # Ollama answered an error
        ("get", "/models/", "503"),       # Ollama unreachable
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
