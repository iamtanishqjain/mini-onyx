import pytest
from fastapi.testclient import TestClient

from app.main import app
from services.ollama_service import ollama_service

client = TestClient(app)


@pytest.fixture
def ollama_down(monkeypatch):
    async def unavailable():
        return False, "ConnectError at http://localhost:11434: refused", []

    monkeypatch.setattr(ollama_service, "probe", unavailable)


@pytest.fixture
def ollama_up(monkeypatch):
    """Ollama answering, with both configured models pulled."""

    def install(models_missing=()):
        async def available():
            return True, None, list(models_missing)

        monkeypatch.setattr(ollama_service, "probe", available)

    install()
    return install


def test_root_points_at_the_docs():
    response = client.get("/")

    assert response.status_code == 200
    assert response.json()["docs"] == "/docs"


def test_health_is_ok_when_ollama_answers(ollama_up):
    response = client.get("/health")

    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "ok"
    assert body["ollama_connected"] is True
    assert body["ollama_error"] is None


def test_health_is_degraded_rather_than_failing_when_ollama_is_down(ollama_down):
    # The backend is still serving, so /health must answer 200 and report the
    # dependency separately, or a readiness probe would restart a healthy pod.
    response = client.get("/health")

    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "degraded"
    assert body["ollama_connected"] is False
    assert "refused" in body["ollama_error"]


def test_health_reports_the_configured_models(ollama_up):
    body = client.get("/health").json()

    assert body["chat_model"]
    assert body["embed_model"]
    assert body["ollama_url"].startswith("http")


def test_unknown_route_is_a_404():
    assert client.get("/does-not-exist").status_code == 404


def test_health_reports_the_store(ollama_up, monkeypatch, tmp_path):
    from app.core import config
    from app.routers import health as health_route
    from services.rag_service import RAGService

    monkeypatch.setattr(config.settings, "chroma_persist_dir", str(tmp_path))
    monkeypatch.setattr(health_route, "rag_service", RAGService())

    body = client.get("/health").json()

    assert body["store_writable"] is True
    assert body["store_path"] == str(tmp_path)
    assert body["status"] == "ok"


def test_a_store_that_went_away_shows_as_degraded(ollama_up, monkeypatch, tmp_path):
    # A volume disappearing under a running process was visible only as a
    # 500 on the next upload.
    import shutil

    from app.core import config
    from app.routers import health as health_route
    from services.rag_service import RAGService

    store = tmp_path / "collections"
    monkeypatch.setattr(config.settings, "chroma_persist_dir", str(store))
    monkeypatch.setattr(health_route, "rag_service", RAGService())
    shutil.rmtree(store)

    response = client.get("/health")
    body = response.json()

    # Still 200: the API is answering, and restarting it would not bring the
    # volume back.
    assert response.status_code == 200
    assert body["store_writable"] is False
    assert body["status"] == "degraded"


def test_health_names_a_collection_that_did_not_load(ollama_up, monkeypatch, tmp_path):
    # Its only sign was a warning at startup, so a collection missing from
    # /rag/collections looked no different from one never created.
    import json

    from app.core import config
    from app.routers import health as health_route
    from services.rag_service import RAGService

    whole = json.dumps(
        [{"id": "1", "embedding": [1.0], "norm": 1.0, "document": "a",
          "metadata": {"source": "thesis.pdf"}}]
    )
    (tmp_path / "thesis.json").write_text(whole[: len(whole) - 20])
    (tmp_path / "notes.json").write_text(whole)
    monkeypatch.setattr(config.settings, "chroma_persist_dir", str(tmp_path))
    monkeypatch.setattr(health_route, "rag_service", RAGService())

    response = client.get("/health")
    body = response.json()

    assert response.status_code == 200
    assert body["collections_unloaded"] == ["thesis"]
    assert body["status"] == "degraded"


def test_health_is_ok_when_every_collection_loaded(ollama_up, monkeypatch, tmp_path):
    from app.core import config
    from app.routers import health as health_route
    from services.rag_service import RAGService

    monkeypatch.setattr(config.settings, "chroma_persist_dir", str(tmp_path))
    monkeypatch.setattr(health_route, "rag_service", RAGService())

    body = client.get("/health").json()

    assert body["collections_unloaded"] == []
    assert body["status"] == "ok"


def test_health_names_a_configured_model_that_is_not_pulled(ollama_up):
    # Ollama up with nothing pulled is what a first run looks like, and it
    # read as ok: ollama_connected true, status ok, and then the first chat
    # failed with "model 'llama3' not found, try pulling it first".
    ollama_up(models_missing=["llama3"])

    body = client.get("/health").json()

    assert body["models_missing"] == ["llama3"]
    assert body["ollama_connected"] is True
    assert body["status"] == "degraded"


def test_health_names_nothing_when_both_models_are_pulled(ollama_up):
    body = client.get("/health").json()

    assert body["models_missing"] == []
    assert body["status"] == "ok"
