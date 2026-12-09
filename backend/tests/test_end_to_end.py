"""The whole flow over HTTP: upload, list, query, chat, delete.

The rest of the suite tests pieces. This drives the API the way a client
does, so a break in the seams between route, service and store shows up
here rather than in production.
"""
import json

import pytest
from fastapi.testclient import TestClient

from app.main import app

VOCABULARY = ("invoice", "refund", "holiday", "pension")


def bag_of_words(text: str) -> list[float]:
    """A stand-in embedding: close vectors for text sharing vocabulary."""
    lowered = text.lower()
    return [float(lowered.count(word)) for word in VOCABULARY]


@pytest.fixture
def api(monkeypatch, tmp_path):
    from app.core import config
    from app.routers import chat as chat_route
    from app.routers import rag as rag_route
    from services.rag_service import RAGService

    monkeypatch.setattr(config.settings, "chroma_persist_dir", str(tmp_path))
    service = RAGService()
    monkeypatch.setattr(rag_route, "rag_service", service)
    monkeypatch.setattr(chat_route, "rag_service", service)

    async def embed(text, client=None):
        return bag_of_words(text)

    async def embed_batch(texts):
        return [bag_of_words(t) for t in texts]

    sent = {}

    async def chat(messages, model=None):
        sent["system"] = messages[0]["content"]
        return "an answer"

    async def chat_stream(messages, model=None):
        yield "answer"

    monkeypatch.setattr("services.rag_service.ollama_service.embed", embed)
    monkeypatch.setattr("services.rag_service.ollama_service.embed_batch", embed_batch)
    monkeypatch.setattr(chat_route.ollama_service, "chat", chat)
    monkeypatch.setattr(chat_route.ollama_service, "chat_stream", chat_stream)
    return TestClient(app), service, sent


def upload(client, name, body, collection="handbook"):
    return client.post(
        "/rag/ingest",
        files={"file": (name, body, "text/plain")},
        data={"collection_name": collection},
    )


POLICY = (
    "Refund policy. A refund is issued within ten working days. "
    "Contact billing to start a refund.\n\n"
    "Holiday policy. Holiday must be booked two weeks ahead. "
    "Unused holiday does not carry over.\n\n"
    "Pension policy. Pension contributions are matched up to five percent."
)


def test_upload_then_retrieve_the_relevant_passage(api):
    client, _, _sent = api

    ingested = upload(client, "policies.txt", POLICY.encode())
    assert ingested.status_code == 200, ingested.text
    assert ingested.json()["chunks_added"] >= 1

    body = client.post(
        "/rag/query", json={"query": "how do I get a refund", "collection_name": "handbook"}
    ).json()

    assert body["results"], "nothing came back for a query the document answers"
    assert "refund" in body["results"][0]["content"].lower()
    assert body["results"][0]["metadata"]["source"] == "policies.txt"


def test_the_collection_reports_one_document(api):
    client, _, _sent = api
    upload(client, "policies.txt", POLICY.encode())

    listed = client.get("/rag/collections").json()["collections"]

    assert len(listed) == 1
    assert listed[0]["name"] == "handbook"
    assert listed[0]["document_count"] == 1
    assert listed[0]["chunk_count"] >= 1


def test_two_documents_count_separately(api):
    client, _, _sent = api
    upload(client, "policies.txt", POLICY.encode())
    upload(client, "notes.md", b"Invoice notes. An invoice is raised monthly.")

    listed = client.get("/rag/collections").json()["collections"][0]

    assert listed["document_count"] == 2


def test_a_chat_is_grounded_on_what_was_uploaded(api):
    client, _, sent = api
    upload(client, "policies.txt", POLICY.encode())

    body = client.post(
        "/chat/",
        json={
            "messages": [{"role": "user", "content": "refund"}],
            "use_rag": True,
            "collection_name": "handbook",
        },
    ).json()

    assert body["sources"], "the chat reported no sources"
    assert body["sources"][0]["metadata"]["source"] == "policies.txt"
    # The passage really reached the model, not just the response envelope.
    assert "refund" in sent["system"].lower()
    assert "policies.txt" in sent["system"]


def test_the_stream_cites_before_it_answers(api):
    client, _, _sent = api
    upload(client, "policies.txt", POLICY.encode())

    response = client.post(
        "/chat/stream",
        json={
            "messages": [{"role": "user", "content": "refund"}],
            "use_rag": True,
            "collection_name": "handbook",
        },
    )

    events = [
        json.loads(line[len("data: "):])
        for line in response.text.splitlines()
        if line.startswith("data: ")
    ]
    kinds = [e["type"] for e in events]
    assert kinds[0] == "sources", kinds
    assert kinds[-1] == "done"
    assert events[0]["sources"][0]["source"] == "policies.txt"


def test_reuploading_the_same_file_does_not_duplicate_it(api):
    client, service, _sent = api
    upload(client, "policies.txt", POLICY.encode())
    first = len(service.store.collections["handbook"])

    upload(client, "policies.txt", POLICY.encode())

    assert len(service.store.collections["handbook"]) == first


def test_deleting_leaves_the_api_consistent(api):
    client, _, _sent = api
    upload(client, "policies.txt", POLICY.encode())

    assert client.delete("/rag/collections/handbook").status_code == 200
    assert client.get("/rag/collections").json()["collections"] == []
    assert (
        client.post(
            "/rag/query", json={"query": "refund", "collection_name": "handbook"}
        ).status_code
        == 404
    )
