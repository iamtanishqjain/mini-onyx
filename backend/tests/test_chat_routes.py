import json

from fastapi.testclient import TestClient

from app.main import app

client = TestClient(app)


def test_a_chat_with_no_messages_is_rejected():
    # Without this the request reaches the model as a system prompt with no
    # user turn, which costs an inference call and returns nothing useful.
    response = client.post("/chat/", json={"messages": []})

    assert response.status_code == 422


def test_an_unknown_role_is_rejected():
    response = client.post(
        "/chat/",
        json={"messages": [{"role": "wizard", "content": "hi"}]},
    )

    assert response.status_code == 422


def test_a_message_without_content_is_rejected():
    response = client.post("/chat/", json={"messages": [{"role": "user"}]})

    assert response.status_code == 422


def sse_events(body: str):
    return [line[len("data: "):] for line in body.splitlines() if line.startswith("data: ")]


def test_the_stream_emits_tokens_then_done(monkeypatch):
    from app.routers import chat

    async def chat_stream(messages, model=None):
        for chunk in ["Hel", "lo"]:
            yield chunk

    monkeypatch.setattr(chat.ollama_service, "chat_stream", chat_stream)

    response = client.post(
        "/chat/stream", json={"messages": [{"role": "user", "content": "hi"}]}
    )

    assert response.status_code == 200
    events = [json.loads(e) for e in sse_events(response.text)]
    assert [e["content"] for e in events if e["type"] == "token"] == ["Hel", "lo"]
    assert events[-1]["type"] == "done"


def test_a_backend_failure_becomes_an_error_event_not_a_dropped_stream(monkeypatch):
    from app.routers import chat

    async def chat_stream(messages, model=None):
        raise RuntimeError("ollama exploded")
        yield  # pragma: no cover - makes this an async generator

    monkeypatch.setattr(chat.ollama_service, "chat_stream", chat_stream)

    response = client.post(
        "/chat/stream", json={"messages": [{"role": "user", "content": "hi"}]}
    )

    # The response has already begun, so the failure has to arrive in-band.
    assert response.status_code == 200
    events = [json.loads(e) for e in sse_events(response.text)]
    assert any(e["type"] == "error" and "ollama exploded" in e["message"] for e in events)
    assert events[-1]["type"] == "done"


def test_the_stream_is_not_buffered_by_proxies(monkeypatch):
    from app.routers import chat

    async def chat_stream(messages, model=None):
        yield "hi"

    monkeypatch.setattr(chat.ollama_service, "chat_stream", chat_stream)

    response = client.post(
        "/chat/stream", json={"messages": [{"role": "user", "content": "hi"}]}
    )

    assert response.headers["cache-control"] == "no-cache"
    assert response.headers["x-accel-buffering"] == "no"


def test_the_non_streaming_endpoint_returns_the_assistant_reply(monkeypatch):
    from app.routers import chat

    async def reply(messages, model=None):
        return "Hello there"

    monkeypatch.setattr(chat.ollama_service, "chat", reply)

    body = client.post(
        "/chat/", json={"messages": [{"role": "user", "content": "hi"}]}
    ).json()

    assert body == {"role": "assistant", "content": "Hello there", "sources": []}


def test_the_requested_model_overrides_the_default(monkeypatch):
    from app.routers import chat

    seen = {}

    async def reply(messages, model=None):
        seen["model"] = model
        return "ok"

    monkeypatch.setattr(chat.ollama_service, "chat", reply)

    client.post(
        "/chat/",
        json={"messages": [{"role": "user", "content": "hi"}], "model": "mistral"},
    )

    assert seen["model"] == "mistral"


def test_a_backend_failure_is_a_500(monkeypatch):
    from app.routers import chat

    async def boom(messages, model=None):
        raise RuntimeError("ollama exploded")

    monkeypatch.setattr(chat.ollama_service, "chat", boom)

    response = client.post(
        "/chat/", json={"messages": [{"role": "user", "content": "hi"}]}
    )

    assert response.status_code == 500
    assert "Ollama error" in response.json()["detail"]


def test_rag_against_an_unknown_collection_is_a_404(monkeypatch):
    # It used to answer from general knowledge with no sources, so a mistyped
    # collection name looked like a confident grounded reply.
    from app.routers import chat
    from services.rag_service import CollectionNotFoundError

    async def build_context(query_text, collection_name, top_k):
        raise CollectionNotFoundError(f"Collection '{collection_name}' not found.")

    monkeypatch.setattr(chat.rag_service, "build_context", build_context)

    response = client.post(
        "/chat/",
        json={
            "messages": [{"role": "user", "content": "hi"}],
            "use_rag": True,
            "collection_name": "typo",
        },
    )

    assert response.status_code == 404
    assert "typo" in response.json()["detail"]


def test_rag_with_a_mismatched_embedding_model_is_a_422(monkeypatch):
    from app.routers import chat
    from services.rag_service import EmbeddingMismatchError

    async def build_context(query_text, collection_name, top_k):
        raise EmbeddingMismatchError(
            "the collection was built with a different embedding model"
        )

    monkeypatch.setattr(chat.rag_service, "build_context", build_context)

    response = client.post(
        "/chat/",
        json={
            "messages": [{"role": "user", "content": "hi"}],
            "use_rag": True,
            "collection_name": "docs",
        },
    )

    assert response.status_code == 422
    assert "different embedding model" in response.json()["detail"]


def test_a_blank_user_message_is_rejected():
    # It passed the length check and reached the model anyway, costing an
    # inference call for a prompt with nothing to answer.
    response = client.post("/chat/", json={"messages": [{"role": "user", "content": "   "}]})

    assert response.status_code == 422


def test_an_empty_user_message_is_rejected():
    response = client.post("/chat/", json={"messages": [{"role": "user", "content": ""}]})

    assert response.status_code == 422


def test_a_conversation_with_only_a_system_turn_is_rejected():
    response = client.post(
        "/chat/", json={"messages": [{"role": "system", "content": "be nice"}]}
    )

    assert response.status_code == 422


def test_an_earlier_blank_turn_does_not_block_a_real_question(monkeypatch):
    # Replaying history that holds a failed turn is legitimate.
    from app.routers import chat

    async def reply(messages, model=None):
        return "ok"

    monkeypatch.setattr(chat.ollama_service, "chat", reply)

    response = client.post(
        "/chat/",
        json={
            "messages": [
                {"role": "user", "content": "hi"},
                {"role": "assistant", "content": ""},
                {"role": "user", "content": "what is RAG?"},
            ]
        },
    )

    assert response.status_code == 200


def test_rag_without_a_collection_name_is_rejected():
    # It used to answer from general knowledge with no sources, which reads
    # the same as a grounded reply that found nothing.
    response = client.post(
        "/chat/",
        json={"messages": [{"role": "user", "content": "hi"}], "use_rag": True},
    )

    assert response.status_code == 422


def test_rag_with_a_blank_collection_name_is_rejected():
    response = client.post(
        "/chat/",
        json={
            "messages": [{"role": "user", "content": "hi"}],
            "use_rag": True,
            "collection_name": "   ",
        },
    )

    assert response.status_code == 422


def test_not_asking_for_rag_needs_no_collection(monkeypatch):
    from app.routers import chat

    async def reply(messages, model=None):
        return "ok"

    monkeypatch.setattr(chat.ollama_service, "chat", reply)

    response = client.post("/chat/", json={"messages": [{"role": "user", "content": "hi"}]})

    assert response.status_code == 200


def test_an_unknown_field_is_rejected_rather_than_quietly_ignored():
    # `stream` used to be declared and never read, so a client turning it off
    # on the streaming endpoint still got a stream. The endpoint decides.
    response = client.post(
        "/chat/",
        json={"messages": [{"role": "user", "content": "hi"}], "stream": False},
    )

    assert response.status_code == 422


def rag_client(monkeypatch, chunks):
    from app.routers import chat

    async def build_context(query_text, collection_name, top_k):
        if not chunks:
            return "", []
        return "context", chunks

    async def stream(messages, model=None):
        yield "answer"

    monkeypatch.setattr(chat.rag_service, "build_context", build_context)
    monkeypatch.setattr(chat.ollama_service, "chat_stream", stream)


def test_retrieval_that_found_nothing_still_says_so(monkeypatch):
    # With no sources event the caller could not tell this apart from a chat
    # that never asked for RAG at all.
    rag_client(monkeypatch, [])

    response = client.post(
        "/chat/stream",
        json={
            "messages": [{"role": "user", "content": "hi"}],
            "use_rag": True,
            "collection_name": "docs",
        },
    )

    events = [json.loads(e) for e in sse_events(response.text)]
    sources = [e for e in events if e["type"] == "sources"]
    assert sources, [e["type"] for e in events]
    assert sources[0]["sources"] == []


def test_a_chat_without_rag_sends_no_sources_event(monkeypatch):
    from app.routers import chat

    async def stream(messages, model=None):
        yield "answer"

    monkeypatch.setattr(chat.ollama_service, "chat_stream", stream)

    response = client.post(
        "/chat/stream", json={"messages": [{"role": "user", "content": "hi"}]}
    )

    events = [json.loads(e) for e in sse_events(response.text)]
    assert not [e for e in events if e["type"] == "sources"]


def test_the_non_streaming_endpoint_returns_what_it_retrieved(monkeypatch):
    # It answered with the reply alone, so a RAG chat through this endpoint
    # gave no way to see what the answer had been grounded on.
    from app.routers import chat
    from schemas.schemas import DocumentChunk

    found = [
        DocumentChunk(id="1", content="a passage", metadata={"source": "a.txt"}, score=0.9)
    ]

    async def build_context(query_text, collection_name, top_k):
        return "context", found

    async def reply(messages, model=None):
        return "grounded answer"

    monkeypatch.setattr(chat.rag_service, "build_context", build_context)
    monkeypatch.setattr(chat.ollama_service, "chat", reply)

    body = client.post(
        "/chat/",
        json={
            "messages": [{"role": "user", "content": "hi"}],
            "use_rag": True,
            "collection_name": "docs",
        },
    ).json()

    assert body["content"] == "grounded answer"
    assert [s["metadata"]["source"] for s in body["sources"]] == ["a.txt"]
    assert body["sources"][0]["score"] == 0.9


def rag_request():
    return {
        "messages": [{"role": "user", "content": "hi"}],
        "use_rag": True,
        "collection_name": "docs",
    }


def failing_retrieval(monkeypatch, error):
    from app.routers import chat

    async def build_context(query_text, collection_name, top_k):
        raise error

    monkeypatch.setattr(chat.rag_service, "build_context", build_context)


def test_a_retrieval_failure_says_why_on_the_plain_endpoint(monkeypatch):
    # Retrieval runs before the try that wraps the model call, so an Ollama
    # that went down between the ingest and the chat came back as a bare
    # "Internal Server Error" with the reason dropped.
    failing_retrieval(monkeypatch, RuntimeError("Ollama answered 404: model gone"))

    response = client.post("/chat/", json=rag_request())

    assert response.status_code == 500
    assert "model gone" in response.json()["detail"]


def test_a_retrieval_failure_says_why_on_the_stream(monkeypatch):
    # Worse here: a client expecting server-sent events got a plain 500 with
    # no body at all.
    failing_retrieval(monkeypatch, RuntimeError("Ollama answered 404: model gone"))

    response = client.post("/chat/stream", json=rag_request())

    assert response.status_code == 500
    assert "model gone" in response.json()["detail"]


def test_a_missing_collection_is_still_a_404(monkeypatch):
    from services.rag_service import CollectionNotFoundError

    failing_retrieval(monkeypatch, CollectionNotFoundError("Collection 'docs' not found."))

    response = client.post("/chat/", json=rag_request())

    assert response.status_code == 404


def test_a_model_mismatch_is_still_a_422(monkeypatch):
    from services.rag_service import EmbeddingMismatchError

    failing_retrieval(monkeypatch, EmbeddingMismatchError("different embedding model"))

    response = client.post("/chat/", json=rag_request())

    assert response.status_code == 422
