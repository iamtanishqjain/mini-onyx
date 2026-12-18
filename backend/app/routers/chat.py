import json

from fastapi import APIRouter, HTTPException
from fastapi.responses import StreamingResponse

from app.core.config import settings
from app.core.openapi import (
    refused,
    timed_out,
    too_large,
    unprocessable,
    unreachable,
)
from app.core.upstream import upstream_failure
from schemas.schemas import ChatRequest, ChatResponse
from services.ollama_service import ollama_service
from services.rag_service import (
    CollectionNotFoundError,
    EmbeddingMismatchError,
    rag_service,
)

router = APIRouter(prefix="/chat", tags=["chat"])

# ruff: noqa: E501 - wrapping these would change the prompt the model receives
RAG_SYSTEM_PROMPT = """You are a helpful AI assistant. You have been given relevant context below to help answer the user's question. Use this context to provide accurate, grounded answers. Always cite which source you are referencing.

CONTEXT:
{context}

---
If the context doesn't contain enough information to answer, say so clearly and answer from your general knowledge."""

DEFAULT_SYSTEM_PROMPT = "You are a helpful AI assistant. Be concise, accurate, and friendly."


async def prepare_messages(request: ChatRequest):
    """Build the messages sent to the model, plus the RAG sources used.

    Exactly one system message comes out of this, at the front, joining
    whatever the caller sent with the grounding prompt when RAG found
    context.
    """
    turns = [{"role": m.role.value, "content": m.content} for m in request.messages]

    # Collected wherever they sit, not just at index 0. Looking only at the
    # first turn meant a conversation whose system message came later had it
    # passed through untouched while a second one was inserted at the front,
    # so the model saw two system turns with different instructions. Several
    # are joined rather than one of them winning, and whitespace counts as
    # nothing so it cannot displace the default.
    caller_system = "\n\n".join(
        content
        for content in (t["content"].strip() for t in turns if t["role"] == "system")
        if content
    )
    messages = [t for t in turns if t["role"] != "system"]

    context, source_chunks = "", []
    if request.use_rag:
        # ChatRequest guarantees both of these: a collection_name whenever
        # use_rag is set, and a user turn with something in it. They were
        # re-checked here, and the user-turn check skipped retrieval silently
        # when it failed, which is the behaviour the validator was added to
        # stop. Kept as a raise rather than dropped: next() with no default
        # would end a coroutine with StopIteration, which Python reports as a
        # bare "coroutine raised StopIteration" and the caller reads as 500.
        user_query = next(
            (m["content"] for m in reversed(messages) if m["role"] == "user"), None
        )
        if user_query is None:  # pragma: no cover - ChatRequest guarantees one
            raise HTTPException(
                status_code=422, detail="use_rag needs a user message to search with"
            )
        try:
            context, source_chunks = await rag_service.build_context(
                query_text=user_query,
                collection_name=request.collection_name,
                top_k=settings.rag_top_k,
            )
        except CollectionNotFoundError as e:
            # Falling back to an ungrounded answer hid the mistyped name
            # behind a confident reply with no sources attached.
            raise HTTPException(status_code=404, detail=str(e)) from e
        except EmbeddingMismatchError as e:
            # An embedding model that no longer matches the collection.
            # Uncaught here it left the route raising, so the caller got a
            # bare 500 with nothing saying what to change.
            raise HTTPException(status_code=422, detail=str(e)) from e
        except Exception as e:
            raise upstream_failure(e, "Retrieval failed") from e

    if context:
        system_content = RAG_SYSTEM_PROMPT.format(context=context)
        if caller_system:
            # The grounding prompt used to take the caller's place outright,
            # so an instruction like "answer only in French" held or not
            # depending on whether the search happened to match something.
            # Appended last, where a model weighs it most.
            system_content = f"{system_content}\n\n{caller_system}"
    else:
        system_content = caller_system or DEFAULT_SYSTEM_PROMPT

    # The caller's system turns were taken out above, so one goes back in here
    # and there is never more than one.
    messages.insert(0, {"role": "system", "content": system_content})

    return messages, source_chunks


@router.post(
    "/stream",
    response_class=StreamingResponse,
    responses={
        200: {
            "description": "Server-sent events: sources when RAG ran, then token, then done.",
            "content": {"text/event-stream": {}},
        },
        404: {"description": "No such collection."},
        413: too_large(),
        422: unprocessable("The collection was built by a different embedding model."),
        500: {"description": "Retrieval failed before the stream could start."},
        502: refused(),
        503: unreachable(),
        504: timed_out(),
    },
)
async def chat_stream(request: ChatRequest):
    """
    Streaming chat endpoint.
    Set use_rag=true and provide collection_name to enable RAG.
    Returns Server-Sent Events (text/event-stream).
    """
    messages, source_chunks = await prepare_messages(request)

    # ── Stream ────────────────────────────────────────────────────────────
    async def event_generator():
        # Sent whenever retrieval ran, empty list included. Sending it only
        # when something was found made a search that matched nothing look
        # exactly like a chat with RAG switched off, so the reply arrived
        # ungrounded with no way for the caller to know why.
        if request.use_rag:
            sources_payload = json.dumps({
                "type": "sources",
                "sources": [
                    {
                        "id": c.id,
                        "content": c.content[:200] + "..." if len(c.content) > 200 else c.content,
                        "source": c.metadata.get("source", "unknown"),
                        "score": c.score,
                    }
                    for c in source_chunks
                ],
            })
            yield f"data: {sources_payload}\n\n"

        # Then stream the LLM response token by token
        try:
            async for chunk in ollama_service.chat_stream(
                messages=messages,
                model=request.model,
            ):
                payload = json.dumps({"type": "token", "content": chunk})
                yield f"data: {payload}\n\n"
        except Exception as e:
            error_payload = json.dumps({"type": "error", "message": str(e)})
            yield f"data: {error_payload}\n\n"

        # Signal done
        yield f"data: {json.dumps({'type': 'done'})}\n\n"

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",  # Disable nginx buffering
        },
    )


@router.post(
    "/",
    response_model=ChatResponse,
    responses={
        404: {"description": "No such collection."},
        413: too_large(),
        422: unprocessable("The collection was built by a different embedding model."),
        500: {"description": "Retrieval or the model call failed."},
        502: refused(),
        503: unreachable(),
        504: timed_out(),
    },
)
async def chat(request: ChatRequest):
    """
    Non-streaming chat (returns full response at once).
    Good for testing via Swagger UI.
    """
    messages, source_chunks = await prepare_messages(request)

    try:
        content = await ollama_service.chat(messages=messages, model=request.model)
        return ChatResponse(content=content, sources=source_chunks)
    except Exception as e:
        raise upstream_failure(e, "Ollama error") from e
