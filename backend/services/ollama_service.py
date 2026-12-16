import asyncio
import contextlib
import json
from collections.abc import AsyncGenerator

import httpx

from app.core.config import settings

# The compose healthcheck gives /health 5s before it counts as a failure, and
# it is meant to go unhealthy only if the API itself is down. A backend that
# accepts the connection and then never answers took 5.5s to give up here, so
# the probe outlived the window and took the container down with it.
HEALTH_PROBE_TIMEOUT = 2

# How much of a body to quote when it is all there is to go on. A proxy in
# front of Ollama answers a failure with its own HTML error page, which has no
# error field to read, so the fallback is the raw body. Unbounded, a 4 KB page
# came back in full as the detail of a 500, and as one SSE error event where
# the model's reply belongs.
ERROR_DETAIL_LIMIT = 200

# One TLS context, built once, for every call to Ollama. Left to itself httpx
# builds one per client, and building it reads and parses certifi's CA bundle:
# 377ms a client against 1.1ms with a context handed in, paid whatever the
# scheme, so a plain http:// Ollama paid it too. Every call here opens its own
# client and a document is one embed call per chunk, so it was most of what an
# ingest cost: 400 chunks against a server answering instantly took 155.9s,
# and 0.85s with this.
SSL_CONTEXT = httpx.create_ssl_context()


def no_reply_streamed(response: httpx.Response, unreadable: str | None) -> RuntimeError:
    """A stream that held no text and never said it had finished."""
    quote = (unreadable or "").strip()[:ERROR_DETAIL_LIMIT]
    return RuntimeError(
        f"{response.request.url} streamed no reply and never said it had "
        f"finished{': ' + quote if quote else ''}"
    )


def models_not_pulled(response: httpx.Response, wanted: list[str]) -> list[str]:
    """Which of these models a tags listing does not hold.

    A name carrying no tag means :latest, which is how Ollama resolves it:
    OLLAMA_CHAT_MODEL=llama3 is served by llama3:latest and by nothing else.
    A listing this cannot read is no evidence either way, so it reports
    nothing rather than calling every model missing.
    """
    try:
        listing = response.json()
    except ValueError:
        return []
    models = listing.get("models") if isinstance(listing, dict) else None
    if not isinstance(models, list):
        return []
    pulled = {m.get("name") for m in models if isinstance(m, dict)}
    return [
        name
        for name in dict.fromkeys(wanted)
        if name not in pulled
        and not (":" not in name and f"{name}:latest" in pulled)
    ]


def ollama_client(timeout: float) -> httpx.AsyncClient:
    """A client for talking to Ollama. Every call here goes through this."""
    return httpx.AsyncClient(timeout=timeout, verify=SSL_CONTEXT)


class OllamaRefusedError(RuntimeError):
    """Ollama answered, with an error status."""


async def raise_for_ollama_status(response: httpx.Response) -> None:
    """Fail a call that Ollama refused, saying what Ollama said about it.

    httpx raise_for_status reports the status line and a link to the MDN
    page for that code, nothing from the body, so a model that has not been
    pulled reached the caller as "Client error '404 Not Found' for url
    .../api/chat" while Ollama's own "model 'llama3' not found, try pulling
    it first" was dropped on the floor. The status alone does not say which
    name was wrong or what to run.
    """
    if response.is_success:
        return

    # A streaming response has not read its body at this point, and .text
    # raises ResponseNotRead until something does. aread costs nothing on one
    # that has already been read.
    await response.aread()
    detail = ""
    with contextlib.suppress(ValueError):
        body = response.json()
        if isinstance(body, dict):
            detail = str(body.get("error") or "")
    detail = detail or response.text.strip() or "the body said nothing"
    raise OllamaRefusedError(
        f"Ollama answered {response.status_code}: {detail[:ERROR_DETAIL_LIMIT]}"
    )


def ollama_json(response: httpx.Response):
    """The reply parsed as JSON, or a failure naming what came back instead.

    Parsed straight, a 2xx body that is not JSON raised JSONDecodeError
    before any of the shape checks below ran, and the caller was told
    "Ollama error: Expecting value: line 1 column 1 (char 0)". The likely
    cause is the easiest mistake there is, OLLAMA_BASE_URL pointing at
    something that is not Ollama, and nothing in that message says so.
    """
    try:
        return response.json()
    except ValueError as e:
        body = response.text.strip()[:ERROR_DETAIL_LIMIT] or "an empty body"
        raise RuntimeError(
            f"{response.request.url} answered with something other than JSON, so it "
            f"is probably not Ollama: {body}"
        ) from e


class OllamaService:
    """Wraps the Ollama REST API for chat and embeddings.

    The module-level instance is created at import time, so these read from
    settings on each access rather than copying them in __init__. Otherwise a
    setting changed after import, which is what tests and any runtime reload
    do, would never reach the service.
    """

    @property
    def base_url(self) -> str:
        return settings.ollama_base_url

    @property
    def chat_model(self) -> str:
        return settings.ollama_chat_model

    @property
    def embed_model(self) -> str:
        return settings.ollama_embed_model

    # ── Connection check ────────────────────────────────────────────────────

    async def probe(self) -> tuple[bool, str | None, list[str]]:
        """Whether Ollama answers, what went wrong when it does not, and
        which configured models it does not have.

        /health used to report only a bare false, which reads the same for a
        wrong OLLAMA_BASE_URL, a host that does not resolve, a refused
        connection and an Ollama that answers an error. Catching everything
        is deliberate here: a health endpoint has to answer.

        The listing is read for the models rather than thrown away: it is
        the same request either way, and the probe answered "connected" to
        an Ollama holding nothing to chat or embed with.
        """
        try:
            async with ollama_client(HEALTH_PROBE_TIMEOUT) as client:
                resp = await client.get(f"{self.base_url}/api/tags")
        except httpx.TimeoutException:
            return False, f"no answer within {HEALTH_PROBE_TIMEOUT}s at {self.base_url}", []
        except Exception as e:
            return False, f"{type(e).__name__} at {self.base_url}: {e}", []

        if resp.status_code != 200:
            return False, f"{self.base_url} answered {resp.status_code}", []
        return True, None, models_not_pulled(resp, [self.chat_model, self.embed_model])

    # ── Available models ────────────────────────────────────────────────────

    async def list_models(self) -> list[dict]:
        async with ollama_client(10) as client:
            resp = await client.get(f"{self.base_url}/api/tags")
            # Left to httpx, unlike the calls below: the models route maps
            # HTTPStatusError to a 502 that names the status, and a listing
            # that fails carries no model name to report.
            resp.raise_for_status()
            # `or []` rather than a default, since a null models key returns
            # the null and the caller then iterates None.
            models = resp.json().get("models") or []
            return [m for m in models if isinstance(m, dict)]

    # ── Chat (streaming) ────────────────────────────────────────────────────

    async def chat_stream(
        self,
        messages: list[dict],
        model: str | None = None,
    ) -> AsyncGenerator[str, None]:
        """Yields text chunks as they arrive from Ollama."""
        payload = {
            "model": model or self.chat_model,
            "messages": messages,
            "stream": True,
        }
        answered = False
        unreadable = None
        async with ollama_client(120) as client, client.stream(
            "POST",
            f"{self.base_url}/api/chat",
            json=payload,
        ) as response:
            await raise_for_ollama_status(response)
            async for line in response.aiter_lines():
                if not line.strip():
                    continue
                try:
                    data = json.loads(line)
                except json.JSONDecodeError:
                    unreadable = unreadable or line
                    continue
                # A bare string or a null parses happily and then raised
                # AttributeError on .get, reaching the caller as an SSE error
                # event reading "'NoneType' object has no attribute 'get'".
                if not isinstance(data, dict):
                    unreadable = unreadable or line
                    continue

                # Ollama reports a mid-stream failure, a model that will not
                # load or a context that overflows, as an error line rather
                # than a status code. Ignoring it ended the stream with no
                # tokens at all, so the caller showed an empty reply and no
                # sign that anything had gone wrong.
                if data.get("error"):
                    raise RuntimeError(f"Ollama: {data['error']}")

                # Guarded like the non-streaming path: a null message raised
                # here, and a content that was not text was streamed on as is.
                message = data.get("message")
                content = message.get("content") if isinstance(message, dict) else None
                if isinstance(content, str) and content:
                    answered = True
                    yield content
                if data.get("done"):
                    answered = True
                    break

        # No text, and nothing saying the model had finished either. With
        # OLLAMA_BASE_URL pointing at something that is not Ollama, which
        # answers 200 with HTML, every line is skipped, so the stream ended
        # with no tokens and no error: an empty reply with nothing to say why.
        # A done line carrying no text is still a reply.
        if not answered:
            raise no_reply_streamed(response, unreadable)

    # ── Chat (non-streaming, returns full response) ─────────────────────────

    async def chat(
        self,
        messages: list[dict],
        model: str | None = None,
    ) -> str:
        payload = {
            "model": model or self.chat_model,
            "messages": messages,
            "stream": False,
        }
        async with ollama_client(120) as client:
            resp = await client.post(f"{self.base_url}/api/chat", json=payload)
            await raise_for_ollama_status(resp)
            body = ollama_json(resp)

        message = body.get("message") if isinstance(body, dict) else None
        content = message.get("content") if isinstance(message, dict) else None
        if not isinstance(content, str):
            # Ollama reports a failure it only noticed after accepting the
            # request, a context that overflows being the usual one, in the
            # body of a 200 rather than as a status: the streaming path
            # already reads that error field. Indexing straight through
            # raised KeyError('message'), which reached the caller as
            # "Ollama error: 'message'" and named nothing at all, and a
            # content of null got as far as ChatResponse and came back as a
            # 500 carrying a pydantic validation error.
            reason = (isinstance(body, dict) and body.get("error")) or (
                f"the reply held no text: {str(body)[:200]}"
            )
            raise RuntimeError(f"Ollama returned no message: {reason}")
        return content

    # ── Embeddings ──────────────────────────────────────────────────────────

    async def embed(
        self, text: str, client: httpx.AsyncClient | None = None
    ) -> list[float]:
        """Get embedding vector for a piece of text.

        A client can be handed in, so that a document's chunks go down one
        connection rather than opening one each.
        """
        if client is not None:
            return await self._embedding(client, text)
        async with ollama_client(60) as own:
            return await self._embedding(own, text)

    async def _embedding(self, client: httpx.AsyncClient, text: str) -> list[float]:
        payload = {
            "model": self.embed_model,
            "prompt": text,
        }
        resp = await client.post(f"{self.base_url}/api/embeddings", json=payload)
        await raise_for_ollama_status(resp)
        body = ollama_json(resp)

        embedding = body.get("embedding")
        if not embedding:
            # Usually OLLAMA_EMBED_MODEL pointing at a chat model. Indexing the
            # key straight out raised a bare KeyError('embedding'), which
            # reached the user as "Ingestion failed: 'embedding'".
            reason = body.get("error") or "the response contained no embedding"
            raise RuntimeError(f"Model '{self.embed_model}' did not return an embedding: {reason}")
        return embedding

    async def embed_batch(self, texts: list[str]) -> list[list[float]]:
        """Embed several texts, a few in flight at a time.

        Ollama has no batch endpoint, so this is one request per text. Sending
        them strictly one after another cost the sum of every round trip: at
        40ms a call, 359 chunks took 16.8s against 4.2s four at a time.

        The limit is per call, so two documents embedding at once can have
        twice EMBED_CONCURRENCY in flight.

        One client for the whole document, so the chunks reuse its
        connections instead of opening one apiece: a 400 chunk document made
        400 connections and left 400 sockets in TIME_WAIT, and at the 5000
        chunk limit that is 5000 of them a document, held for a minute by the
        OS. It is also a round trip each, and a TLS handshake each if
        OLLAMA_BASE_URL is https.
        """
        semaphore = asyncio.Semaphore(settings.embed_concurrency)

        async with ollama_client(60) as client:
            async def embed_one(text: str) -> list[float]:
                async with semaphore:
                    return await self.embed(text, client)

            tasks = [asyncio.create_task(embed_one(text)) for text in texts]
            try:
                # gather keeps the order of tasks, so chunk i stays embedding i.
                return await asyncio.gather(*tasks)
            except Exception:
                # Otherwise the requests still queued behind the semaphore
                # carry on against a model that has already failed once. They
                # are waited on before the client closes under them.
                for task in tasks:
                    task.cancel()
                await asyncio.gather(*tasks, return_exceptions=True)
                raise


# Singleton
ollama_service = OllamaService()
