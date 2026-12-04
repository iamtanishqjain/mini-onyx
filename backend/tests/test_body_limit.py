"""The limit on a request body, applied before anything parses it."""
from contextlib import asynccontextmanager

import httpx
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from app.middleware.body_limit import FRAMING_ALLOWANCE, LimitRequestBody


def app_with_limit(max_bytes):
    app = FastAPI()
    seen = []

    @app.post("/echo")
    async def echo(payload: dict):
        seen.append(len(str(payload)))
        return {"read": True}

    app.add_middleware(LimitRequestBody, max_bytes=max_bytes)
    return app, seen


def test_a_body_inside_the_limit_reaches_the_route():
    app, seen = app_with_limit(4096)
    client = TestClient(app)

    response = client.post("/echo", json={"text": "x" * 100})

    assert response.status_code == 200
    assert seen


def test_a_declared_body_over_the_limit_is_refused_unread():
    app, seen = app_with_limit(1024)
    client = TestClient(app)

    response = client.post("/echo", json={"text": "x" * 4000})

    assert response.status_code == 413
    assert "MAX_UPLOAD_MB" in response.json()["detail"]
    # The route never ran, so nothing parsed the body.
    assert seen == []


def test_a_body_with_no_declared_length_is_counted_as_it_arrives():
    # A chunked request carries no Content-Length, so the header check cannot
    # see it and the bytes have to be counted instead.
    app, seen = app_with_limit(1024)
    client = TestClient(app)

    def chunks():
        for _ in range(10):
            yield b"x" * 500

    response = client.post(
        "/echo", content=chunks(), headers={"content-type": "application/json"}
    )

    assert response.status_code == 413
    assert seen == []


def test_a_chunked_body_inside_the_limit_still_arrives():
    app, seen = app_with_limit(4096)
    client = TestClient(app)

    def chunks():
        yield b'{"text": "'
        yield b"x" * 100
        yield b'"}'

    response = client.post(
        "/echo", content=chunks(), headers={"content-type": "application/json"}
    )

    assert response.status_code == 200
    assert seen


def test_a_content_length_that_is_not_a_number_falls_through_to_counting():
    app, _ = app_with_limit(1024)
    client = TestClient(app)

    response = client.post(
        "/echo",
        content=b'{"text": "short"}',
        headers={"content-type": "application/json", "content-length": "not a number"},
    )

    # Starlette answers 400 for the malformed header; what matters is that the
    # middleware did not crash trying to compare it.
    assert response.status_code in (200, 400)


def test_a_get_request_is_untouched():
    app = FastAPI()

    @app.get("/ping")
    async def ping():
        return {"ok": True}

    app.add_middleware(LimitRequestBody, max_bytes=16)
    client = TestClient(app)

    assert client.get("/ping").status_code == 200


def test_lifespan_still_runs():
    # The middleware sees scope types other than http and must pass them on,
    # or the app never starts.
    started = []

    @asynccontextmanager
    async def lifespan(_app):
        started.append(True)
        yield

    app = FastAPI(lifespan=lifespan)

    @app.get("/ping")
    async def ping():
        return {"ok": True}

    app.add_middleware(LimitRequestBody, max_bytes=16)

    with TestClient(app) as client:
        assert client.get("/ping").status_code == 200

    assert started == [True]


def test_the_limit_the_app_installs_follows_the_upload_setting():
    from app.core.config import settings
    from app.main import app as real_app

    expected = settings.max_upload_mb * 1024 * 1024 + FRAMING_ALLOWANCE
    installed = [
        m for m in real_app.user_middleware if m.cls is LimitRequestBody
    ]

    assert len(installed) == 1
    assert installed[0].kwargs["max_bytes"] == expected


@pytest.mark.asyncio
async def test_a_route_that_already_answered_is_left_alone():
    # Once the response has started the 413 cannot be sent, so the app is let
    # finish rather than having a second reply written over it.
    async def responds_then_reads(scope, receive, send):
        await send({"type": "http.response.start", "status": 200,
                    "headers": [(b"content-type", b"text/plain")]})
        while True:
            message = await receive()
            if message["type"] == "http.disconnect" or not message.get("more_body"):
                break
        await send({"type": "http.response.body", "body": b"done"})

    async def chunks():
        # Chunked, so there is no Content-Length for the header check to see
        # and the overrun is only found once the app is already running.
        for _ in range(4):
            yield b"y" * 16

    limited = LimitRequestBody(responds_then_reads, max_bytes=16)
    transport = httpx.ASGITransport(app=limited)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        response = await client.post("/dribble", content=chunks())

    assert response.status_code == 200
    assert response.text == "done"
