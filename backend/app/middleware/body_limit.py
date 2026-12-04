import json
import logging

from starlette.datastructures import Headers
from starlette.types import ASGIApp, Message, Receive, Scope, Send

logger = logging.getLogger(__name__)

# Allowance over MAX_UPLOAD_MB for multipart framing, the collection_name
# field and any JSON body, none of which carry a document.
FRAMING_ALLOWANCE = 1024 * 1024


class LimitRequestBody:
    """Refuse a request body past the limit before anything parses it."""

    def __init__(self, app: ASGIApp, max_bytes: int):
        self.app = app
        self.max_bytes = max_bytes

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        if self._over_declared_limit(scope):
            await self._refuse(send, "Content-Length")
            return

        read = 0
        responding = False
        refused = False

        async def counted() -> Message:
            nonlocal read, refused
            message = await receive()
            if message["type"] != "http.request":
                return message
            read += len(message.get("body", b""))
            if read <= self.max_bytes:
                return message
            # Answered from here rather than by raising: the app reads the
            # body inside its own except Exception, which would turn the
            # overrun into whatever that handler reports.
            if not responding:
                await self._refuse(send, "the bytes that arrived")
                refused = True
            return {"type": "http.disconnect"}

        async def watched(message: Message) -> None:
            nonlocal responding
            if refused:
                return
            if message["type"] == "http.response.start":
                responding = True
            await send(message)

        await self.app(scope, counted, watched)

    def _over_declared_limit(self, scope: Scope) -> bool:
        declared = Headers(scope=scope).get("content-length")
        if declared is None:
            return False
        try:
            return int(declared) > self.max_bytes
        except ValueError:
            return False

    async def _refuse(self, send: Send, by: str) -> None:
        limit = self.max_bytes // (1024 * 1024)
        allowance = FRAMING_ALLOWANCE // (1024 * 1024)
        logger.warning("Refused a request body over the %s MB limit, by %s", limit, by)
        body = json.dumps({
            "detail": (
                f"Request body is larger than the {limit} MB limit: MAX_UPLOAD_MB "
                f"plus {allowance} MB for the rest of the request."
            )
        }).encode()
        await send({
            "type": "http.response.start",
            "status": 413,
            "headers": [
                (b"content-type", b"application/json"),
                (b"content-length", str(len(body)).encode()),
            ],
        })
        await send({"type": "http.response.body", "body": body})
