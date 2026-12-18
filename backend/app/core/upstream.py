"""Turning a failed call to Ollama into the status that says why."""
import httpx
from fastapi import HTTPException

from services.ollama_service import OllamaRefusedError


def upstream_failure(e: Exception, fallback: str) -> HTTPException:
    """The status for a call that did not come back.

    A 500 says this service broke, so a stopped Ollama had callers and
    proxies reading a bug here and not retrying, while /models answered the
    same condition 503. Ollama refusing the call, which is what a model
    nobody pulled looks like, is 502 the same way: it answered, with a
    no. A generation that outran the timeout is 504, not the 503 it read as:
    Ollama was reached and is still working.
    """
    # Before the reachability check below, which a timeout is one of. A
    # connect timeout means nothing accepted the connection, so it belongs
    # with the rest of those; the others mean Ollama took the request and is
    # still working on it.
    if not isinstance(e, httpx.ConnectTimeout) and isinstance(e, httpx.TimeoutException):
        return HTTPException(
            status_code=504, detail=f"Ollama did not finish within the timeout: {e}"
        )
    if isinstance(e, httpx.RequestError | OSError):
        return HTTPException(status_code=503, detail=f"Could not reach Ollama: {e}")
    if isinstance(e, OllamaRefusedError):
        return HTTPException(status_code=502, detail=str(e))
    return HTTPException(status_code=500, detail=f"{fallback}: {e}")
