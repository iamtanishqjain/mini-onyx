"""Helpers for documenting responses, to keep the route decorators readable."""


def unprocessable(description: str) -> dict:
    """A 422 that says more without dropping the validation schema.

    Supplying a 422 replaces FastAPI's automatic entry outright, schema and
    all, so a bare description left clients unable to see the shape of a
    validation error. Naming the schema again keeps both.
    """
    return {
        "description": description,
        "content": {
            "application/json": {
                "schema": {"$ref": "#/components/schemas/HTTPValidationError"}
            }
        },
    }


def too_large() -> dict:
    """The 413 the body limit answers, which every route with a body can hit.

    It is middleware, ahead of routing, so it is not /rag/ingest's alone:
    a chat with a 30 MB message in it is refused the same way.
    """
    return {
        "description": (
            "Request body larger than MAX_UPLOAD_MB plus 1 MB for the rest of "
            "the request. Refused before the route runs."
        )
    }


def unreachable() -> dict:
    """The 503 every route that calls Ollama can answer."""
    return {"description": "Ollama could not be reached."}


def refused() -> dict:
    """The 502 for a call Ollama answered with an error of its own."""
    return {
        "description": (
            "Ollama answered with an error, which is what a model that has "
            "not been pulled looks like. Its own message is passed through."
        )
    }


def timed_out() -> dict:
    """The 504 for a call Ollama accepted and did not finish in time."""
    return {
        "description": (
            "Ollama took the request and did not answer within the timeout. "
            "Reported apart from 503, which means it was not reached at all."
        )
    }
