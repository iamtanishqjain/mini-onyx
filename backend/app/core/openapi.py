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
