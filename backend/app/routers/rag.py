from typing import Annotated

from fastapi import APIRouter, Form, HTTPException, UploadFile
from pydantic import Field

from app.core.config import settings
from app.core.openapi import (
    refused,
    timed_out,
    too_large,
    unprocessable,
    unreachable,
)
from app.core.upstream import upstream_failure
from schemas.schemas import (
    CollectionInfo,
    CollectionsResponse,
    IngestResponse,
    QueryRequest,
    QueryResponse,
    StrictModel,
)
from services.rag_service import (
    SUPPORTED_EXTENSIONS,
    CollectionNotFoundError,
    DocumentTooLargeError,
    EmbeddingMismatchError,
    file_extension,
    rag_service,
)

router = APIRouter(prefix="/rag", tags=["rag"])


class IngestForm(StrictModel):
    file: UploadFile
    # A whitespace name used to be accepted and sanitized into a collection
    # literally named "___". An empty value still takes the default, since
    # form parsing cannot tell it from the field being absent.
    collection_name: str = Field(default="default", min_length=1, pattern=r"\S")


@router.post(
    "/ingest",
    response_model=IngestResponse,
    responses={
        400: {"description": "Unsupported file type, or an empty upload."},
        413: {
            "description": (
                "Larger than MAX_UPLOAD_MB, or more chunks than "
                "MAX_CHUNKS_PER_DOCUMENT."
            )
        },
        422: unprocessable(
            "The file could not be read, held no text, or was embedded by a "
            "different model than the collection."
        ),
        500: {"description": "Embedding or storing the document failed."},
        502: refused(),
        503: unreachable(),
        504: timed_out(),
    },
)
async def ingest_document(form: Annotated[IngestForm, Form()]):
    """
    Upload a document (PDF, DOCX, TXT, MD).
    It gets parsed, chunked, embedded via Ollama, and stored in the vector store.
    """
    file, collection_name = form.file, form.collection_name
    filename = file.filename or "unknown"

    if file_extension(filename) not in SUPPORTED_EXTENSIONS:
        raise HTTPException(
            status_code=400,
            detail=(
                f"Unsupported file type for '{filename}'. "
                f"Supported: {', '.join(SUPPORTED_EXTENSIONS)}"
            ),
        )

    # The whole upload is held in memory to be parsed, so cap it rather than
    # letting one request decide how much the process allocates.
    max_bytes = settings.max_upload_mb * 1024 * 1024
    oversized = f"File is larger than the {settings.max_upload_mb} MB limit."

    # The multipart parser sets size, so the cap can be applied before read()
    # allocates the body. Checking it afterwards meant a 12 MB upload was held
    # in memory in full only to be rejected against a 1 MB limit.
    if file.size is not None and file.size > max_bytes:
        raise HTTPException(status_code=413, detail=oversized)

    file_bytes = await file.read()
    if not file_bytes:
        raise HTTPException(status_code=400, detail="Uploaded file is empty.")

    # A parser that reports no size still has to be bounded.
    if len(file_bytes) > max_bytes:
        raise HTTPException(status_code=413, detail=oversized)

    try:
        col_name, chunks_added = await rag_service.ingest_document(
            filename=filename,
            file_bytes=file_bytes,
            collection_name=collection_name,
        )
    # Before the ValueError below, which it is one of. The file arrived whole
    # and reads fine; there is just more of it than this can index.
    except DocumentTooLargeError as e:
        raise HTTPException(status_code=413, detail=str(e)) from e
    except ValueError as e:
        raise HTTPException(status_code=422, detail=str(e)) from e
    except Exception as e:
        raise upstream_failure(e, "Ingestion failed") from e

    return IngestResponse(
        collection_name=col_name,
        chunks_added=chunks_added,
        filename=filename,
        message=(
            f"Successfully ingested '{filename}' into collection "
            f"'{col_name}' ({chunks_added} chunks)."
        ),
    )


@router.post(
    "/query",
    response_model=QueryResponse,
    responses={
        404: {"description": "No such collection."},
        413: too_large(),
        422: unprocessable("The collection was built by a different embedding model."),
        500: {"description": "The search failed."},
        502: refused(),
        503: unreachable(),
        504: timed_out(),
    },
)
async def query_documents(request: QueryRequest):
    """
    Search a collection for chunks relevant to a query.
    Returns top-k chunks with similarity scores.
    """
    try:
        chunks = await rag_service.query(
            query_text=request.query,
            collection_name=request.collection_name,
            top_k=request.top_k,
        )
    except CollectionNotFoundError as e:
        raise HTTPException(status_code=404, detail=str(e)) from e
    except EmbeddingMismatchError as e:
        # The collection was built with a different embedding model, which the
        # caller fixes by setting OLLAMA_EMBED_MODEL back or re-ingesting. A
        # 500 claimed the server had broken, as the ingest route used to.
        raise HTTPException(status_code=422, detail=str(e)) from e
    except Exception as e:
        raise upstream_failure(e, "Query failed") from e

    return QueryResponse(query=request.query, results=chunks)


@router.get(
    "/collections",
    response_model=CollectionsResponse,
    responses={500: {"description": "The collections could not be read."}},
)
async def list_collections():
    """List all collections with document counts."""
    try:
        collections = rag_service.list_collections()
        return CollectionsResponse(
            collections=[CollectionInfo(**c) for c in collections]
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e)) from e


@router.delete(
    "/collections/{collection_name}",
    responses={404: {"description": "No such collection."}},
)
async def delete_collection(collection_name: str):
    """Delete a collection and all its documents."""
    success = await rag_service.delete_collection(collection_name)
    if not success:
        raise HTTPException(status_code=404, detail=f"Collection '{collection_name}' not found.")
    return {"message": f"Collection '{collection_name}' deleted successfully."}
