from fastapi import APIRouter

from app.core.config import settings
from schemas.schemas import HealthResponse
from services.ollama_service import ollama_service
from services.rag_service import rag_service

router = APIRouter(tags=["health"])


@router.get("/health", response_model=HealthResponse)
async def health_check():
    """Check if the backend and Ollama are reachable."""
    ollama_ok, reason, models_missing = await ollama_service.probe()
    store_path, store_writable, unloaded = rag_service.store_status()
    # Degraded rather than a failure status for any of these: the API is
    # still answering, and a readiness probe that restarted it would not
    # bring back a missing volume, an unreachable Ollama or a model nobody
    # has pulled.
    degraded = not ollama_ok or not store_writable or unloaded or models_missing
    return HealthResponse(
        status="degraded" if degraded else "ok",
        ollama_connected=ollama_ok,
        ollama_error=reason,
        ollama_url=settings.ollama_base_url,
        store_path=store_path,
        store_writable=store_writable,
        collections_unloaded=unloaded,
        models_missing=models_missing,
        chat_model=settings.ollama_chat_model,
        embed_model=settings.ollama_embed_model,
        version=settings.app_version,
    )
