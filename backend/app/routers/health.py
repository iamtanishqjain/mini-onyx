from fastapi import APIRouter

from app.core.config import settings
from schemas.schemas import HealthResponse
from services.ollama_service import ollama_service
from services.rag_service import rag_service

router = APIRouter(tags=["health"])


@router.get("/health", response_model=HealthResponse)
async def health_check():
    """Check if the backend and Ollama are reachable."""
    ollama_ok, reason = await ollama_service.probe()
    store_path, store_writable, unloaded = rag_service.store_status()
    return HealthResponse(
        # Degraded rather than a failure status either way: the API is still
        # answering, and a readiness probe that restarted it would not bring
        # back a missing volume or an unreachable Ollama.
        status="ok" if ollama_ok and store_writable and not unloaded else "degraded",
        ollama_connected=ollama_ok,
        ollama_error=reason,
        ollama_url=settings.ollama_base_url,
        store_path=store_path,
        store_writable=store_writable,
        collections_unloaded=unloaded,
        chat_model=settings.ollama_chat_model,
        embed_model=settings.ollama_embed_model,
        version=settings.app_version,
    )
