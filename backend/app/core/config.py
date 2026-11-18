import json

from pydantic import Field, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", case_sensitive=False)

    # Ollama
    ollama_base_url: str = "http://localhost:11434"
    ollama_chat_model: str = "llama3"
    ollama_embed_model: str = "nomic-embed-text"

    # Vector store
    chroma_persist_dir: str = "./chroma_db"

    # App
    app_title: str = "Mini Onyx"
    app_version: str = "0.1.0"
    cors_origins: str = '["http://localhost:3000","http://127.0.0.1:3000"]'

    # Uploads
    # The body is held in memory to be parsed, along with the text pulled out
    # of it and the chunks and vectors that follow, so this is the floor on
    # what one request can cost. Unbounded it capped nothing: at 100000 the
    # limit stood at 105 GB, which no upload reaches before the process dies.
    max_upload_mb: int = Field(default=25, ge=1, le=200)

    # RAG
    # chunk_size below 1 makes the chunking loop stop advancing, which hangs
    # ingestion rather than failing, so these are bounded here.
    #
    # The ceiling pairs with rag_top_k: what reaches the model is roughly
    # rag_top_k * chunk_size characters, so capping the chunk count alone
    # bounded nothing. 20 chunks of 100,000 is a two million character
    # prompt. Together they hold the worst case to 80,000, and an embedding
    # model works well below this anyway.
    chunk_size: int = Field(default=500, ge=1, le=4000)
    chunk_overlap: int = Field(default=50, ge=0)
    # The same ceiling QueryRequest.top_k carries. A RAG chat reads this
    # setting rather than that field, so without it the chat path had no
    # ceiling at all: RAG_TOP_K=400 built a 212,000 character system prompt,
    # well past what a local model will hold.
    rag_top_k: int = Field(default=5, ge=1, le=20)
    # Ollama has no batch embed endpoint, so a document is one request per
    # chunk. This bounds how many of them are in flight for a single document,
    # not for the process, so N uploads at once can reach N times this.
    embed_concurrency: int = Field(default=4, ge=1, le=32)

    @model_validator(mode="after")
    def _overlap_leaves_room_to_advance(self):
        # Half, not merely smaller. Chunking steps forward by
        # chunk_size - chunk_overlap, so an overlap just under the chunk size
        # advances a few characters at a time: 499 against 500 turned a
        # 10,000 character document into 9,999 chunks, each one its own embed
        # call and its own stored vector. Half keeps that to about 40.
        if self.chunk_overlap > self.chunk_size // 2:
            raise ValueError(
                f"CHUNK_OVERLAP ({self.chunk_overlap}) must be at most half of "
                f"CHUNK_SIZE ({self.chunk_size}), or chunking barely advances"
            )
        return self

    @property
    def cors_origins_list(self) -> list[str]:
        """Origins as a JSON array or a plain comma-separated list.

        main.py reads this while the app is being imported, so a malformed
        value used to kill startup with a bare JSONDecodeError that named
        neither the setting nor the file it came from.
        """
        raw = self.cors_origins.strip()
        if not raw:
            return []
        if raw.startswith("["):
            try:
                return json.loads(raw)
            except json.JSONDecodeError as e:
                raise ValueError(f"CORS_ORIGINS is not valid JSON: {e}") from e
        return [origin.strip() for origin in raw.split(",") if origin.strip()]


settings = Settings()
