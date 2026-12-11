import json
import logging
import re
from pathlib import Path

from pydantic import Field, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

# Beside the backend, not in whatever directory the server was started from:
# a relative name is resolved against the working directory, so any start
# that was not from backend/ read none of the file and said nothing.
ENV_FILE = Path(__file__).resolve().parents[2] / ".env"

# What a browser puts in Origin: a scheme, then the host and the port, and
# nothing after it. "null" is the one word it sends instead, from a sandboxed
# frame or a file:// page.
ORIGIN = re.compile(r"[a-zA-Z][a-zA-Z0-9+.-]*://[^/?#\s*]+")


def check_origin(origin: object) -> None:
    """Refuse an origin CORS can never match, rather than never matching it.

    Starlette compares the Origin header against the list exactly, so a
    trailing slash, a missing scheme or a wildcard subdomain is not a near
    miss: the app starts, every browser request is blocked, and the only sign
    is in the console of whoever is using the frontend.
    """
    if origin in ("*", "null"):
        return
    if not isinstance(origin, str) or not ORIGIN.fullmatch(origin):
        raise ValueError(
            f"CORS_ORIGINS holds {origin!r}, which is not an origin a browser "
            "can send: it wants scheme://host[:port], with no trailing slash, "
            "no path and no wildcard in the host"
        )


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=ENV_FILE, case_sensitive=False)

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
    log_level: str = "INFO"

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
    # What one document may come apart into. max_upload_mb bounds the bytes
    # that arrive, which turned out not to bound much: an ingest holds the
    # vectors for every chunk, the rows built from them, and the whole
    # collection serialized as one string, and 9.5 MB of text measured 885 MB
    # held at once, about 42 KB a chunk. So 25 MB is roughly 2.3 GB and the
    # 200 MB ceiling is roughly 19 GB, both of which end as an OOM kill that
    # takes every other request with them.
    #
    # 5000 chunks is about 210 MB by that measure, and about 50s of embedding
    # at the default concurrency, so it is close to the practical ceiling on
    # time as well. With the default chunk size it is some 2.2 MB of text,
    # around a thousand pages; raising chunk_size raises what fits, and at the
    # largest chunk size it is nearly 20 MB.
    max_chunks_per_document: int = Field(default=5000, ge=1, le=50000)

    @model_validator(mode="after")
    def _log_level_is_a_real_level(self):
        self.log_level = self.log_level.upper()
        if self.log_level not in ("CRITICAL", "ERROR", "WARNING", "INFO", "DEBUG"):
            raise ValueError(
                f"LOG_LEVEL ({self.log_level}) is not a level name: use one of "
                "CRITICAL, ERROR, WARNING, INFO, DEBUG"
            )
        return self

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

    @model_validator(mode="after")
    def _ollama_url_can_have_paths_joined_to_it(self):
        # Every call appends to this, so a trailing slash makes the path
        # //api/... , which Ollama answers 404 to: a 404 from a server that
        # is plainly up and reachable. A path is kept, since Ollama can sit
        # behind a proxy at one; only the slashes at the end go.
        url = self.ollama_base_url.strip().rstrip("/")
        # Schemes are case-insensitive and httpx lowercases them, so HTTP://
        # has to pass: it was being sent before this check existed.
        if not url.lower().startswith(("http://", "https://")):
            # httpx refuses it as UnsupportedProtocol on every call, so
            # without this the first chat reports it rather than startup.
            raise ValueError(
                f"OLLAMA_BASE_URL ({self.ollama_base_url}) needs an http:// "
                "or https:// scheme"
            )
        self.ollama_base_url = url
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
                origins = json.loads(raw)
            except json.JSONDecodeError as e:
                raise ValueError(f"CORS_ORIGINS is not valid JSON: {e}") from e
        else:
            origins = [origin.strip() for origin in raw.split(",") if origin.strip()]
        for origin in origins:
            check_origin(origin)
        return origins


settings = Settings()


# Configured here rather than in main.py, because main.py imports the routers
# before its own body runs and the store is built during that import. Its
# warnings, the ones that say a collection would not load, were therefore
# already emitted by then: they arrived through logging.lastResort as bare
# text with no level or logger name, below uvicorn's own "INFO:" lines and
# reading as less important, and LOG_LEVEL could not quiet them. Every module
# that logs imports these settings, so this runs first for all of them.
#
# uvicorn configures only its own loggers and leaves the root alone, so this
# is the app's job to do and basicConfig is not a no-op. The level is padded
# into uvicorn's column, and timestamps are left to whatever collects the
# logs, which is what uvicorn's own format does.
logging.basicConfig(
    level=settings.log_level,
    format="%(levelname)s:     %(name)s: %(message)s",
)

# Giving the root logger a level turned on every library that logs at INFO,
# and the http client writes a line per request: embedding one 40-chunk
# document printed 40 of them, so a few hundred chunks bury everything the
# app itself has to say. Before anything configured logging these never
# showed, because lastResort only passes WARNING and above.
#
# They are worth having when someone is actually looking at HTTP, so DEBUG
# still gets them.
_HTTP_CLIENT_LOGGERS = ("httpx", "httpx2", "httpcore")
for _name in _HTTP_CLIENT_LOGGERS:
    logging.getLogger(_name).setLevel(
        logging.DEBUG if settings.log_level == "DEBUG" else logging.WARNING
    )
