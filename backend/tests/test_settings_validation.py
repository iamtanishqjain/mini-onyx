import pytest
from pydantic import ValidationError

from app.core.config import Settings


def test_a_zero_chunk_size_is_rejected():
    # split_text stops advancing at 0, so ingestion hangs instead of failing.
    with pytest.raises(ValidationError):
        Settings(chunk_size=0)


def test_a_negative_overlap_is_rejected():
    with pytest.raises(ValidationError):
        Settings(chunk_overlap=-1)


def test_an_overlap_as_big_as_the_chunk_is_rejected():
    with pytest.raises(ValidationError, match="CHUNK_OVERLAP"):
        Settings(chunk_size=100, chunk_overlap=100)


def test_a_zero_upload_limit_is_rejected():
    with pytest.raises(ValidationError):
        Settings(max_upload_mb=0)


def test_a_zero_top_k_is_rejected():
    with pytest.raises(ValidationError):
        Settings(rag_top_k=0)


def test_the_defaults_are_valid():
    s = Settings()

    assert s.chunk_size > s.chunk_overlap >= 0
    assert s.max_upload_mb >= 1


def test_rag_top_k_cannot_exceed_the_query_routes_ceiling():
    # A RAG chat reads this setting instead of QueryRequest.top_k, so an
    # unbounded value here was a way round that field's limit of 20.
    # RAG_TOP_K=400 built a 212,000 character system prompt.
    with pytest.raises(ValidationError):
        Settings(rag_top_k=400)


def test_rag_top_k_at_the_ceiling_is_accepted():
    assert Settings(rag_top_k=20).rag_top_k == 20


def test_chunk_size_cannot_undo_the_rag_top_k_ceiling():
    # What reaches the model is roughly rag_top_k * chunk_size characters,
    # so bounding the chunk count alone bounded nothing: 20 chunks of
    # 100,000 is a two million character prompt.
    with pytest.raises(ValidationError):
        Settings(chunk_size=100_000)


def test_the_worst_case_rag_context_is_bounded():
    s = Settings(chunk_size=4000, chunk_overlap=0, rag_top_k=20)

    assert s.chunk_size * s.rag_top_k <= 80_000


def test_a_sensible_chunk_size_is_still_accepted():
    assert Settings(chunk_size=1500).chunk_size == 1500


def example_env() -> str:
    import pathlib

    return (pathlib.Path(__file__).parent.parent / ".env.example").read_text()


def readme_env_block(readme: str) -> str:
    """The one ```env block a README shows, without the filename line."""
    import pathlib

    repo = pathlib.Path(__file__).resolve().parents[2]
    text = (repo / readme).read_text(encoding="utf-8")
    parts = text.split("```env\n")
    assert len(parts) == 2, f"{readme} has {len(parts) - 1} env blocks"
    return parts[1].split("```")[0].replace("# backend/.env\n", "", 1)


def test_every_setting_appears_in_the_example_env():
    # start.sh copies .env.example to .env on a first run, so a setting
    # missing from it is one nobody discovers. EMBED_CONCURRENCY was.
    import re

    documented = set(re.findall(r"^([A-Z_]+)=", example_env(), re.MULTILINE))
    actual = {name.upper() for name in Settings.model_fields}

    assert actual - documented == set(), "settings missing from .env.example"
    assert documented - actual == set(), ".env.example names settings that do not exist"


@pytest.mark.parametrize("readme", ["README.md", "backend/README.md"])
def test_the_readme_env_block_matches_the_example(readme):
    # Both READMEs print the block as the contents of backend/.env, so each
    # is another copy of the file and each drifted. Comparing the whole block
    # rather than the names, since a stale comment misleads as readily as a
    # missing line.
    assert readme_env_block(readme).strip() == example_env().strip(), (
        f"{readme} no longer matches backend/.env.example"
    )


def test_an_overlap_above_half_the_chunk_is_rejected():
    # Chunking steps forward by chunk_size - chunk_overlap. At 499 against
    # 500 that is one character a time: a 10,000 character document became
    # 9,999 chunks, each its own embed call and stored vector.
    with pytest.raises(ValidationError):
        Settings(chunk_size=500, chunk_overlap=499)

    with pytest.raises(ValidationError):
        Settings(chunk_size=500, chunk_overlap=251)


def test_an_overlap_of_exactly_half_is_accepted():
    assert Settings(chunk_size=500, chunk_overlap=250).chunk_overlap == 250


def test_the_accepted_overlap_keeps_the_chunk_count_sane():
    from services.rag_service import split_text

    settings = Settings(chunk_size=500, chunk_overlap=250)
    document = "word " * 2000  # 10,000 characters

    chunks = split_text(document, settings.chunk_size, settings.chunk_overlap)

    assert len(chunks) < 60, f"{len(chunks)} chunks for {len(document)} characters"


def test_max_upload_mb_has_a_ceiling_of_its_own():
    # The cap exists to bound what one request allocates, so leaving the cap
    # itself unbounded capped nothing: 100000 put the limit at 105 GB.
    with pytest.raises(ValidationError):
        Settings(max_upload_mb=100_000)


def test_a_large_but_workable_upload_limit_is_accepted():
    assert Settings(max_upload_mb=200).max_upload_mb == 200


def test_a_log_level_that_is_not_a_level_is_rejected():
    with pytest.raises(ValidationError):
        Settings(log_level="chatty")


def test_a_log_level_is_accepted_in_any_case():
    assert Settings(log_level="debug").log_level == "DEBUG"
    assert Settings(log_level="Warning").log_level == "WARNING"


def test_the_http_client_is_quiet_at_the_default_level():
    # Giving the root logger a level turned on every library logging at INFO,
    # and the client writes a line per request: embedding a 40-chunk document
    # printed 40 of them.
    import logging

    import app.core.config  # noqa: F401 - imported for the logging setup

    for name in ("httpx", "httpx2", "httpcore"):
        assert logging.getLogger(name).level >= logging.WARNING, name


def test_debug_still_reaches_the_http_client(monkeypatch):
    # Someone setting DEBUG is looking at HTTP, so those lines are the point.
    import importlib
    import logging

    from app.core import config

    monkeypatch.setenv("LOG_LEVEL", "DEBUG")
    try:
        importlib.reload(config)
        assert logging.getLogger("httpx").level == logging.DEBUG
    finally:
        monkeypatch.delenv("LOG_LEVEL", raising=False)
        importlib.reload(config)


def test_every_module_still_reads_the_same_settings_object():
    # Runs after the reload above on purpose: the services hold the object
    # they imported, so a reload that is not put back leaves them reading a
    # Settings nobody else writes to.
    from app.core import config
    from services import ollama_service, rag_service

    assert ollama_service.settings is config.settings
    assert rag_service.settings is config.settings


def test_the_env_file_is_found_wherever_the_server_was_started(monkeypatch, tmp_path):
    # ".env" is resolved against the working directory, so an IDE run
    # configuration or a unit file with no WorkingDirectory read none of it
    # and the app came up on defaults: no CORS origins from the file, the
    # wrong Ollama URL, a store directory somewhere else, nothing logged.
    import pathlib

    from app.core import config

    monkeypatch.chdir(tmp_path)
    configured = pathlib.Path(Settings.model_config["env_file"])

    assert configured.is_absolute()
    assert configured == pathlib.Path(config.__file__).resolve().parents[2] / ".env"


def test_a_trailing_slash_comes_off_the_ollama_url():
    # Paths are appended to it, so it built http://host:11434//api/tags and
    # Ollama answered 404: a 404 from a server that is plainly running.
    assert Settings(ollama_base_url="http://h:11434/").ollama_base_url == "http://h:11434"
    assert Settings(ollama_base_url="http://h:11434///").ollama_base_url == "http://h:11434"


def test_the_scheme_is_matched_whatever_its_case():
    assert Settings(ollama_base_url="HTTP://h:11434/").ollama_base_url == "HTTP://h:11434"


def test_a_proxy_path_in_the_ollama_url_is_kept():
    # Ollama behind a reverse proxy lives at a path, which is not the
    # trailing slash this is trimming.
    settings = Settings(ollama_base_url="https://gateway.example/ollama/")

    assert settings.ollama_base_url == "https://gateway.example/ollama"


@pytest.mark.parametrize(
    "value",
    [
        pytest.param("localhost:11434", id="no scheme"),
        pytest.param("ollama", id="a bare host"),
        pytest.param("ftp://ollama:11434", id="a scheme httpx will not send"),
        pytest.param("http://", id="a scheme and nothing else"),
    ],
)
def test_an_ollama_url_httpx_cannot_send_is_rejected(value):
    # httpx raises UnsupportedProtocol on every call, so without this the
    # first chat reported it and startup said nothing.
    with pytest.raises(ValidationError, match="OLLAMA_BASE_URL"):
        Settings(ollama_base_url=value)
