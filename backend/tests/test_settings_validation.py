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


def test_every_setting_appears_in_the_example_env():
    # start.sh copies .env.example to .env on a first run, so a setting
    # missing from it is one nobody discovers. EMBED_CONCURRENCY was.
    import pathlib
    import re

    example = (pathlib.Path(__file__).parent.parent / ".env.example").read_text()
    documented = set(re.findall(r"^([A-Z_]+)=", example, re.MULTILINE))
    actual = {name.upper() for name in Settings.model_fields}

    assert actual - documented == set(), "settings missing from .env.example"
    assert documented - actual == set(), ".env.example names settings that do not exist"
