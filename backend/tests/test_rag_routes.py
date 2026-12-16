import pytest
from fastapi.testclient import TestClient

from app.main import app
from app.routers import rag as rag_routes

client = TestClient(app)


@pytest.fixture
def empty_store(monkeypatch):
    monkeypatch.setattr(rag_routes.rag_service, "list_collections", lambda: [])


@pytest.fixture
def store(monkeypatch, tmp_path):
    """A real service on a temp dir, with a stub embedder of a chosen width."""
    from app.core import config
    from services.rag_service import RAGService

    monkeypatch.setattr(config.settings, "chroma_persist_dir", str(tmp_path))
    service = RAGService()
    monkeypatch.setattr(rag_routes, "rag_service", service)

    def install(dimensions=1):
        async def embed(text, client=None):
            return [float(len(text))] + [0.0] * (dimensions - 1)

        monkeypatch.setattr("services.rag_service.ollama_service.embed", embed)
        return service

    return install


def test_an_unsupported_extension_is_rejected():
    response = client.post(
        "/rag/ingest",
        files={"file": ("notes.exe", b"binary", "application/octet-stream")},
    )

    assert response.status_code == 400
    assert "Unsupported file type" in response.json()["detail"]


def test_a_file_with_no_extension_is_rejected():
    response = client.post(
        "/rag/ingest",
        files={"file": ("README", b"text", "text/plain")},
    )

    assert response.status_code == 400


def test_an_empty_file_is_rejected():
    response = client.post(
        "/rag/ingest",
        files={"file": ("notes.txt", b"", "text/plain")},
    )

    assert response.status_code == 400
    assert "empty" in response.json()["detail"].lower()


def test_listing_collections_is_empty_rather_than_failing(empty_store):
    response = client.get("/rag/collections")

    assert response.status_code == 200
    assert response.json()["collections"] == []


def test_deleting_an_unknown_collection_is_a_404(monkeypatch):
    async def missing(name):
        return False

    monkeypatch.setattr(rag_routes.rag_service, "delete_collection", missing)

    response = client.delete("/rag/collections/does-not-exist")

    assert response.status_code == 404


def test_an_empty_query_is_rejected():
    response = client.post("/rag/query", json={"query": "", "collection_name": "docs"})

    assert response.status_code == 422


def test_a_whitespace_only_query_is_rejected():
    # Embedding whitespace costs a model call and can only match noise.
    response = client.post("/rag/query", json={"query": "   ", "collection_name": "docs"})

    assert response.status_code == 422


def test_an_empty_collection_name_is_rejected():
    response = client.post("/rag/query", json={"query": "hello", "collection_name": ""})

    assert response.status_code == 422


def test_an_oversized_upload_is_rejected(monkeypatch):
    from app.core import config

    monkeypatch.setattr(config.settings, "max_upload_mb", 1)
    oversized = b"x" * (1024 * 1024 + 1)

    response = client.post(
        "/rag/ingest", files={"file": ("notes.txt", oversized, "text/plain")}
    )

    assert response.status_code == 413
    assert "1 MB limit" in response.json()["detail"]


def test_an_upload_at_the_limit_is_accepted(monkeypatch):
    from app.core import config

    monkeypatch.setattr(config.settings, "max_upload_mb", 1)

    async def ingest(filename, file_bytes, collection_name):
        return collection_name, 1

    monkeypatch.setattr(rag_routes.rag_service, "ingest_document", ingest)

    response = client.post(
        "/rag/ingest",
        files={"file": ("notes.txt", b"x" * (1024 * 1024), "text/plain")},
    )

    assert response.status_code == 200


def test_a_corrupt_pdf_is_a_422_not_a_500():
    # The reader failing on a bad upload is the user's problem to fix, and a
    # 500 would say the server broke while telling them nothing useful.
    response = client.post(
        "/rag/ingest",
        files={"file": ("broken.pdf", b"not a pdf at all", "application/pdf")},
    )

    assert response.status_code == 422
    assert "broken.pdf" in response.json()["detail"]


def test_a_corrupt_docx_is_a_422_not_a_500():
    response = client.post(
        "/rag/ingest",
        files={"file": ("broken.docx", b"not a docx", "application/octet-stream")},
    )

    assert response.status_code == 422


def test_reingesting_a_file_replaces_its_chunks_rather_than_duplicating(monkeypatch, tmp_path):
    from app.core import config
    from services.rag_service import RAGService

    monkeypatch.setattr(config.settings, "chroma_persist_dir", str(tmp_path))

    async def embed(text, client=None):
        return [float(len(text))]

    service = RAGService()
    monkeypatch.setattr("services.rag_service.ollama_service.embed", embed)

    import asyncio

    for _ in range(2):
        asyncio.run(
            service.ingest_document(
                filename="report.txt",
                file_bytes=b"chunk one. chunk two.",
                collection_name="docs",
            )
        )

    stored = service.store.collections["docs"]
    assert len({c["document"] for c in stored}) == len(stored), "chunks were duplicated"


def test_querying_an_unknown_collection_is_a_404(store):
    # It used to answer 200 with no results, which the caller could not tell
    # apart from a collection that had nothing to match.
    store()

    response = client.post(
        "/rag/query", json={"query": "hello", "collection_name": "typo"}
    )

    assert response.status_code == 404
    assert "typo" in response.json()["detail"]


def test_an_unknown_collection_is_not_embedded(store, monkeypatch):
    store()
    calls = []

    async def embed(text, client=None):
        calls.append(text)
        return [1.0]

    monkeypatch.setattr("services.rag_service.ollama_service.embed", embed)

    client.post("/rag/query", json={"query": "hello", "collection_name": "typo"})

    assert calls == []


def test_a_collection_from_another_embedding_model_is_a_422(store):
    # Scoring a 384-dim query against 768-dim chunks is not a server fault,
    # and the 500 it used to answer said nothing about what to change.
    service = store(dimensions=1)
    service.store.add(
        name="docs",
        ids=["1"],
        embeddings=[[1.0, 0.0]],
        documents=["hello"],
        metadatas=[{"source": "a.txt"}],
    )

    response = client.post(
        "/rag/query", json={"query": "hello", "collection_name": "docs"}
    )

    assert response.status_code == 422
    assert "different embedding model" in response.json()["detail"]


def test_a_corrupt_stored_chunk_is_a_500_not_a_422(store):
    # Pydantic's ValidationError is itself a ValueError, so catching that
    # broadly blamed the caller's request for the store's own bad data.
    # A chunk with no text in it is corrupt in a way nothing can serve.
    service = store()
    service.store.add(
        name="docs",
        ids=["1"],
        embeddings=[[1.0]],
        documents=[None],
        metadatas=[{"source": "a.txt"}],
    )

    response = client.post(
        "/rag/query", json={"query": "hello", "collection_name": "docs"}
    )

    assert response.status_code == 500


def test_a_chunk_that_names_no_source_is_still_returned(store):
    # Metadata is the detail about a chunk, not the chunk. Listing and
    # removal already take a null one as naming no source and carry on, so
    # failing the whole query over it was the one path that did not.
    service = store()
    service.store.add(
        name="docs",
        ids=["1"],
        embeddings=[[1.0]],
        documents=["hello"],
        metadatas=[None],
    )

    response = client.post(
        "/rag/query", json={"query": "hello", "collection_name": "docs"}
    )

    assert response.status_code == 200
    assert response.json()["results"][0] == {
        "id": "1",
        "content": "hello",
        "metadata": {},
        "score": 1.0,
    }


def chunks(service, name, *vectors):
    service.store.add(
        name=name,
        ids=[str(i) for i in range(len(vectors))],
        embeddings=list(vectors),
        documents=[f"chunk {i}" for i in range(len(vectors))],
        metadatas=[{"source": "a.txt", "chunk_index": i} for i in range(len(vectors))],
    )


def test_a_query_returns_the_chunks_best_match_first(store, monkeypatch):
    service = store()
    chunks(service, "docs", [0.0, 1.0], [1.0, 0.0])

    async def embed(text, client=None):
        return [1.0, 0.0]

    monkeypatch.setattr("services.rag_service.ollama_service.embed", embed)

    body = client.post(
        "/rag/query", json={"query": "hello", "collection_name": "docs"}
    ).json()

    assert [c["content"] for c in body["results"]] == ["chunk 1", "chunk 0"]
    assert body["results"][0]["score"] == 1.0
    assert body["results"][0]["metadata"]["source"] == "a.txt"
    assert body["query"] == "hello"


def test_top_k_caps_the_results(store, monkeypatch):
    service = store()
    chunks(service, "docs", [1.0, 0.0], [0.9, 0.1], [0.0, 1.0])

    async def embed(text, client=None):
        return [1.0, 0.0]

    monkeypatch.setattr("services.rag_service.ollama_service.embed", embed)

    body = client.post(
        "/rag/query",
        json={"query": "hello", "collection_name": "docs", "top_k": 2},
    ).json()

    assert len(body["results"]) == 2


def test_a_collection_whose_chunks_were_all_removed_still_answers_200(store):
    # It exists, it just has nothing left to match, which is not the 404 that
    # a name nothing was ever ingested into gets.
    service = store()
    chunks(service, "docs", [1.0])
    service.store.remove_source("docs", "a.txt")

    response = client.post(
        "/rag/query", json={"query": "hello", "collection_name": "docs"}
    )

    assert response.status_code == 200
    assert response.json()["results"] == []


def test_a_collection_can_be_queried_by_the_name_it_was_created_with(store):
    # Ingest stores it sanitized, so "my docs" is on disk as "my_docs".
    service = store()
    chunks(service, "my_docs", [1.0])

    response = client.post(
        "/rag/query", json={"query": "hello", "collection_name": "my docs"}
    )

    assert response.status_code == 200
    assert len(response.json()["results"]) == 1


def test_an_oversized_upload_is_rejected_before_it_is_read(monkeypatch):
    # The cap exists to bound what one request allocates, so it has to be
    # applied before read() pulls the whole body into memory.
    # Starlette's class, which is what the route is handed at runtime.
    from starlette.datastructures import UploadFile

    from app.core import config

    monkeypatch.setattr(config.settings, "max_upload_mb", 1)

    async def refuse(self, size=-1):
        raise AssertionError("the body was read before the size was checked")

    monkeypatch.setattr(UploadFile, "read", refuse)

    response = client.post(
        "/rag/ingest",
        files={"file": ("big.txt", b"x" * (2 * 1024 * 1024), "text/plain")},
    )

    assert response.status_code == 413
    assert "1 MB limit" in response.json()["detail"]


def test_a_dotfile_named_after_an_extension_is_rejected_by_the_route():
    # The route read the extension with rsplit and found "txt", while the
    # parser read it with Path().suffix and found nothing. So this got past
    # the route and failed inside the service as "Unsupported file type: ".
    response = client.post(
        "/rag/ingest", files={"file": (".txt", b"hello", "text/plain")}
    )

    assert response.status_code == 400
    assert ".txt" in response.json()["detail"]


def test_the_route_and_the_parser_agree_on_what_is_supported():
    from services.rag_service import SUPPORTED_EXTENSIONS, file_extension, parse_file

    for name in [".txt", "notes.txt", "a.b.md", "UPPER.TXT", "archive.tar.gz", "README"]:
        accepted = file_extension(name) in SUPPORTED_EXTENSIONS
        try:
            parse_file(name, b"hello")
            parser_accepted = True
        except ValueError as e:
            parser_accepted = "Unsupported file type" not in str(e)

        assert accepted == parser_accepted, name


def test_the_collections_route_reports_both_counts(store):
    service = store()
    service.store.add(
        name="docs",
        ids=["1", "2", "3"],
        embeddings=[[1.0]] * 3,
        documents=["a1", "a2", "b1"],
        metadatas=[{"source": "a.txt"}] * 2 + [{"source": "b.md"}],
    )

    body = client.get("/rag/collections").json()

    assert body["collections"] == [{"name": "docs", "document_count": 2, "chunk_count": 3}]


def test_a_misspelled_field_is_rejected_rather_than_ignored(store):
    # Pydantic drops unknown keys, so a misspelled "top_kk" was accepted and
    # simply never read: the query ran with the default instead.
    service = store()
    chunks(service, "docs", [1.0], [1.0], [1.0])

    response = client.post(
        "/rag/query",
        json={"query": "hello", "collection_name": "docs", "top_kk": 1},
    )

    assert response.status_code == 422


def test_deleting_a_collection_removes_it_everywhere(store):
    # The only destructive endpoint, and only its 404 was covered.
    service = store()
    chunks(service, "docs", [1.0], [1.0])

    response = client.delete("/rag/collections/docs")

    assert response.status_code == 200
    assert "docs" not in service.store.collections
    assert not (service.store.persist_dir / "docs.json").exists()
    assert client.get("/rag/collections").json()["collections"] == []


def test_a_deleted_collection_stays_gone_after_a_restart(store):
    from services.rag_service import SimpleVectorStore

    service = store()
    chunks(service, "docs", [1.0])

    client.delete("/rag/collections/docs")

    reopened = SimpleVectorStore(str(service.store.persist_dir))
    assert "docs" not in reopened.collections


def test_deleting_takes_the_name_the_collection_was_created_with(store):
    service = store()
    chunks(service, "my_docs", [1.0])

    response = client.delete("/rag/collections/my docs")

    assert response.status_code == 200
    assert "my_docs" not in service.store.collections


def test_deleting_clears_a_temporary_file_left_by_an_interrupted_save(store):
    service = store()
    chunks(service, "docs", [1.0])
    leftover = service.store.persist_dir / "docs.json.tmp"
    leftover.write_text("half written")

    client.delete("/rag/collections/docs")

    assert not leftover.exists()


def test_deleting_a_collection_that_did_not_load_answers_200(monkeypatch, tmp_path):
    # /health names it, and delete was the obvious next step: it answered
    # "not found", so the file stayed and /health stayed degraded.
    import json

    from app.core import config
    from services.rag_service import RAGService

    whole = json.dumps([{"id": "1", "embedding": [1.0], "norm": 1.0,
                         "document": "a", "metadata": {"source": "a.txt"}}])
    (tmp_path / "docs.json").write_text(whole[:-20])
    monkeypatch.setattr(config.settings, "chroma_persist_dir", str(tmp_path))
    service = RAGService()
    monkeypatch.setattr(rag_routes, "rag_service", service)

    response = client.delete("/rag/collections/docs")

    assert response.status_code == 200
    assert service.store_status()[2] == []
    assert not (tmp_path / "docs.json").exists()


def test_deleting_one_collection_leaves_the_others(store):
    service = store()
    chunks(service, "keep", [1.0])
    chunks(service, "drop", [1.0])

    client.delete("/rag/collections/drop")

    assert list(service.store.collections) == ["keep"]


def blank_pdf(pages=3):
    import io

    from pypdf import PdfWriter

    writer = PdfWriter()
    for _ in range(pages):
        writer.add_blank_page(width=200, height=200)
    buf = io.BytesIO()
    writer.write(buf)
    return buf.getvalue()


def test_a_scanned_pdf_says_it_needs_ocr():
    # A PDF of page images reads as perfectly valid to whoever uploaded it,
    # and the old message named neither the file nor the reason.
    response = client.post(
        "/rag/ingest", files={"file": ("scan.pdf", blank_pdf(), "application/pdf")}
    )

    assert response.status_code == 422
    detail = response.json()["detail"]
    assert "scan.pdf" in detail
    assert "OCR" in detail


def test_an_empty_text_file_names_the_file_without_the_pdf_hint():
    response = client.post(
        "/rag/ingest", files={"file": ("blank.txt", b"   \n  ", "text/plain")}
    )

    assert response.status_code == 422
    detail = response.json()["detail"]
    assert "blank.txt" in detail
    assert "OCR" not in detail


def test_a_document_of_too_many_chunks_is_413_not_an_oom(store, monkeypatch):
    # MAX_UPLOAD_MB bounds the bytes, which bounded little: an ingest holds a
    # vector per chunk, the rows built from them and the collection
    # serialized as one string, and 9.5 MB of text measured 885 MB held at
    # once. The 25 MB default worked out at about 2.3 GB, so the process was
    # killed rather than told.
    from app.core import config

    store()
    monkeypatch.setattr(config.settings, "chunk_size", 10)
    monkeypatch.setattr(config.settings, "chunk_overlap", 0)
    monkeypatch.setattr(config.settings, "max_chunks_per_document", 5)

    response = client.post(
        "/rag/ingest",
        files={"file": ("long.txt", b"x" * 400, "text/plain")},
        data={"collection_name": "docs"},
    )

    assert response.status_code == 413
    detail = response.json()["detail"]
    assert "40 chunks" in detail
    assert "CHUNK_SIZE" in detail


def test_the_limit_is_checked_before_anything_is_embedded(store, monkeypatch):
    # A document that cannot be stored should not cost a model call first.
    from app.core import config

    store()
    calls = []

    async def embed_batch(texts):
        calls.append(len(texts))
        return [[1.0] for _ in texts]

    monkeypatch.setattr("services.rag_service.ollama_service.embed_batch", embed_batch)
    monkeypatch.setattr(config.settings, "chunk_size", 10)
    monkeypatch.setattr(config.settings, "chunk_overlap", 0)
    monkeypatch.setattr(config.settings, "max_chunks_per_document", 2)

    response = client.post(
        "/rag/ingest",
        files={"file": ("long.txt", b"y" * 200, "text/plain")},
        data={"collection_name": "docs"},
    )

    assert response.status_code == 413
    assert calls == []


def test_a_document_inside_the_limit_still_ingests(store, monkeypatch):
    from app.core import config

    store()
    monkeypatch.setattr(config.settings, "chunk_size", 10)
    monkeypatch.setattr(config.settings, "chunk_overlap", 0)
    monkeypatch.setattr(config.settings, "max_chunks_per_document", 40)

    response = client.post(
        "/rag/ingest",
        files={"file": ("long.txt", b"z" * 400, "text/plain")},
        data={"collection_name": "docs"},
    )

    assert response.status_code == 200
    assert response.json()["chunks_added"] == 40


def test_a_second_model_cannot_be_added_to_a_collection(store):
    # Mixing vector lengths made the collection unqueryable under either
    # model, with only a delete to recover.
    service = store(dimensions=2)
    client.post(
        "/rag/ingest",
        files={"file": ("a.txt", b"first file.", "text/plain")},
        data={"collection_name": "docs"},
    )
    store(dimensions=4)

    response = client.post(
        "/rag/ingest",
        files={"file": ("b.txt", b"second file.", "text/plain")},
        data={"collection_name": "docs"},
    )

    assert response.status_code == 422
    assert "embedding model changed" in response.json()["detail"]
    assert {len(c["embedding"]) for c in service.store.collections["docs"]} == {2}


def test_re_ingesting_the_only_file_may_change_model(store):
    # Its chunks go before the new ones land, so nothing is left to clash.
    store(dimensions=2)
    client.post(
        "/rag/ingest",
        files={"file": ("a.txt", b"first file.", "text/plain")},
        data={"collection_name": "docs"},
    )
    service = store(dimensions=4)

    response = client.post(
        "/rag/ingest",
        files={"file": ("a.txt", b"first file again.", "text/plain")},
        data={"collection_name": "docs"},
    )

    assert response.status_code == 200
    assert {len(c["embedding"]) for c in service.store.collections["docs"]} == {4}


def test_a_new_collection_takes_whatever_model_is_set(store):
    store(dimensions=4)

    response = client.post(
        "/rag/ingest",
        files={"file": ("a.txt", b"first file.", "text/plain")},
        data={"collection_name": "fresh"},
    )

    assert response.status_code == 200


def test_a_misspelled_form_field_is_refused(store):
    # The same trap StrictModel was added for on the JSON bodies: an unknown
    # key was dropped, the document went to "default", and the caller was
    # told it had succeeded.
    store()

    response = client.post(
        "/rag/ingest",
        files={"file": ("a.txt", b"some text here.", "text/plain")},
        data={"collection_nam": "reports"},
    )

    assert response.status_code == 422
    assert response.json()["detail"][0]["type"] == "extra_forbidden"


def test_the_spelled_field_still_chooses_the_collection(store):
    store()

    response = client.post(
        "/rag/ingest",
        files={"file": ("a.txt", b"some text here.", "text/plain")},
        data={"collection_name": "reports"},
    )

    assert response.status_code == 200
    assert response.json()["collection_name"] == "reports"


def test_padding_parts_no_longer_slip_past_the_upload_limit(store, monkeypatch):
    # The limit is checked on the part named "file", so a request could carry
    # any number of other parts and be answered 200. They are still parsed
    # before this refuses them, so it closes the silent success, not the cost.
    from app.core import config

    store()
    monkeypatch.setattr(config.settings, "max_upload_mb", 1)
    pad = b"x" * (2 * 1024 * 1024)

    response = client.post(
        "/rag/ingest",
        files=[
            ("file", ("a.txt", b"small text.", "text/plain")),
            ("extra", ("pad.bin", pad, "application/octet-stream")),
        ],
    )

    assert response.status_code == 422


@pytest.mark.parametrize(
    ("name", "data"),
    [
        pytest.param(
            "notes.txt",
            b"\xd0\xcf\x11\xe0\xa1\xb1\x1a\xe1" + bytes(64),
            id="a .doc renamed .txt",
        ),
        pytest.param(
            "diagram.md", b"\x89PNG\r\n\x1a\n" + bytes(96), id="a PNG renamed .md"
        ),
        pytest.param(
            "notes.txt",
            "Hello there, a note worth indexing.".encode("utf-16-le"),
            id="utf-16 saved without a mark",
        ),
    ],
)
def test_a_binary_file_named_txt_is_a_422_not_an_ingest(store, name, data):
    # A reader answers for .pdf and .docx. Text has none to fail: every byte
    # decodes to something, so a renamed .doc went in as noise, chunked and
    # embedded a call at a time, and the upload answered 200.
    store()

    response = client.post("/rag/ingest", files={"file": (name, data, "text/plain")})

    assert response.status_code == 422
    assert name in response.json()["detail"]


def test_a_text_file_with_one_undecodable_byte_still_goes_in(store):
    # The check is for NUL, not for anything that failed to decode. A stray
    # latin-1 byte in a utf-8 file is a typo in one character, and the rest
    # of the document is worth indexing.
    store()

    response = client.post(
        "/rag/ingest",
        files={
            "file": (
                "notes.txt",
                "caf\xe9 au lait, and a sentence to chunk.".encode("latin-1"),
                "text/plain",
            )
        },
    )

    assert response.status_code == 200
    assert response.json()["chunks_added"] == 1
