import asyncio
import json
import time

import pytest

from services.rag_service import EmbeddingMismatchError, SimpleVectorStore


def test_a_corrupt_collection_does_not_stop_the_store_loading(tmp_path, caplog):
    # A crash part-way through a write leaves a truncated file. Loading used to
    # raise, and because the store is built at import time the whole app died.
    (tmp_path / "good.json").write_text(json.dumps([{"id": "1", "document": "hi"}]))
    (tmp_path / "broken.json").write_text("{not json")

    store = SimpleVectorStore(str(tmp_path))

    assert "good" in store.collections
    assert "broken" not in store.collections


def test_the_readable_collections_are_still_listed(tmp_path):
    (tmp_path / "good.json").write_text(json.dumps([{"id": "1", "document": "hi"}]))
    (tmp_path / "broken.json").write_text("")

    store = SimpleVectorStore(str(tmp_path))

    assert [c["name"] for c in store.list_collections()] == ["good"]


def test_saving_leaves_no_temporary_file_behind(tmp_path):
    store = SimpleVectorStore(str(tmp_path))
    store.add(
        name="docs",
        ids=["1"],
        embeddings=[[0.1, 0.2]],
        documents=["hello"],
        metadatas=[{"source": "a.txt"}],
    )

    assert (tmp_path / "docs.json").exists()
    assert list(tmp_path.glob("*.tmp")) == []


def test_a_saved_collection_reloads(tmp_path):
    store = SimpleVectorStore(str(tmp_path))
    store.add(
        name="docs",
        ids=["1"],
        embeddings=[[0.1, 0.2]],
        documents=["hello"],
        metadatas=[{"source": "a.txt"}],
    )

    reopened = SimpleVectorStore(str(tmp_path))

    assert len(reopened.collections["docs"]) == 1


def test_a_mismatched_embedding_length_is_an_error_not_a_wrong_score(tmp_path):
    # Changing the embedding model leaves old vectors a different length.
    # zip used to compare the shared prefix and return a plausible number.
    store = SimpleVectorStore(str(tmp_path))
    store.add(
        name="docs",
        ids=["1"],
        embeddings=[[1.0, 0.0, 0.0, 99.0, 99.0]],
        documents=["hello"],
        metadatas=[{"source": "a.txt"}],
    )

    with pytest.raises(ValueError, match="different embedding model"):
        store.query("docs", [1.0, 0.0, 0.0], top_k=1)


def test_adding_fewer_embeddings_than_chunks_is_an_error(tmp_path):
    store = SimpleVectorStore(str(tmp_path))

    with pytest.raises(ValueError):
        store.add(
            name="docs",
            ids=["1", "2", "3"],
            embeddings=[[0.1], [0.2]],
            documents=["a", "b", "c"],
            metadatas=[{}, {}, {}],
        )


def test_removing_a_source_leaves_the_other_documents(tmp_path):
    store = SimpleVectorStore(str(tmp_path))
    store.add(
        name="docs",
        ids=["1", "2"],
        embeddings=[[1.0], [2.0]],
        documents=["from a", "from b"],
        metadatas=[{"source": "a.pdf"}, {"source": "b.pdf"}],
    )

    removed = store.remove_source("docs", "a.pdf")

    assert removed == 1
    assert [c["document"] for c in store.collections["docs"]] == ["from b"]


def test_removing_an_unknown_source_changes_nothing(tmp_path):
    store = SimpleVectorStore(str(tmp_path))
    store.add(
        name="docs",
        ids=["1"],
        embeddings=[[1.0]],
        documents=["hello"],
        metadatas=[{"source": "a.pdf"}],
    )

    assert store.remove_source("docs", "nope.pdf") == 0
    assert len(store.collections["docs"]) == 1


def test_a_zero_query_vector_scores_everything_zero(tmp_path):
    store = SimpleVectorStore(str(tmp_path))
    # The query norm is computed once in query() now, so the zero guard that
    # used to sit per chunk has to still hold for the whole scoring pass.
    store.add(
        name="docs",
        ids=["1", "2"],
        embeddings=[[1.0, 0.0], [0.0, 1.0]],
        documents=["a", "b"],
        metadatas=[{"source": "a.txt"}, {"source": "b.txt"}],
    )

    results = store.query("docs", [0.0, 0.0], top_k=5)

    assert [score for _, score in results] == [0.0, 0.0]


def test_scores_are_unchanged_by_the_hoisted_norm(tmp_path):
    store = SimpleVectorStore(str(tmp_path))
    # cos between [3,4] (norm 5) and [1,0] is 3/5, and with [0,1] is 4/5.
    store.add(
        name="docs",
        ids=["1", "2"],
        embeddings=[[1.0, 0.0], [0.0, 1.0]],
        documents=["a", "b"],
        metadatas=[{"source": "a.txt"}, {"source": "b.txt"}],
    )

    scores = {item["document"]: score for item, score in store.query("docs", [3.0, 4.0], 5)}

    assert scores["a"] == pytest.approx(0.6)
    assert scores["b"] == pytest.approx(0.8)


def test_replacing_a_source_writes_the_collection_once(tmp_path, monkeypatch):
    # Removing then adding wrote the whole file twice per re-ingest.
    store = SimpleVectorStore(str(tmp_path))
    store.add(
        name="docs",
        ids=["1"],
        embeddings=[[1.0]],
        documents=["old"],
        metadatas=[{"source": "a.txt"}],
    )

    saves = []
    original = SimpleVectorStore._save
    monkeypatch.setattr(
        SimpleVectorStore,
        "_save",
        lambda self, name: (saves.append(name), original(self, name))[1],
    )

    store.replace_source(
        name="docs",
        source="a.txt",
        ids=["2"],
        embeddings=[[1.0]],
        documents=["new"],
        metadatas=[{"source": "a.txt"}],
    )

    assert saves == ["docs"]
    assert [c["document"] for c in store.collections["docs"]] == ["new"]


def test_replacing_a_source_leaves_other_sources_alone(tmp_path):
    store = SimpleVectorStore(str(tmp_path))
    store.add(
        name="docs",
        ids=["1", "2"],
        embeddings=[[1.0], [1.0]],
        documents=["from a", "from b"],
        metadatas=[{"source": "a.txt"}, {"source": "b.txt"}],
    )

    store.replace_source(
        name="docs",
        source="a.txt",
        ids=["3"],
        embeddings=[[1.0]],
        documents=["new a"],
        metadatas=[{"source": "a.txt"}],
    )

    assert sorted(c["document"] for c in store.collections["docs"]) == ["from b", "new a"]


def test_a_short_embeddings_list_stores_nothing(tmp_path):
    # zip(strict=True) raises only after yielding the common prefix, so the
    # chunks were appended one by one and the first few stayed behind.
    store = SimpleVectorStore(str(tmp_path))

    with pytest.raises(ValueError):
        store.add(
            name="docs",
            ids=["1", "2", "3"],
            embeddings=[[1.0]],
            documents=["a", "b", "c"],
            metadatas=[{"source": "a.txt"}] * 3,
        )

    assert store.collections.get("docs", []) == []


def test_a_value_that_cannot_be_saved_leaves_no_temporary_file(tmp_path):
    # Streaming into the file wrote part of the collection before hitting the
    # bad value, leaving a .tmp file holding a truncated collection.
    store = SimpleVectorStore(str(tmp_path))

    with pytest.raises(TypeError):
        store.add(
            name="docs",
            ids=["1"],
            embeddings=[object()],
            documents=["hello"],
            metadatas=[{"source": "a.txt"}],
        )

    assert list(tmp_path.glob("*.tmp")) == []


@pytest.mark.asyncio
async def test_saving_a_collection_does_not_stall_the_event_loop(tmp_path, monkeypatch):
    # Writing a large collection is seconds of work. On the loop thread it
    # stalls every other request for the whole write.
    from app.core import config
    from services.rag_service import RAGService

    monkeypatch.setattr(config.settings, "chroma_persist_dir", str(tmp_path))
    service = RAGService()

    async def embed(text, client=None):
        return [1.0]

    monkeypatch.setattr("services.rag_service.ollama_service.embed", embed)
    monkeypatch.setattr(SimpleVectorStore, "_save", lambda self, name: time.sleep(0.3))

    ticks = 0

    async def ticker():
        nonlocal ticks
        while True:
            await asyncio.sleep(0.01)
            ticks += 1

    task = asyncio.create_task(ticker())
    await service.ingest_document("report.txt", b"hello there", "docs")
    task.cancel()

    assert ticks > 5, "the event loop was blocked for the whole save"


@pytest.mark.asyncio
async def test_deleting_a_collection_does_not_stall_the_event_loop(tmp_path, monkeypatch):
    # delete takes the same lock the writes do, so running it on the loop
    # thread stalled every request until a save in progress finished.
    from app.core import config
    from services.rag_service import RAGService

    monkeypatch.setattr(config.settings, "chroma_persist_dir", str(tmp_path))
    service = RAGService()

    async def embed(text, client=None):
        return [1.0]

    monkeypatch.setattr("services.rag_service.ollama_service.embed", embed)
    service.store.add(
        name="other",
        ids=["1"],
        embeddings=[[1.0]],
        documents=["x"],
        metadatas=[{"source": "x.txt"}],
    )
    monkeypatch.setattr(SimpleVectorStore, "_save", lambda self, name: time.sleep(0.3))

    ticks = 0

    async def ticker():
        nonlocal ticks
        while True:
            await asyncio.sleep(0.01)
            ticks += 1

    task = asyncio.create_task(ticker())
    ingest = asyncio.create_task(service.ingest_document("a.txt", b"hello", "docs"))
    await asyncio.sleep(0.05)
    await service.delete_collection("other")
    await ingest
    task.cancel()

    assert ticks > 5, "the event loop was blocked waiting on the write lock"


def test_listing_counts_documents_and_chunks_separately(tmp_path):
    # document_count was len(items), so two uploaded files holding five
    # chunks between them reported as five documents.
    store = SimpleVectorStore(str(tmp_path))
    store.add(
        name="docs",
        ids=["1", "2", "3", "4", "5"],
        embeddings=[[1.0]] * 5,
        documents=["a1", "a2", "a3", "b1", "b2"],
        metadatas=[{"source": "a.txt"}] * 3 + [{"source": "b.md"}] * 2,
    )

    listed = store.list_collections()[0]

    assert listed["document_count"] == 2
    assert listed["chunk_count"] == 5


def malformed_chunk():
    # Valid JSON that _load_all accepts, with metadata present but null.
    return {"id": "1", "embedding": [1.0], "document": "hello", "metadata": None}


def test_listing_survives_a_chunk_with_no_metadata(tmp_path):
    (tmp_path / "docs.json").write_text(json.dumps([malformed_chunk()]))
    store = SimpleVectorStore(str(tmp_path))

    listed = store.list_collections()[0]

    assert listed["chunk_count"] == 1
    assert listed["document_count"] == 1


def test_removing_a_source_survives_a_chunk_with_no_metadata(tmp_path):
    (tmp_path / "docs.json").write_text(json.dumps([malformed_chunk()]))
    store = SimpleVectorStore(str(tmp_path))

    # It names no source, so it is not the one being removed and stays put.
    assert store.remove_source("docs", "a.txt") == 0
    assert len(store.collections["docs"]) == 1


@pytest.mark.parametrize(
    "payload",
    [
        pytest.param({"not": "a list"}, id="a JSON object"),
        pytest.param(["alpha", "beta"], id="a list of strings"),
        pytest.param([None], id="a list of nulls"),
        pytest.param(42, id="a bare number"),
    ],
)
def test_a_collection_of_the_wrong_shape_is_skipped(tmp_path, payload):
    # Parsing was the only check, so these loaded and then broke whatever
    # touched them: listing answered 500 on a string where a chunk belonged.
    (tmp_path / "docs.json").write_text(json.dumps(payload))
    (tmp_path / "good.json").write_text(
        json.dumps([{"id": "1", "embedding": [1.0], "document": "hi", "metadata": {}}])
    )

    store = SimpleVectorStore(str(tmp_path))

    assert "docs" not in store.collections
    assert "good" in store.collections
    assert [c["name"] for c in store.list_collections()] == ["good"]


def test_an_unusable_store_directory_names_the_setting(tmp_path):
    # The store is built while the module is imported, so this stops the app
    # before it serves anything. The bare OSError said neither which setting
    # was at fault nor what was wrong with it.
    blocker = tmp_path / "store"
    blocker.write_text("a file sitting where the directory should be")

    with pytest.raises(RuntimeError, match="CHROMA_PERSIST_DIR"):
        SimpleVectorStore(str(blocker))


def test_the_failure_keeps_the_underlying_reason(tmp_path):
    blocker = tmp_path / "store"
    blocker.write_text("a file")

    with pytest.raises(RuntimeError) as raised:
        SimpleVectorStore(str(blocker))

    assert isinstance(raised.value.__cause__, OSError)
    assert str(blocker) in str(raised.value)


def test_a_chunk_keeps_its_norm(tmp_path):
    # It never changes once the vector is written, and recomputing it for
    # every chunk on every query was a third of the scoring time.
    store = SimpleVectorStore(str(tmp_path))
    store.add(
        name="docs",
        ids=["1"],
        embeddings=[[3.0, 4.0]],
        documents=["hello"],
        metadatas=[{"source": "a.txt"}],
    )

    assert store.collections["docs"][0]["norm"] == pytest.approx(5.0)


def test_a_collection_written_before_norms_were_stored_still_scores(tmp_path):
    # Collections persist on disk, so the ones already there have no norm.
    (tmp_path / "docs.json").write_text(
        json.dumps(
            [
                {
                    "id": "1",
                    "embedding": [1.0, 0.0],
                    "document": "on topic",
                    "metadata": {"source": "a.txt"},
                }
            ]
        )
    )
    store = SimpleVectorStore(str(tmp_path))

    results = store.query("docs", [1.0, 0.0], top_k=5)

    assert [score for _, score in results] == [pytest.approx(1.0)]


def test_a_stored_norm_gives_the_same_score_as_computing_it(tmp_path):
    store = SimpleVectorStore(str(tmp_path))
    store.add(
        name="docs",
        ids=["1", "2"],
        embeddings=[[3.0, 4.0], [0.0, 2.0]],
        documents=["a", "b"],
        metadatas=[{"source": "a.txt"}] * 2,
    )
    # The same collection without the stored norms.
    bare = SimpleVectorStore(str(tmp_path / "bare"))
    bare.collections["docs"] = [
        {k: v for k, v in chunk.items() if k != "norm"}
        for chunk in store.collections["docs"]
    ]

    with_norms = [s for _, s in store.query("docs", [1.0, 1.0], 5)]
    without = [s for _, s in bare.query("docs", [1.0, 1.0], 5)]

    assert with_norms == [pytest.approx(s) for s in without]


def test_a_passage_pointing_the_other_way_is_not_returned(tmp_path):
    # It used to come back like any other and go into the prompt under a
    # heading telling the model to answer from it.
    store = SimpleVectorStore(str(tmp_path))
    store.add(
        name="docs",
        ids=["on-topic", "orthogonal", "opposite"],
        embeddings=[[1.0, 0.0], [0.0, 1.0], [-1.0, 0.0]],
        documents=["on topic", "unrelated", "the opposite"],
        metadatas=[{"source": "a.txt"}] * 3,
    )

    returned = [item["document"] for item, _ in store.query("docs", [1.0, 0.0], top_k=5)]

    assert "the opposite" not in returned
    assert returned == ["on topic", "unrelated"]


def test_dropping_one_leaves_a_shorter_list(tmp_path):
    # A negative only reaches top_k when there are fewer good matches than
    # asked for, and then the answer is a shorter list, not a padded one.
    store = SimpleVectorStore(str(tmp_path))
    store.add(
        name="docs",
        ids=["1", "2"],
        embeddings=[[1.0, 0.0], [-1.0, 0.0]],
        documents=["best", "opposite"],
        metadatas=[{"source": "a.txt"}] * 2,
    )

    returned = [item["document"] for item, _ in store.query("docs", [1.0, 0.0], top_k=2)]

    assert returned == ["best"]


def test_collections_are_listed_in_a_stable_order(tmp_path):
    # The order used to be whatever the dict held: ingest order while the
    # process ran, directory order after a restart, so the same store
    # answered differently depending on how long it had been up.
    store = SimpleVectorStore(str(tmp_path))
    for name in ("zebra", "apple", "mango"):
        store.add(
            name=name,
            ids=["1"],
            embeddings=[[1.0]],
            documents=["x"],
            metadatas=[{"source": "a.txt"}],
        )

    listed = [c["name"] for c in store.list_collections()]
    after_restart = [c["name"] for c in SimpleVectorStore(str(tmp_path)).list_collections()]

    assert listed == ["apple", "mango", "zebra"]
    assert after_restart == listed


def test_a_skipped_collection_is_logged_with_its_level_and_logger(tmp_path, caplog):
    # These records say a collection would not load. With nothing configuring
    # logging they arrived through logging.lastResort as bare text, no level
    # and no logger name, and LOG_LEVEL could not quiet them.
    import logging

    (tmp_path / "broken.json").write_text("{not json")

    with caplog.at_level(logging.WARNING):
        SimpleVectorStore(str(tmp_path))

    records = [r for r in caplog.records if "broken.json" in r.getMessage()]
    assert records, caplog.text
    assert records[0].levelno == logging.WARNING
    assert records[0].name == "services.rag_service"


def test_loading_fills_in_a_missing_norm_once(tmp_path):
    # Without this the norm is recomputed for every chunk on every query, for
    # as long as nothing rewrites the collection.
    (tmp_path / "old.json").write_text(
        json.dumps(
            [
                {
                    "id": "1",
                    "embedding": [3.0, 4.0],
                    "document": "hello",
                    "metadata": {"source": "a.txt"},
                }
            ]
        )
    )

    store = SimpleVectorStore(str(tmp_path))

    assert store.collections["old"][0]["norm"] == pytest.approx(5.0)


def test_a_chunk_with_an_unusable_vector_does_not_break_loading(tmp_path):
    # It used to fail the query that touched it. Filling norms at load must
    # not turn that into a store that will not start.
    (tmp_path / "bad.json").write_text(
        json.dumps(
            [
                {"id": "1", "document": "no vector at all", "metadata": {}},
                {"id": "2", "embedding": ["not", "numbers"], "document": "x", "metadata": {}},
            ]
        )
    )

    store = SimpleVectorStore(str(tmp_path))

    assert len(store.collections["bad"]) == 2
    assert "norm" not in store.collections["bad"][0]


CHUNK = {"id": "1", "embedding": [1.0], "document": "hello", "metadata": {"source": "a.txt"}}


def test_a_complete_interrupted_save_is_recovered(tmp_path):
    # A collection saved for the first time has no file to rename over, so a
    # complete .json.tmp with no .json beside it is the only copy of an
    # ingest that reported success. Nothing read it, since loading globs
    # *.json, so it was lost.
    (tmp_path / "docs.json.tmp").write_text(json.dumps([CHUNK]))

    store = SimpleVectorStore(str(tmp_path))

    assert "docs" in store.collections
    assert (tmp_path / "docs.json").exists()
    assert list(tmp_path.glob("*.tmp")) == []


def test_a_superseded_temporary_file_is_removed(tmp_path):
    (tmp_path / "docs.json").write_text(json.dumps([CHUNK]))
    (tmp_path / "docs.json.tmp").write_text("half written")

    store = SimpleVectorStore(str(tmp_path))

    assert len(store.collections["docs"]) == 1
    assert list(tmp_path.glob("*.tmp")) == []


def test_an_incomplete_temporary_file_is_removed(tmp_path):
    (tmp_path / "docs.json.tmp").write_text('[{"id": "1", "embed')

    store = SimpleVectorStore(str(tmp_path))

    assert "docs" not in store.collections
    assert list(tmp_path.glob("*.tmp")) == []


def test_recovering_does_not_overwrite_a_written_collection(tmp_path):
    # The written file is the one a save finished on, so it wins.
    (tmp_path / "docs.json").write_text(json.dumps([CHUNK, CHUNK]))
    (tmp_path / "docs.json.tmp").write_text(json.dumps([CHUNK]))

    store = SimpleVectorStore(str(tmp_path))

    assert len(store.collections["docs"]) == 2


def truncated_collection(tmp_path, chunks=300):
    """A real collection whose file was cut short, as a crash mid-save leaves it."""
    whole = json.dumps(
        [{"id": str(i), "embedding": [1.0], "norm": 1.0, "document": f"chunk {i}",
          "metadata": {"source": "thesis.pdf"}} for i in range(chunks)]
    )
    cut = whole[: int(len(whole) * 0.8)]
    (tmp_path / "docs.json").write_text(cut)
    return cut


def test_a_collection_that_did_not_load_is_kept_not_saved_over(tmp_path):
    # It was skipped with a warning at startup and then written over by the
    # next ingest into the same name, so 300 chunks became one.
    cut = truncated_collection(tmp_path)
    store = SimpleVectorStore(str(tmp_path))
    assert "docs" not in store.collections

    store.add(
        name="docs",
        ids=["1"],
        embeddings=[[1.0]],
        documents=["a note"],
        metadatas=[{"source": "note.txt"}],
    )

    assert (tmp_path / "docs.json.unloaded").read_text() == cut
    assert json.loads((tmp_path / "docs.json").read_text())[0]["document"] == "a note"


def test_a_collection_of_the_wrong_shape_is_kept_too(tmp_path):
    (tmp_path / "docs.json").write_text(json.dumps({"not": "a list"}))
    store = SimpleVectorStore(str(tmp_path))

    store.add(
        name="docs",
        ids=["1"],
        embeddings=[[1.0]],
        documents=["a note"],
        metadatas=[{"source": "note.txt"}],
    )

    assert json.loads((tmp_path / "docs.json.unloaded").read_text()) == {"not": "a list"}


def test_a_second_unloadable_file_does_not_overwrite_the_first(tmp_path):
    truncated_collection(tmp_path)
    store = SimpleVectorStore(str(tmp_path))
    store.add(name="docs", ids=["1"], embeddings=[[1.0]], documents=["one"],
              metadatas=[{"source": "a.txt"}])

    # The same name goes bad a second time, after a restart.
    second = truncated_collection(tmp_path, chunks=40)
    store = SimpleVectorStore(str(tmp_path))
    store.add(name="docs", ids=["2"], embeddings=[[1.0]], documents=["two"],
              metadatas=[{"source": "b.txt"}])

    assert (tmp_path / "docs.json.unloaded.1").read_text() == second
    assert (tmp_path / "docs.json.unloaded").exists()


def test_a_kept_file_is_not_loaded_as_a_collection(tmp_path):
    truncated_collection(tmp_path)
    store = SimpleVectorStore(str(tmp_path))
    store.add(name="docs", ids=["1"], embeddings=[[1.0]], documents=["one"],
              metadatas=[{"source": "a.txt"}])

    reopened = SimpleVectorStore(str(tmp_path))

    assert list(reopened.collections) == ["docs"]
    assert len(reopened.collections["docs"]) == 1


def test_a_collection_that_did_not_load_can_be_deleted(tmp_path):
    # It was the one state with no way out: not listed, not loaded, and
    # delete answered "not found", so the file stayed and /health stayed
    # degraded until someone went into the store directory by hand.
    truncated_collection(tmp_path)
    store = SimpleVectorStore(str(tmp_path))
    assert store.unloaded() == {"docs"}

    assert store.delete_collection("docs") is True

    assert store.unloaded() == set()
    assert not (tmp_path / "docs.json").exists()


def test_deleting_a_collection_that_is_not_there_is_still_a_miss(tmp_path):
    store = SimpleVectorStore(str(tmp_path))

    assert store.delete_collection("docs") is False


def test_deleting_a_collection_that_did_not_load_keeps_nothing_behind(tmp_path):
    # The delete already removed the file, so a later save has nothing to set
    # aside and must not go looking for it.
    truncated_collection(tmp_path)
    store = SimpleVectorStore(str(tmp_path))
    store.collections["docs"] = []

    assert store.delete_collection("docs") is True

    store.add(name="docs", ids=["1"], embeddings=[[1.0]], documents=["one"],
              metadatas=[{"source": "a.txt"}])

    assert not (tmp_path / "docs.json.unloaded").exists()
    assert len(store.collections["docs"]) == 1


def test_a_kept_file_removed_under_the_store_is_not_chased(tmp_path):
    # Clearing the store directory by hand between the failed load and the
    # next ingest leaves nothing to set aside.
    truncated_collection(tmp_path)
    store = SimpleVectorStore(str(tmp_path))
    (tmp_path / "docs.json").unlink()

    store.add(name="docs", ids=["1"], embeddings=[[1.0]], documents=["one"],
              metadatas=[{"source": "a.txt"}])

    assert not (tmp_path / "docs.json.unloaded").exists()


def test_a_generator_of_embeddings_is_still_checked(tmp_path):
    # The check used to read the embeddings argument, which _rows has
    # already iterated, so a one-shot iterable read as empty and a vector of
    # the wrong length was stored without a word.
    store = SimpleVectorStore(str(tmp_path))
    store.add(name="docs", ids=["1"], embeddings=[[1.0, 0.0]], documents=["a"],
              metadatas=[{"source": "a.txt"}])

    with pytest.raises(EmbeddingMismatchError):
        store.add(
            name="docs",
            ids=["2"],
            embeddings=(v for v in [[1.0, 0.0, 0.0, 0.0]]),
            documents=["b"],
            metadatas=[{"source": "b.txt"}],
        )
    assert len(store.collections["docs"]) == 1


def stocked(tmp_path):
    """A store holding one collection of one chunk."""
    store = SimpleVectorStore(str(tmp_path))
    store.add(
        name="docs",
        ids=["1"],
        embeddings=[[1.0, 0.0]],
        documents=["the chunk that was written"],
        metadatas=[{"source": "a.txt"}],
    )
    return store


def refuse_to_write(monkeypatch):
    """A store directory that has gone read-only under a running process."""
    import services.rag_service as module

    def read_only(*args, **kwargs):
        raise OSError(30, "Read-only file system")

    monkeypatch.setattr(module.os, "replace", read_only)


def test_a_collection_is_left_as_it_was_when_its_save_fails(tmp_path, monkeypatch):
    # The caller is told the write failed, and the chunks used to stay in
    # memory anyway: listed, returned by every query, and gone at the next
    # restart.
    store = stocked(tmp_path)
    refuse_to_write(monkeypatch)

    with pytest.raises(OSError):
        store.add(
            name="docs",
            ids=["2"],
            embeddings=[[0.0, 1.0]],
            documents=["the chunk that was not"],
            metadatas=[{"source": "b.txt"}],
        )

    assert store.list_collections() == [
        {"name": "docs", "document_count": 1, "chunk_count": 1}
    ]
    assert len(store.query("docs", [0.0, 1.0], 5)) == 1


def test_a_new_collection_does_not_outlive_the_save_that_failed(tmp_path, monkeypatch):
    # Worse than the case above, because the two came apart in opposite
    # directions: with no collection to rename over, the complete .json.tmp
    # was recovered at the next startup, so the ingest that answered 500 was
    # there after a restart.
    store = stocked(tmp_path)
    refuse_to_write(monkeypatch)

    with pytest.raises(OSError):
        store.add(
            name="fresh",
            ids=["1"],
            embeddings=[[1.0, 1.0]],
            documents=["a brand new collection"],
            metadatas=[{"source": "c.txt"}],
        )

    assert "fresh" not in store.collections
    assert list(tmp_path.iterdir()) == [tmp_path / "docs.json"]
    assert SimpleVectorStore(str(tmp_path)).collections.keys() == {"docs"}


def test_a_collection_whose_file_will_not_go_stays_in_the_listing(tmp_path, monkeypatch):
    # The mirror image: dropped from memory first, a collection the unlink
    # could not remove was gone from the listing, reported as a failure, and
    # back again at the next restart.
    import pathlib

    store = stocked(tmp_path)

    def held_open(*args, **kwargs):
        raise PermissionError("the file is in use")

    monkeypatch.setattr(pathlib.Path, "unlink", held_open)

    with pytest.raises(PermissionError):
        store.delete_collection("docs")

    assert "docs" in store.collections
    assert (tmp_path / "docs.json").exists()


RUSSIAN = "Привет, это документ о поиске"


def test_a_collection_holding_more_than_ascii_loads(tmp_path):
    # Read as cp1252 on Windows, this file took the whole app down at
    # startup: the store is built while the module is imported, and a
    # UnicodeDecodeError is not one of the failures the loader catches.
    (tmp_path / "russian.json").write_bytes(
        json.dumps(
            [{"id": "1", "embedding": [1.0], "norm": 1.0, "document": RUSSIAN}],
            ensure_ascii=False,
        ).encode("utf-8")
    )

    store = SimpleVectorStore(str(tmp_path))

    assert store.collections["russian"][0]["document"] == RUSSIAN


def test_a_collection_that_is_not_utf8_costs_only_itself(tmp_path):
    # The promise the loader makes for a damaged file, kept for a file in
    # the wrong encoding too rather than ending the process.
    (tmp_path / "good.json").write_text(json.dumps([{"id": "1", "document": "hi"}]))
    (tmp_path / "latin1.json").write_bytes(
        json.dumps([{"id": "1", "document": "café"}], ensure_ascii=False).encode(
            "latin-1"
        )
    )

    store = SimpleVectorStore(str(tmp_path))

    assert "good" in store.collections
    assert store.unloaded() == {"latin1"}


def test_text_survives_a_trip_through_the_file(tmp_path):
    store = SimpleVectorStore(str(tmp_path))
    store.add(
        name="docs",
        ids=["1"],
        embeddings=[[1.0, 0.0]],
        documents=[RUSSIAN],
        metadatas=[{"source": "заметки.txt"}],
    )

    written = (tmp_path / "docs.json").read_bytes().decode("utf-8")
    reopened = SimpleVectorStore(str(tmp_path))

    assert RUSSIAN in written, "stored as characters, not as escapes"
    assert reopened.collections["docs"][0]["document"] == RUSSIAN
    assert reopened.collections["docs"][0]["metadata"]["source"] == "заметки.txt"


def test_a_file_that_did_not_load_stays_put_when_the_save_fails(tmp_path, monkeypatch):
    # Set aside before the write, a save that then failed took the file out
    # of the store and the name out of the unloaded report: /health read ok
    # for a collection still sitting there, under a name nothing mentions.
    cut = truncated_collection(tmp_path)
    store = SimpleVectorStore(str(tmp_path))
    assert store.unloaded() == {"docs"}
    refuse_to_write(monkeypatch)

    with pytest.raises(OSError):
        store.add(
            name="docs",
            ids=["1"],
            embeddings=[[1.0, 0.0]],
            documents=["a fresh chunk"],
            metadatas=[{"source": "a.txt"}],
        )

    assert store.unloaded() == {"docs"}
    assert (tmp_path / "docs.json").read_text(encoding="utf-8") == cut
    assert not (tmp_path / "docs.json.unloaded").exists()


def test_a_file_that_did_not_load_is_still_set_aside_by_a_save_that_works(tmp_path):
    cut = truncated_collection(tmp_path)
    store = SimpleVectorStore(str(tmp_path))

    store.add(
        name="docs",
        ids=["1"],
        embeddings=[[1.0, 0.0]],
        documents=["a fresh chunk"],
        metadatas=[{"source": "a.txt"}],
    )

    assert store.unloaded() == set()
    assert (tmp_path / "docs.json.unloaded").read_text(encoding="utf-8") == cut
    assert len(store.collections["docs"]) == 1
