import asyncio
import codecs
import contextlib
import hashlib
import json
import logging
import math
import os
import threading
import uuid
from pathlib import Path

from app.core.config import settings
from schemas.schemas import DocumentChunk
from services.ollama_service import ollama_service

logger = logging.getLogger(__name__)

# The one list of what can be ingested, and the one way to read an extension
# off a filename. The route used to keep its own copy of both, and they
# disagreed: a file named ".txt" passed the route's check and then failed the
# parser's, since rsplit("." ) finds "txt" where Path().suffix finds nothing.
SUPPORTED_EXTENSIONS = (".pdf", ".docx", ".txt", ".md")


def file_extension(filename: str) -> str:
    return Path(filename).suffix.lower()


def is_collection(loaded: object) -> bool:
    """Whether parsed JSON has the shape of a collection."""
    return isinstance(loaded, list) and all(isinstance(c, dict) for c in loaded)


def vector_norm(vector: list[float]) -> float:
    return math.sqrt(sum(x * x for x in vector))


def chunk_norm(chunk: dict) -> float:
    """A stored chunk's vector norm, computed if the chunk predates storing it.

    Collections live on disk, so the ones written before the norm was kept
    alongside the vector have none and are scored the way they always were.
    """
    norm = chunk.get("norm")
    return norm if norm is not None else vector_norm(chunk["embedding"])


def chunk_metadata(chunk: dict) -> dict:
    """A stored chunk's metadata, as a dict whatever the file holds.

    A collection on disk can hold a chunk whose metadata is explicitly null,
    which is valid JSON and loads fine. chunk.get("metadata", {}) returns that
    null rather than the default, so reading .get("source") off it raised.
    """
    metadata = chunk.get("metadata")
    return metadata if isinstance(metadata, dict) else {}


def chunk_source(chunk: dict) -> str | None:
    """The file a stored chunk came from, or None if it does not say."""
    return chunk_metadata(chunk).get("source")


def chunk_dimension(chunks: list[dict]) -> int | None:
    """The vector length these chunks were embedded at, if any says."""
    return next((len(c["embedding"]) for c in chunks if c.get("embedding")), None)


class CollectionNotFoundError(LookupError):
    """Raised for a collection name nothing has ever been ingested into."""


class EmbeddingMismatchError(ValueError):
    """Raised when a collection and the current embedding model disagree."""


class DocumentTooLargeError(ValueError):
    """Raised for a document that comes apart into more chunks than allowed."""


# ── Simple vector store (pure Python, no deps) ───────────────────────────────

class SimpleVectorStore:
    """In-memory vector store with cosine similarity. Persists to JSON."""

    def __init__(self, persist_dir: str):
        self.persist_dir = Path(persist_dir)
        try:
            self.persist_dir.mkdir(parents=True, exist_ok=True)
        except OSError as e:
            # The store is built while the module is imported, so this stops
            # the app before it serves anything. The bare OSError named
            # neither the setting nor what was wrong with it, which is the
            # trap CORS_ORIGINS used to set.
            raise RuntimeError(
                f"CHROMA_PERSIST_DIR ({self.persist_dir}) cannot be used as the "
                f"store directory: {e}"
            ) from e
        self.collections: dict = {}
        # Names whose file is on disk but did not load. Saving one would
        # destroy it, so _save puts it aside first.
        self._unloaded: set[str] = set()
        # Writes run off the event loop thread, so they are serialized here.
        # Readers need no lock: a write publishes by rebinding the collection,
        # so a query holds whichever list it picked up.
        self._lock = threading.Lock()
        self._resolve_interrupted_saves()
        self._load_all()

    def _collection_path(self, name: str) -> Path:
        return self.persist_dir / f"{name}.json"

    def _resolve_interrupted_saves(self):
        """Deal with what a save that did not finish left behind.

        _save writes beside the collection and renames, so a process that
        dies in between leaves <name>.json.tmp. Loading globs *.json, so
        nothing read or removed them and they stayed in the store directory
        for good. One kind was worse than clutter: a collection being saved
        for the first time has no file to rename over yet, so a complete
        .json.tmp with no .json beside it is the only copy of an ingest that
        otherwise reported success and then vanished.
        """
        for tmp in sorted(self.persist_dir.glob("*.json.tmp")):
            target = tmp.with_suffix("")
            if target.exists():
                tmp.unlink(missing_ok=True)
                logger.warning(
                    "Removed %s, left by an interrupted save; %s is already written",
                    tmp.name, target.name,
                )
                continue

            try:
                with open(tmp, encoding="utf-8") as fp:
                    loaded = json.load(fp)
            except (json.JSONDecodeError, UnicodeDecodeError, OSError):
                loaded = None

            if is_collection(loaded):
                os.replace(tmp, target)
                logger.warning(
                    "Recovered %s from an interrupted save: it held all of %s",
                    tmp.name, target.name,
                )
            else:
                tmp.unlink(missing_ok=True)
                logger.warning("Removed %s, an incomplete save", tmp.name)

    def _load_all(self):
        for f in self.persist_dir.glob("*.json"):
            try:
                # Not the encoding the machine happens to default to: these
                # files are the store's own, and a collection holding
                # anything but ASCII was read as cp1252 on Windows. The text
                # came back as mojibake where that mapping happened to work
                # and took the app down with a UnicodeDecodeError where it
                # did not, which is not a failure the handler below knew
                # about: json.JSONDecodeError and UnicodeDecodeError are
                # siblings, both ValueError, neither one the other.
                with open(f, encoding="utf-8") as fp:
                    loaded = json.load(fp)
            except (json.JSONDecodeError, UnicodeDecodeError, OSError) as e:
                # The store is built at import time, so raising here stops the
                # whole app from starting. One damaged collection should cost
                # that collection, not the service.
                logger.warning("Skipping unreadable collection %s: %s", f.name, e)
                self._unloaded.add(f.stem)
                continue

            # Parsing was the only check, so a file holding valid JSON of the
            # wrong shape loaded happily and then broke whatever touched it:
            # listing the collections raised AttributeError on a string or a
            # null where a chunk was expected, and answered 500.
            if not is_collection(loaded):
                logger.warning(
                    "Skipping collection %s: expected a list of chunks", f.name
                )
                self._unloaded.add(f.stem)
                continue

            # Chunks written before the norm was kept with the vector have
            # none, and it is then recomputed for each of them on every
            # query: 0.227s a query on a 3000-chunk collection, for as long
            # as nothing rewrites it. Filled in once here instead, and the
            # next save puts it on disk.
            for chunk in loaded:
                if chunk.get("norm") is None:
                    # A chunk with no vector, or one that is not numbers, used
                    # to fail the query that touched it. Startup is not the
                    # place to move that to, so it keeps no norm and fails
                    # where it always did.
                    with contextlib.suppress(KeyError, TypeError):
                        chunk["norm"] = vector_norm(chunk["embedding"])

            self.collections[f.stem] = loaded

    def _set_aside(self, name: str):
        """Keep a file that did not load, rather than saving over it."""
        path = self._collection_path(name)
        if not path.exists():
            self._unloaded.discard(name)
            return
        kept = path.with_suffix(".json.unloaded")
        n = 1
        while kept.exists():
            kept = path.with_suffix(f".json.unloaded.{n}")
            n += 1
        os.replace(path, kept)
        # Only once the file has actually moved. Discarded first, a rename
        # that failed left the name out of the report while its file sat
        # there unread.
        self._unloaded.discard(name)
        logger.warning(
            "%s did not load at startup, so it has been kept as %s rather than "
            "written over", path.name, kept.name,
        )

    def _publish(self, name: str, chunks: list[dict]) -> None:
        """Swap a collection for a new list, or leave it exactly as it was.

        The caller is told when the write fails, so the chunks cannot stay
        queryable: they answered every query until the next restart and then
        were not there any more.
        """
        previous = self.collections.get(name)
        self.collections[name] = chunks
        try:
            self._save(name)
        except Exception:
            if previous is None:
                self.collections.pop(name, None)
            else:
                self.collections[name] = previous
            raise

    def _save(self, name: str):
        # Write beside the target and rename, so an interrupted save leaves the
        # previous collection intact rather than a half-written file. os.replace
        # is atomic on both POSIX and Windows.
        path = self._collection_path(name)
        tmp = path.with_suffix(".json.tmp")
        # Serialized in full before the file is touched. json.dump writes to the
        # file in many small pieces, which measured 2.4x slower on a 24 MB
        # collection, and a value it cannot serialize left a partial .tmp file.
        #
        # Written as the characters themselves rather than \uXXXX escapes, now
        # that the encoding is not left to the machine: a collection of Hindi
        # measured 4.01 MB escaped against 3.58 MB as text, and the string
        # held in memory while the file is written 4.01 M characters against
        # 3.29 M.
        payload = json.dumps(self.collections[name], ensure_ascii=False)
        try:
            with open(tmp, "w", encoding="utf-8") as fp:
                fp.write(payload)
            # Moved out of the way only once there is something to put in its
            # place. Set aside first, a write that then failed took the file
            # out of the store and the name out of the unloaded report, so
            # /health read ok for a collection still sitting there under
            # another name.
            if name in self._unloaded:
                self._set_aside(name)
            os.replace(tmp, path)
        except OSError:
            # A complete .json.tmp with no collection beside it is recovered
            # at the next startup, so a save that failed, and said so, came
            # back as a collection. Suppressed in turn: the first failure is
            # the one to report.
            with contextlib.suppress(OSError):
                tmp.unlink(missing_ok=True)
            raise

    def unloaded(self) -> set[str]:
        """Collections whose file is on disk but could not be read."""
        return set(self._unloaded)

    def is_writable(self) -> bool:
        """Whether the directory the collections live in can still be written.

        A volume that goes away, or permissions that change, under a running
        process showed up only as a 500 on the next upload. os.access is the
        cheap part and is honest about permissions on Linux, where the
        container runs; on Windows it reports a read-only directory as
        writable, so the condition that actually catches a lost volume is the
        directory being gone.
        """
        return self.persist_dir.is_dir() and os.access(self.persist_dir, os.W_OK)

    @staticmethod
    def _rows(ids, embeddings, documents, metadatas) -> list[dict]:
        # strict, so a short embeddings list raises instead of zip quietly
        # truncating and storing fewer chunks than the document produced.
        # Built before anything is stored, so a mismatch leaves the collection
        # as it was instead of half updated.
        #
        # The norm is kept with the vector because it never changes once the
        # vector is written, and recomputing it for every chunk on every query
        # was a third of the scoring time.
        return [
            {"id": id_, "embedding": emb, "norm": vector_norm(emb), "document": doc,
             "metadata": meta}
            for id_, emb, doc, meta in zip(ids, embeddings, documents, metadatas, strict=True)
        ]

    @staticmethod
    def _without_source(col: list[dict], source: str) -> list[dict]:
        return [c for c in col if chunk_source(c) != source]

    @staticmethod
    def _one_model_per_collection(kept: list[dict], rows: list[dict]) -> None:
        # Both read from stored chunks rather than the embeddings argument,
        # which _rows has already iterated.
        stored, arriving = chunk_dimension(kept), chunk_dimension(rows)
        if stored is not None and arriving is not None and stored != arriving:
            raise EmbeddingMismatchError(
                f"the collection holds vectors of length {stored} and these are "
                f"{arriving} long; the embedding model changed. Re-ingest the "
                "collection under the new model, or set OLLAMA_EMBED_MODEL back."
            )

    def add(self, name: str, ids, embeddings, documents, metadatas):
        rows = self._rows(ids, embeddings, documents, metadatas)
        with self._lock:
            kept = self.collections.get(name, [])
            self._one_model_per_collection(kept, rows)
            self._publish(name, kept + rows)

    def remove_source(self, name: str, source: str) -> int:
        """Drop every chunk that came from one source file. Returns how many."""
        with self._lock:
            col = self.collections.get(name)
            if not col:
                return 0
            kept = self._without_source(col, source)
            removed = len(col) - len(kept)
            if removed:
                self._publish(name, kept)
            return removed

    def replace_source(self, name: str, source: str, ids, embeddings, documents, metadatas):
        """Swap one source file's chunks for a new set, in a single save.

        Removing and then adding wrote the whole collection to disk twice per
        re-ingest, and between the two writes the old chunks were gone while
        the new ones were not stored yet.
        """
        rows = self._rows(ids, embeddings, documents, metadatas)
        with self._lock:
            # Checked against what survives the removal, so re-ingesting the
            # only file in a collection is free to change model.
            kept = self._without_source(self.collections.get(name, []), source)
            self._one_model_per_collection(kept, rows)
            self._publish(name, kept + rows)

    def _cosine_similarity(
        self, a: list[float], b: list[float], norm_a: float, norm_b: float
    ) -> float:
        # Vectors of different lengths mean the collection was built with a
        # different embedding model. zip would compare the shared prefix and
        # return a plausible-looking but meaningless score.
        if len(a) != len(b):
            raise EmbeddingMismatchError(
                f"embedding length {len(b)} does not match the query's {len(a)}; "
                "the collection was built with a different embedding model"
            )
        if norm_a == 0 or norm_b == 0:
            return 0.0
        return sum(x * y for x, y in zip(a, b, strict=True)) / (norm_a * norm_b)

    def query(self, name: str, query_embedding: list[float], top_k: int):
        col = self.collections.get(name, [])
        if not col:
            return []
        # The query vector is the same for every chunk, so its norm is computed
        # once here rather than per chunk inside the scoring loop.
        norm_query = vector_norm(query_embedding)
        scored = [
            (
                item,
                self._cosine_similarity(
                    query_embedding, item["embedding"], norm_query, chunk_norm(item)
                ),
            )
            for item in col
        ]
        scored.sort(key=lambda x: x[1], reverse=True)
        # A negative score means the passage points the opposite way to the
        # query. Those were returned like any other and went into the prompt
        # under a heading telling the model to answer from them, which is
        # worse than handing it nothing. Orthogonal passages stay: they carry
        # no signal but they do not actively mislead.
        return [pair for pair in scored[:top_k] if pair[1] >= 0]

    def list_collections(self):
        # document_count used to be len(items), which is the chunk count. One
        # uploaded file reported as 22 documents, so both are named now.
        #
        # Sorted, because the order was whatever the dict held: the order
        # things were ingested in while the process ran, and whatever the
        # directory listing gave after a restart. The same store answered in
        # a different order depending on how long it had been up.
        return [
            {
                "name": name,
                "document_count": len({chunk_source(c) for c in items}),
                "chunk_count": len(items),
            }
            for name, items in sorted(self.collections.items(), key=lambda kv: kv[0])
        ]

    def delete_collection(self, name: str) -> bool:
        with self._lock:
            # One whose file did not load is not in self.collections, so this
            # answered "not found" and left /health at degraded for good.
            if name not in self.collections and name not in self._unloaded:
                return False
            path = self._collection_path(name)
            # The files go first. Dropped from memory and then failing to
            # unlink, a collection was gone from the listing, reported as a
            # failure to whoever asked, and back again at the next restart.
            path.unlink(missing_ok=True)
            # A save interrupted part way leaves one of these beside the
            # collection. Nothing loads it, since _load_all globs *.json, so
            # it would have sat in the store directory for good.
            path.with_suffix(".json.tmp").unlink(missing_ok=True)
            self.collections.pop(name, None)
            self._unloaded.discard(name)
            return True


# ── Text helpers ─────────────────────────────────────────────────────────────

# Most meaningful boundary first: paragraph, then sentence, then line.
SEPARATORS = ("\n\n", ".\n", ". ", "\n")


def _split_point(text: str, start: int, window_end: int, chunk_size: int) -> int:
    """Where a chunk starting at `start` should end.

    A separator is only taken if it leaves at least half a chunk behind. The
    search used to accept the first separator type found anywhere in the
    window, so a paragraph break ten characters in beat a sentence break four
    hundred characters later. A document of short headings came apart into
    fragments too small to retrieve anything from, each still costing its own
    embedding call.
    """
    for sep in SEPARATORS:
        idx = text.rfind(sep, start, window_end)
        if idx != -1 and (idx + len(sep)) - start >= chunk_size // 2:
            return idx + len(sep)
    return window_end


def split_text(text: str, chunk_size: int = 500, overlap: int = 50) -> list[str]:
    chunks, start = [], 0
    while start < len(text):
        end = start + chunk_size
        if end < len(text):
            end = _split_point(text, start, end, chunk_size)
        chunk = text[start:end].strip()
        if chunk:
            chunks.append(chunk)
        # The window already reached the end of the text, so there is no next
        # chunk for this one to overlap into. Stepping back by `overlap`
        # anyway left `start` short of the end, so the loop ran once more and
        # emitted a chunk made of nothing but the tail of the one just added:
        # its own embedding call, its own stored vector, and a retrieval hit
        # competing with the chunk it is a copy of. It happened whenever the
        # last window had between chunk_size - overlap and chunk_size
        # characters left to cover, which with the defaults is 50 lengths in
        # every 450: a 451 character document came apart into 451 characters
        # and one more chunk holding a single letter.
        if end >= len(text):
            break
        # A separator close to the window start makes `end` small, so stepping
        # back by `overlap` would move `start` backwards (even negative) and skip
        # the text in between. Only overlap when it still moves forward.
        start = end - overlap if end - overlap > start else end
    return chunks


def parse_pdf(file_bytes: bytes) -> str:
    import io

    from pypdf import PdfReader
    reader = PdfReader(io.BytesIO(file_bytes))
    return "\n\n".join(p.extract_text() or "" for p in reader.pages)


def _docx_cell_text(cell) -> str:
    """A cell's text, including any table nested inside it.

    cell.text covers only the cell's own paragraphs, so a table within a
    table went the same way whole tables used to. The nested one is
    flattened into this cell rather than kept as its own grid: the content
    is what retrieval needs, and the shape does not survive chunking anyway.
    """
    parts = [p.text.strip() for p in cell.paragraphs if p.text.strip()]
    for nested in cell.tables:
        parts.extend(_docx_cell_text(c) for row in nested.rows for c in row.cells)
    return " ".join(part for part in parts if part)


def parse_docx(file_bytes: bytes) -> str:
    """Read a .docx, tables included, in the order the document lays them out.

    doc.paragraphs yields only top level body paragraphs, never the ones
    inside table cells, so every table was dropped without a word: the
    figures in a report, the fields of a form. Walking the body elements
    keeps tables where they belong relative to the surrounding text.
    """
    import io

    from docx import Document
    from docx.oxml.ns import qn
    from docx.table import Table
    from docx.text.paragraph import Paragraph

    doc = Document(io.BytesIO(file_bytes))
    blocks = []
    for child in doc.element.body.iterchildren():
        if child.tag == qn("w:p"):
            text = Paragraph(child, doc).text.strip()
            if text:
                blocks.append(text)
        elif child.tag == qn("w:tbl"):
            # Tab separated, so a cell stays on the line of its own row.
            rows = [
                "\t".join(_docx_cell_text(cell) for cell in row.cells)
                for row in Table(child, doc).rows
            ]
            kept = [row for row in rows if row.strip()]
            if kept:
                blocks.append("\n".join(kept))
    return "\n\n".join(blocks)


# UTF-32's marks start with UTF-16's, so they have to be tested first.
BYTE_ORDER_MARKS = (
    (codecs.BOM_UTF8, "utf-8-sig"),
    (codecs.BOM_UTF32_LE, "utf-32"),
    (codecs.BOM_UTF32_BE, "utf-32"),
    (codecs.BOM_UTF16_LE, "utf-16"),
    (codecs.BOM_UTF16_BE, "utf-16"),
)


def parse_txt(file_bytes: bytes) -> str:
    """Decode a text file, honouring a byte order mark if it carries one.

    Editors on Windows write .txt and .md with a mark routinely. Decoding
    everything as utf-8 left it in the text as U+FEFF, opening the first
    chunk and going into its embedding, and a utf-16 file came out as
    replacement characters: a document of noise, ingested with nothing
    raised to say so.
    """
    for bom, encoding in BYTE_ORDER_MARKS:
        if file_bytes.startswith(bom):
            text = file_bytes.decode(encoding, errors="replace")
            break
    else:
        text = file_bytes.decode("utf-8", errors="replace")

    # The same noise from the other side: a .doc, a PDF or an image renamed
    # .txt, or a utf-16 file saved without a mark, all decode to something
    # holding NUL, which a text file does not. Those were chunked, embedded
    # and stored, and the upload answered 200.
    if "\x00" in text:
        raise ValueError(
            "it holds a NUL character, which text does not. A renamed .doc, "
            "PDF or image keeps its own extension to be read as one."
        )
    return text


def parse_file(filename: str, file_bytes: bytes) -> str:
    ext = file_extension(filename)
    if ext not in SUPPORTED_EXTENSIONS:
        raise ValueError(
            f"Unsupported file type for '{filename}'. "
            f"Supported: {', '.join(SUPPORTED_EXTENSIONS)}"
        )

    parser = {".pdf": parse_pdf, ".docx": parse_docx}.get(ext, parse_txt)
    try:
        text = parser(file_bytes)
    except Exception as e:
        # A file the reader cannot open is a bad upload, not a server fault.
        # Raised as ValueError so the route answers 422 rather than 500.
        raise ValueError(f"Could not read '{filename}': {e}") from e

    # Windows editors write .txt and .md with CRLF, and a PDF reader hands
    # back CR of its own. Every separator the splitter prefers is then never
    # found, a paragraph break being \r\n\r\n rather than \n\n, so the
    # whole order collapses to breaking at any line end: a page of headings
    # came apart mid-section. The carriage returns also went into the
    # embedding and into the context the model was given.
    text = text.replace("\r\n", "\n").replace("\r", "\n")

    # The caller used to be told only "Could not extract text from document.",
    # which names neither the file nor the reason. A PDF of scanned pages is
    # the common case and reads as perfectly valid to whoever uploaded it.
    if not text.strip():
        hint = (
            " A PDF holding only page images, which is what a scan produces,"
            " has to go through OCR before it can be indexed."
            if ext == ".pdf"
            else ""
        )
        raise ValueError(f"No text could be read from '{filename}'.{hint}")
    return text


def read_and_chunk(
    filename: str, file_bytes: bytes, chunk_size: int, overlap: int
) -> list[str]:
    """Turn an uploaded document into chunks. Pure CPU, no awaiting.

    Kept together so the two of them cost one hop off the event loop rather
    than two. Splitting is the cheap half: against a 101 KB document it
    measured 14ms to parsing's 1585ms.
    """
    return split_text(parse_file(filename, file_bytes), chunk_size, overlap)


# ── RAG Service ───────────────────────────────────────────────────────────────

def sanitize_collection_name(name: str) -> str:
    """Collection names become file names, so keep them to safe characters.

    Applied on every path into the store. Sanitizing only on ingest meant a
    collection stored as "my_docs" could never be queried or deleted by the
    "my docs" the caller originally sent.

    Surrounding whitespace is dropped first, before anything else reads the
    name. Folded instead, " docs " became a collection called "_docs_", so
    an upload carrying a stray trailing space and a later query for "docs"
    missed each other.
    """
    name = name.strip()
    safe = "".join(c if c.isalnum() or c in "-_" else "_" for c in name)
    if len(safe) <= 63:
        return safe or "default"
    # Truncating alone mapped every name sharing a 63-character prefix onto the
    # same collection, so two long names silently pooled their chunks and a
    # query against either returned both. The digest comes from the name the
    # caller sent, so the mapping stays the same across runs.
    return f"{safe[:54]}-{hashlib.sha256(name.encode()).hexdigest()[:8]}"


class RAGService:
    def __init__(self):
        self.store = SimpleVectorStore(settings.chroma_persist_dir)

    async def ingest_document(self, filename, file_bytes, collection_name) -> tuple[str, int]:
        collection_name = sanitize_collection_name(collection_name)
        # parse_file owns the empty case now, since it knows the file name and
        # what kind of file it is, and can say which.
        #
        # Off the loop for the same reason the store write below is. Reading a
        # document is pure CPU and it is the expensive half of an ingest: a
        # 101 KB docx of paragraphs and tables measured 1585ms, and it grows
        # faster than the file does, 41 KB taking 116ms. All of that ran on
        # the loop thread, so every other request waited it out, a chat
        # mid-stream included, against an upload limit of 25 MB.
        chunks = await asyncio.to_thread(
            read_and_chunk,
            filename,
            file_bytes,
            settings.chunk_size,
            settings.chunk_overlap,
        )
        # Checked before embedding, so a document that cannot be stored costs
        # no model calls. max_upload_mb bounds the bytes that arrive and not
        # much else: the vectors for every chunk, the rows built from them and
        # the whole collection serialized as one string are all held at once,
        # which measured 885 MB for 9.5 MB of text. The 25 MB default worked
        # out at about 2.3 GB, so the process was killed rather than told.
        if len(chunks) > settings.max_chunks_per_document:
            raise DocumentTooLargeError(
                f"'{filename}' comes apart into {len(chunks)} chunks, over the "
                f"limit of {settings.max_chunks_per_document}. Raise CHUNK_SIZE "
                "to make fewer of them, split the document, or raise "
                "MAX_CHUNKS_PER_DOCUMENT if there is memory for it."
            )
        embeddings = await ollama_service.embed_batch(chunks)
        # Re-uploading a file replaces its chunks. Appending them left the old
        # copy in place, so retrieval returned the same passage twice and spent
        # the context window saying it.
        # Writing the collection is seconds of work on a large one, all of it
        # serializing and writing a file, so it runs off the event loop instead
        # of stalling every other request for the duration.
        await asyncio.to_thread(
            self.store.replace_source,
            name=collection_name,
            source=filename,
            ids=[str(uuid.uuid4()) for _ in chunks],
            embeddings=embeddings,
            documents=chunks,
            metadatas=[{"source": filename, "chunk_index": i} for i in range(len(chunks))],
        )
        return collection_name, len(chunks)

    async def query(self, query_text, collection_name, top_k=5) -> list[DocumentChunk]:
        collection_name = sanitize_collection_name(collection_name)
        # A name that was never ingested into used to return no results, which
        # the caller could not tell apart from a collection that simply had
        # nothing to match. Checked before embedding, so a typo costs no call.
        if collection_name not in self.store.collections:
            raise CollectionNotFoundError(f"Collection '{collection_name}' not found.")
        query_emb = await ollama_service.embed(query_text)
        # Scoring walks the whole collection in pure Python: 119ms for 3,000
        # chunks of 768 numbers and 1.76s for 30,000. On the loop thread that
        # froze every other request, which is what parsing and saving were
        # moved off it for.
        results = await asyncio.to_thread(
            self.store.query, collection_name, query_emb, top_k
        )
        return [
            DocumentChunk(
                id=item["id"],
                content=item["document"],
                # Through the same guard the rest of the reads use. Handed
                # straight over, a chunk stored with a null metadata failed
                # DocumentChunk's own validation, and the 500 that came back
                # carried pydantic's "Input should be a valid dictionary" as
                # the detail: a message about this code's types, reported to
                # whoever sent a perfectly good query.
                metadata=chunk_metadata(item),
                score=round(score, 4),
            )
            for item, score in results
        ]

    async def build_context(
        self, query_text, collection_name, top_k=5
    ) -> tuple[str, list[DocumentChunk]]:
        chunks = await self.query(query_text, collection_name, top_k)
        if not chunks:
            return "", []
        parts = [f"[Source {i+1}: {c.metadata.get('source','unknown')}]\n{c.content}"
                 for i, c in enumerate(chunks)]
        return "\n\n---\n\n".join(parts), chunks

    def list_collections(self):
        return self.store.list_collections()

    def store_status(self) -> tuple[str, bool, list[str]]:
        """Where the collections live, whether it is writable, what did not load."""
        return (
            str(self.store.persist_dir),
            self.store.is_writable(),
            sorted(self.store.unloaded()),
        )

    async def delete_collection(self, name):
        # Takes the same lock the writes do, so on the loop thread it would
        # stall every other request until a save in progress finished.
        return await asyncio.to_thread(
            self.store.delete_collection, sanitize_collection_name(name)
        )


rag_service = RAGService()
