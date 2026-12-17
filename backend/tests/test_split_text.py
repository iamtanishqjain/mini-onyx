import pytest

from services.rag_service import split_text


def test_no_text_is_dropped_when_a_separator_sits_near_the_window_start():
    # "Hi. " puts a separator at index 2 and nothing after it, so the first
    # window ends at 4. Stepping back by the overlap used to move `start` to
    # -46, and the negative slice skipped everything in between.
    text = "Hi. " + "x" * 1000

    chunks = split_text(text, chunk_size=500, overlap=50)

    # Chunks overlap by design, so the count can exceed 1000 but must never
    # fall short of it. Before the fix only 650 of the 1000 survived.
    assert "".join(chunks).count("x") >= 1000


def test_chunks_cover_the_whole_document():
    text = "Sentence one. Sentence two. " * 60

    chunks = split_text(text, chunk_size=500, overlap=50)

    assert sum(len(c) for c in chunks) >= len(text.strip())


def test_text_without_separators_is_split_by_size():
    text = "y" * 1200

    chunks = split_text(text, chunk_size=500, overlap=50)

    assert len(chunks) > 1
    assert "".join(chunks).count("y") >= 1200


def test_short_text_returns_one_chunk():
    assert split_text("just a short note", chunk_size=500) == ["just a short note"]


def test_empty_text_returns_no_chunks():
    assert split_text("", chunk_size=500) == []


def test_a_paragraph_break_near_the_window_start_does_not_win():
    # The search took the first separator type it found anywhere in the
    # window, so the "\n\n" after a short heading beat the sentence breaks
    # hundreds of characters later and left a fragment behind.
    doc = "## Heading\n\n" + "Body sentence with content. " * 25

    chunks = split_text(doc, chunk_size=500, overlap=50)

    assert min(len(c) for c in chunks) > 60, [len(c) for c in chunks]


def test_a_document_of_headings_is_not_shattered():
    doc = "".join("## Heading\n\n" + "Body sentence with content. " * 25 + "\n\n" for _ in range(6))

    chunks = split_text(doc, chunk_size=500, overlap=50)

    # 18 before, against a floor of len(doc)//500 == 8.
    assert len(chunks) <= 13, f"{len(chunks)} chunks for {len(doc)} characters"
    assert not [c for c in chunks if len(c) < 60]


def test_a_sentence_boundary_is_still_preferred_over_a_hard_cut():
    doc = "word " * 60 + "End of sentence. " + "more words here " * 40

    chunks = split_text(doc, chunk_size=500, overlap=50)

    assert chunks[0].endswith("End of sentence.")


def test_text_with_no_usable_separator_is_cut_at_the_window():
    # One separator right at the start and nothing else: a hard cut keeps the
    # chunk usable rather than emitting three characters.
    doc = "Hi\n" + "z" * 1200

    chunks = split_text(doc, chunk_size=500, overlap=50)

    assert max(len(c) for c in chunks) >= 400


def test_a_byte_order_mark_does_not_enter_the_text():
    # Windows editors write .txt and .md with one routinely, and it used to
    # open the first chunk and go into its embedding.
    from services.rag_service import parse_txt

    note = "Hello world. A note about retrieval."

    assert parse_txt(note.encode("utf-8-sig")) == note


def test_a_utf16_file_is_not_ingested_as_noise():
    from services.rag_service import parse_txt

    note = "Hello world. A note about retrieval."

    assert parse_txt(note.encode("utf-16")) == note


def test_utf32_is_not_mistaken_for_utf16():
    # Its mark starts with UTF-16 LE's two bytes, so order matters.
    from services.rag_service import parse_txt

    note = "Hello world."

    assert parse_txt(note.encode("utf-32")) == note


def test_undecodable_bytes_still_do_not_raise():
    from services.rag_service import parse_txt

    assert parse_txt(b"\xff\xfe\x00 plain-ish") is not None


def test_a_window_of_only_whitespace_produces_no_chunk():
    # A long run of blank space puts a whole window inside it. Those windows
    # strip to nothing and must not become empty chunks, each of which would
    # still cost an embedding call.
    text = "abc" + " " * 40 + "xyz"

    chunks = split_text(text, chunk_size=10, overlap=0)

    assert chunks == ["abc", "xyz"]
    assert "" not in chunks


def prose(length):
    """Distinct words, so a repeated chunk is visible as one."""
    return "".join(f"w{i:04d} " for i in range(length // 6 + 2))[:length]


def test_the_last_window_does_not_repeat_itself():
    # The window already covered the rest of the text, but start still
    # stepped back by the overlap, landed short of the end and went round
    # once more. The chunk that came out was nothing but the tail of the one
    # before it, costing its own embedding call and its own stored vector.
    chunks = split_text(prose(480), chunk_size=500, overlap=50)

    assert len(chunks) == 1


def test_a_document_one_character_over_the_step_is_one_chunk():
    # 451 came apart into the whole document and a second chunk holding a
    # single letter.
    chunks = split_text(prose(451), chunk_size=500, overlap=50)

    assert len(chunks) == 1


@pytest.mark.parametrize("length", range(445, 510))
def test_no_chunk_is_wholly_inside_the_one_before_it(length):
    # It was not one awkward length: every length from chunk_size - overlap
    # to chunk_size did it, which recurs every 450 characters.
    chunks = split_text(prose(length), chunk_size=500, overlap=50)

    assert all(chunks[i] not in chunks[i - 1] for i in range(1, len(chunks)))


@pytest.mark.parametrize("length", [449, 451, 480, 500, 700, 901, 950, 1400])
def test_every_word_survives_the_split(length):
    # The fix stops a loop early, so the guard against it stopping too early.
    text = prose(length)

    chunks = split_text(text, chunk_size=500, overlap=50)

    assert [w for w in text.split() if not any(w in c for c in chunks)] == []


HEADINGS = (
    "Pricing\nStarter tier is ten pounds a month\nTeam tier is forty pounds a month\n"
    "\n"
    "Support hours\nWeekdays nine to five, UK time\nWeekends by arrangement only\n"
)


def test_a_crlf_document_is_chunked_like_the_same_one_in_lf():
    # Every separator but the bare newline was never found in a CRLF file,
    # a paragraph break being \r\n\r\n, so the priority order collapsed to
    # breaking at any line end and a page of headings came apart
    # mid-section.
    from services.rag_service import parse_file, split_text

    lf = split_text(parse_file("notes.txt", HEADINGS.encode()), 90, 10)
    crlf = split_text(
        parse_file("notes.txt", HEADINGS.replace("\n", "\r\n").encode()), 90, 10
    )

    assert crlf == lf


def test_a_carriage_return_does_not_reach_the_text():
    # It went into the embedding and into the context handed to the model.
    from services.rag_service import parse_file

    text = parse_file("notes.txt", b"A line\r\nAnother line\rAnd an old Mac one")

    assert "\r" not in text
    assert text == "A line\nAnother line\nAnd an old Mac one"
