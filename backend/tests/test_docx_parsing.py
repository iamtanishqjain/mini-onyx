import io

import pytest
from docx import Document

from services.rag_service import parse_docx


def build(fill):
    doc = Document()
    fill(doc)
    buf = io.BytesIO()
    doc.save(buf)
    return buf.getvalue()


def test_table_text_is_extracted():
    # doc.paragraphs skips cells, so every table was dropped: the figures in
    # a report, the fields of a form, with a successful ingest reported.
    def fill(doc):
        doc.add_paragraph("Introduction paragraph.")
        table = doc.add_table(rows=2, cols=2)
        table.cell(0, 0).text = "Revenue"
        table.cell(0, 1).text = "4.2 million"
        table.cell(1, 0).text = "Headcount"
        table.cell(1, 1).text = "37 people"
        doc.add_paragraph("Closing paragraph.")

    text = parse_docx(build(fill))

    assert "4.2 million" in text
    assert "37 people" in text


def test_a_table_stays_in_document_order():
    def fill(doc):
        doc.add_paragraph("Before the table.")
        doc.add_table(rows=1, cols=1).cell(0, 0).text = "In the table."
        doc.add_paragraph("After the table.")

    text = parse_docx(build(fill))

    assert text.index("Before") < text.index("In the table") < text.index("After")


def test_a_row_stays_on_one_line():
    def fill(doc):
        table = doc.add_table(rows=1, cols=3)
        for i, value in enumerate(["alpha", "beta", "gamma"]):
            table.cell(0, i).text = value

    lines = parse_docx(build(fill)).splitlines()

    assert any(line.count("\t") == 2 and "alpha" in line for line in lines)


def test_a_document_that_is_only_a_table_is_not_empty():
    # It used to extract to nothing, which ingest rejects as unreadable.
    def fill(doc):
        doc.add_table(rows=1, cols=1).cell(0, 0).text = "The only content."

    assert "The only content." in parse_docx(build(fill))


def test_empty_cells_do_not_add_blank_lines():
    def fill(doc):
        doc.add_paragraph("Text.")
        doc.add_table(rows=2, cols=1)

    assert parse_docx(build(fill)).strip() == "Text."


@pytest.mark.parametrize("filename", ["notes.docx"])
def test_a_table_only_document_ingests_through_parse_file(filename):
    from services.rag_service import parse_file

    def fill(doc):
        doc.add_table(rows=1, cols=2).cell(0, 0).text = "Quarterly figure"

    assert "Quarterly figure" in parse_file(filename, build(fill))


def test_a_table_nested_in_a_cell_is_not_dropped():
    # cell.text covers only the cell's own paragraphs, so a table inside a
    # table went the same way whole tables used to.
    def fill(doc):
        outer = doc.add_table(rows=1, cols=1)
        cell = outer.cell(0, 0)
        cell.text = "Outer cell text."
        inner = cell.add_table(rows=1, cols=2)
        inner.cell(0, 0).text = "Nested label"
        inner.cell(0, 1).text = "Nested value"

    text = parse_docx(build(fill))

    assert "Outer cell text." in text
    assert "Nested label" in text
    assert "Nested value" in text


def test_an_empty_paragraph_adds_nothing():
    # Word documents are full of blank paragraphs used as spacing.
    def fill(doc):
        doc.add_paragraph("First.")
        doc.add_paragraph("")
        doc.add_paragraph("   ")
        doc.add_paragraph("Second.")

    assert parse_docx(build(fill)) == "First.\n\nSecond."
