"""Unit tests for src/loader.py."""

from __future__ import annotations

from io import BytesIO
from pathlib import Path

import pytest

from src.loader import load_directory, load_document, load_pdf, load_txt


def build_minimal_pdf(pages_text: list[str]) -> bytes:
    """Construct a valid minimal multi-page PDF byte stream for testing."""
    objects: list[bytes] = []

    # Object 1: Catalog, Object 2: Pages (populated after page ids are known)
    objects.append(b"1 0 obj\n<< /Type /Catalog /Pages 2 0 R >>\nendobj\n")
    page_obj_ids: list[int] = []
    font_obj_id = 3 + len(pages_text) * 2
    for idx in range(len(pages_text)):
        page_obj_ids.append(3 + idx * 2)

    kids_str = " ".join(f"{pid} 0 R" for pid in page_obj_ids)
    objects.append(
        f"2 0 obj\n<< /Type /Pages /Kids [{kids_str}] /Count {len(pages_text)} >>\nendobj\n".encode(
            "ascii"
        )
    )

    for idx, text in enumerate(pages_text):
        page_id = 3 + idx * 2
        content_id = page_id + 1
        escaped = text.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")
        stream_data = (
            f"BT /F1 12 Tf 72 720 Td ({escaped}) Tj ET\n" if text.strip() else ""
        ).encode("latin-1")

        page_obj = (
            f"{page_id} 0 obj\n"
            f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] "
            f"/Resources << /Font << /F1 {font_obj_id} 0 R >> >> "
            f"/Contents {content_id} 0 R >>\nendobj\n"
        ).encode("ascii")
        content_obj = (
            f"{content_id} 0 obj\n<< /Length {len(stream_data)} >>\nstream\n".encode("ascii")
            + stream_data
            + b"endstream\nendobj\n"
        )
        objects.append(page_obj)
        objects.append(content_obj)

    font_obj = (
        f"{font_obj_id} 0 obj\n"
        f"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>\nendobj\n"
    ).encode("ascii")
    objects.append(font_obj)

    header = b"%PDF-1.4\n"
    offsets: list[int] = []
    body = bytearray(header)
    for obj in objects:
        offsets.append(len(body))
        body.extend(obj)

    xref_pos = len(body)
    body.extend(f"xref\n0 {len(objects) + 1}\n".encode("ascii"))
    body.extend(b"0000000000 65535 f \n")
    for offset in offsets:
        body.extend(f"{offset:010d} 00000 n \n".encode("ascii"))

    body.extend(
        (
            f"trailer\n<< /Size {len(objects) + 1} /Root 1 0 R >>\n"
            f"startxref\n{xref_pos}\n%%EOF\n"
        ).encode("ascii")
    )
    return bytes(body)


def test_load_txt_with_cp1252_fallback(tmp_path: Path) -> None:
    sample = tmp_path / "legacy.txt"
    # 0x93 / 0x94 are smart quotes in cp1252, invalid in strict UTF-8.
    sample.write_bytes(b"\x93Smart quotes\x94 in legacy encoding.")

    pages = load_txt(sample)
    assert len(pages) == 1
    assert pages[0].filename == "legacy.txt"
    assert pages[0].page is None
    assert "Smart quotes" in pages[0].text


def test_load_txt_empty_returns_empty_list(tmp_path: Path) -> None:
    empty = tmp_path / "empty.txt"
    empty.write_text("   \n\t ", encoding="utf-8")
    assert load_txt(empty) == []


def test_load_pdf_multipage_and_skips_empty_pages(tmp_path: Path) -> None:
    pdf_bytes = build_minimal_pdf(
        [
            "Page one introduces extractive question answering.",
            "",
            "Page three explains retriever and reader scoring.",
        ]
    )
    pdf_path = tmp_path / "sample.pdf"
    pdf_path.write_bytes(pdf_bytes)

    pages = load_pdf(pdf_path)
    assert len(pages) == 2
    assert pages[0].page == 1
    assert "extractive question answering" in pages[0].text
    assert pages[1].page == 3
    assert "retriever and reader" in pages[1].text


def test_load_pdf_from_stream() -> None:
    pdf_bytes = build_minimal_pdf(["Streamed PDF content works cleanly."])
    stream = BytesIO(pdf_bytes)
    pages = load_document(stream, filename="uploaded_doc.pdf")
    assert len(pages) == 1
    assert pages[0].filename == "uploaded_doc.pdf"
    assert pages[0].page == 1


def test_load_document_errors(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        load_document(tmp_path / "missing.txt")

    unsupported = tmp_path / "notes.docx"
    unsupported.write_text("hello", encoding="utf-8")
    with pytest.raises(ValueError):
        load_document(unsupported)


def test_load_directory(tmp_path: Path) -> None:
    (tmp_path / "a.txt").write_text("Alpha document text.", encoding="utf-8")
    (tmp_path / "b.pdf").write_bytes(build_minimal_pdf(["Beta PDF text."]))
    (tmp_path / "ignored.csv").write_text("col1,col2", encoding="utf-8")

    pages = load_directory(tmp_path)
    filenames = {p.filename for p in pages}
    assert filenames == {"a.txt", "b.pdf"}
