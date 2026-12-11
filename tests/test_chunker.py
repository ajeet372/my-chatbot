"""Unit tests for src/chunker.py."""

from __future__ import annotations

import pytest

from src.chunker import (
    chunk_documents,
    clean_text,
    split_sentences_with_overlap,
    split_words_with_overlap,
)
from src.loader import DocumentPage


def test_clean_text_fixes_hyphenation_and_whitespace() -> None:
    raw = "This is a multi-\npage docu-\nment with   irregular\t\tspacing.\nPage 2 of 10\n- 2 -\n"
    cleaned = clean_text(raw)
    assert cleaned == "This is a multipage document with irregular spacing."


def test_split_words_with_overlap_counts_and_overlap() -> None:
    words = [f"w{i}" for i in range(450)]
    text = " ".join(words)
    chunks = split_words_with_overlap(text, chunk_size=200, overlap=50)

    # Window 1: 0..199 (200 words), Window 2: 150..349 (200 words), Window 3: 300..449 (150 words)
    assert len(chunks) == 3
    c0_words = chunks[0].split()
    c1_words = chunks[1].split()
    c2_words = chunks[2].split()

    assert len(c0_words) == 200
    assert len(c1_words) == 200
    assert len(c2_words) == 150
    assert c0_words[-50:] == c1_words[:50]
    assert c1_words[-50:] == c2_words[:50]


def test_split_words_exact_boundary_no_redundant_chunk() -> None:
    text = " ".join(f"w{i}" for i in range(200))
    chunks = split_words_with_overlap(text, chunk_size=200, overlap=50)
    assert len(chunks) == 1


def test_split_words_invalid_args_raise() -> None:
    with pytest.raises(ValueError):
        split_words_with_overlap("hello world", chunk_size=0, overlap=0)
    with pytest.raises(ValueError):
        split_words_with_overlap("hello world", chunk_size=50, overlap=50)
    with pytest.raises(ValueError):
        split_words_with_overlap("hello world", chunk_size=50, overlap=-1)


def test_chunk_documents_preserves_metadata_and_strips_repeated_headers() -> None:
    pages = [
        DocumentPage(
            text="CS301 Lecture Notes\n" + " ".join(f"alpha{i}" for i in range(220)) + "\nConfidential",
            filename="lecture.pdf",
            page=1,
        ),
        DocumentPage(
            text="CS301 Lecture Notes\n" + " ".join(f"beta{i}" for i in range(100)) + "\nConfidential",
            filename="lecture.pdf",
            page=2,
        ),
        DocumentPage(
            text="CS301 Lecture Notes\n" + " ".join(f"gamma{i}" for i in range(80)) + "\nConfidential",
            filename="lecture.pdf",
            page=3,
        ),
    ]

    chunks = chunk_documents(pages, chunk_size=200, overlap=50)
    assert len(chunks) == 4  # 2 chunks from page 1, 1 from page 2, 1 from page 3
    assert chunks[0].source_file == "lecture.pdf"
    assert chunks[0].page == 1
    assert chunks[0].chunk_id == "lecture.pdf::p1::c0"
    assert chunks[1].chunk_id == "lecture.pdf::p1::c1"
    assert chunks[2].page == 2
    assert "CS301 Lecture Notes" not in chunks[0].text
    assert "Confidential" not in chunks[0].text


def test_split_sentences_with_overlap_keeps_sentences_intact() -> None:
    text = (
        "First sentence explains transformers clearly. "
        "Second sentence describes self attention layers. "
        "Third sentence covers DistilBERT compression on CPUs. "
        "Fourth sentence summarizes SQuAD evaluation."
    )
    chunks = split_sentences_with_overlap(text, chunk_size=14, overlap=7)
    assert len(chunks) >= 2
    for chunk in chunks:
        # Every sentence-aware chunk should end at a complete sentence boundary.
        assert chunk.endswith(".")
