"""Text cleaning and overlapping word/sentence-aware chunking module.

Prepares raw extracted pages for retrieval and question answering by fixing
PDF artifacts (line-break hyphenation, standalone page numbers, irregular
whitespace) and splitting text into overlapping chunks with metadata.
"""

from __future__ import annotations

import logging
import re
from collections import Counter
from dataclasses import asdict, dataclass
from typing import Sequence

from src.config import DEFAULT_CONFIG
from src.loader import DocumentPage

logger = logging.getLogger(__name__)

# Patterns matching common standalone header/footer noise lines.
_PAGE_NUMBER_LINE_RE = re.compile(
    r"^\s*(?:page\s*\d+(?:\s*(?:of|/)\s*\d+)?|[-–—]?\s*\d+\s*[-–—]?|\d+\s*/\s*\d+)\s*$",
    re.IGNORECASE,
)
_DECORATIVE_RULE_RE = re.compile(r"^\s*[-_=*~•·]{3,}\s*$")
_HYPHEN_LINEBREAK_RE = re.compile(r"([A-Za-z])-\s*\n\s*([A-Za-z])")
_WHITESPACE_RE = re.compile(r"\s+")
_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9\"'(\[])")


@dataclass
class TextChunk:
    """A single overlapping text chunk ready for indexing and QA reading.

    Attributes:
        chunk_id: Unique identifier formatted as '<filename>::p<page>::c<index>'.
        text: Cleaned chunk text.
        source_file: Name of the original PDF or TXT file.
        page: 1-based page number for PDFs, or None for TXT files.
    """

    chunk_id: str
    text: str
    source_file: str
    page: int | None = None

    def to_dict(self) -> dict[str, str | int | None]:
        """Serialize the chunk to a plain dictionary."""
        return asdict(self)


def clean_text(text: str) -> str:
    """Normalize extracted text by fixing hyphenation, noise lines, and spacing.

    Args:
        text: Raw extracted text from a document page.

    Returns:
        Cleaned single-spaced string.
    """
    if not text:
        return ""

    # Normalize line endings across Windows/Unix/old Mac files.
    normalized = text.replace("\r\n", "\n").replace("\r", "\n")

    # Rejoin words split by a hyphen across a line break (e.g., "multi-\npage").
    normalized = _HYPHEN_LINEBREAK_RE.sub(r"\1\2", normalized)

    # Filter out standalone page-number lines and decorative horizontal rules.
    cleaned_lines: list[str] = []
    for line in normalized.split("\n"):
        stripped = line.strip()
        if not stripped:
            continue
        if _PAGE_NUMBER_LINE_RE.match(stripped) or _DECORATIVE_RULE_RE.match(stripped):
            continue
        cleaned_lines.append(stripped)

    # Collapse all remaining runs of whitespace/newlines into single spaces.
    return _WHITESPACE_RE.sub(" ", " ".join(cleaned_lines)).strip()


def _strip_repeated_headers_footers(pages: Sequence[DocumentPage]) -> list[DocumentPage]:
    """Remove identical short first/last lines repeated across 3+ PDF pages.

    This handles running headers/footers (e.g., 'Chapter 3: Neural Networks')
    within the same multi-page PDF without touching unique body sentences.
    """
    pages_by_file: dict[str, list[DocumentPage]] = {}
    for page in pages:
        pages_by_file.setdefault(page.filename, []).append(page)

    filtered_pages: list[DocumentPage] = []
    for filename, file_pages in pages_by_file.items():
        if len(file_pages) < 3:
            filtered_pages.extend(file_pages)
            continue

        edge_counts: Counter[str] = Counter()
        split_lines_per_page: list[list[str]] = []
        for page in file_pages:
            lines = [ln.strip() for ln in page.text.splitlines() if ln.strip()]
            split_lines_per_page.append(lines)
            if lines:
                edge_counts[lines[0]] += 1
            if len(lines) > 1:
                edge_counts[lines[-1]] += 1

        # A short line appearing on more than half the pages at top/bottom is noise.
        threshold = max(3, len(file_pages) // 2 + 1)
        noise_lines = {
            line
            for line, count in edge_counts.items()
            if count >= threshold and len(line.split()) <= 12
        }

        if noise_lines:
            logger.debug(
                "Detected %d repeated header/footer line(s) in '%s'.",
                len(noise_lines),
                filename,
            )

        for page, lines in zip(file_pages, split_lines_per_page):
            kept = [
                ln
                for idx, ln in enumerate(lines)
                if not ((idx == 0 or idx == len(lines) - 1) and ln in noise_lines)
            ]
            filtered_pages.append(
                DocumentPage(text="\n".join(kept), filename=page.filename, page=page.page)
            )

    return filtered_pages


def split_words_with_overlap(
    text: str,
    chunk_size: int = DEFAULT_CONFIG.chunk_size,
    overlap: int = DEFAULT_CONFIG.chunk_overlap,
) -> list[str]:
    """Split text into overlapping word-based segments.

    Args:
        text: Cleaned input text.
        chunk_size: Maximum number of words per chunk.
        overlap: Number of overlapping words carried into the next chunk.

    Returns:
        List of chunk strings.

    Raises:
        ValueError: If chunk_size <= 0 or overlap is outside [0, chunk_size).
    """
    if chunk_size <= 0:
        raise ValueError(f"chunk_size must be positive, got {chunk_size}.")
    if overlap < 0 or overlap >= chunk_size:
        raise ValueError(
            f"overlap must satisfy 0 <= overlap < chunk_size ({chunk_size}), got {overlap}."
        )

    words = text.split()
    if not words:
        return []

    if len(words) <= chunk_size:
        return [" ".join(words)]

    chunks: list[str] = []
    step = chunk_size - overlap
    for start in range(0, len(words), step):
        end = start + chunk_size
        chunks.append(" ".join(words[start:end]))
        # Stop once we reach the end so we don't emit a redundant subset chunk.
        if end >= len(words):
            break

    return chunks


def split_sentences_with_overlap(
    text: str,
    chunk_size: int = DEFAULT_CONFIG.chunk_size,
    overlap: int = DEFAULT_CONFIG.chunk_overlap,
) -> list[str]:
    """Group complete sentences into overlapping chunks up to `chunk_size` words.

    Avoids cutting sentences in half whenever possible. If an individual
    sentence (or unpunctuated block) exceeds `chunk_size`, falls back to
    `split_words_with_overlap` on that segment.
    """
    if chunk_size <= 0:
        raise ValueError(f"chunk_size must be positive, got {chunk_size}.")
    if overlap < 0 or overlap >= chunk_size:
        raise ValueError(
            f"overlap must satisfy 0 <= overlap < chunk_size ({chunk_size}), got {overlap}."
        )

    stripped = text.strip()
    if not stripped:
        return []

    raw_sentences = [s.strip() for s in _SENTENCE_SPLIT_RE.split(stripped) if s.strip()]
    if len(raw_sentences) <= 1 and len(stripped.split()) > chunk_size:
        return split_words_with_overlap(stripped, chunk_size=chunk_size, overlap=overlap)

    # Pre-split any oversized sentence so every unit fits within chunk_size.
    units: list[str] = []
    for sent in raw_sentences:
        if len(sent.split()) > chunk_size:
            units.extend(
                split_words_with_overlap(sent, chunk_size=chunk_size, overlap=overlap)
            )
        else:
            units.append(sent)

    chunks: list[str] = []
    current_units: list[str] = []
    current_words = 0

    for unit in units:
        unit_words = len(unit.split())
        if current_units and current_words + unit_words > chunk_size:
            chunks.append(" ".join(current_units))

            # Carry trailing sentences up to `overlap` words into the next chunk.
            overlap_units: list[str] = []
            overlap_words = 0
            for prev_unit in reversed(current_units):
                pw = len(prev_unit.split())
                if overlap_words + pw > overlap and overlap_units:
                    break
                if overlap_words + pw <= overlap:
                    overlap_units.insert(0, prev_unit)
                    overlap_words += pw
                else:
                    break

            current_units = overlap_units
            current_words = overlap_words

        current_units.append(unit)
        current_words += unit_words

    if current_units:
        chunks.append(" ".join(current_units))

    return chunks


def chunk_documents(
    pages: Sequence[DocumentPage],
    chunk_size: int = DEFAULT_CONFIG.chunk_size,
    overlap: int = DEFAULT_CONFIG.chunk_overlap,
    min_chunk_words: int = DEFAULT_CONFIG.min_chunk_words,
    sentence_aware: bool = DEFAULT_CONFIG.sentence_aware_chunking,
) -> list[TextChunk]:
    """Clean and chunk a sequence of DocumentPage objects.

    Args:
        pages: Extracted document pages from loader.py.
        chunk_size: Target word count per chunk (default: 200).
        overlap: Word overlap between adjacent chunks (default: 50).
        min_chunk_words: Minimum words required to keep a standalone trailing chunk.
        sentence_aware: Prefer sentence-boundary splits over mid-sentence word cuts.

    Returns:
        List of TextChunk objects with source_file, page, and chunk_id metadata.
    """
    if not pages:
        return []

    denoised_pages = _strip_repeated_headers_footers(pages)
    all_chunks: list[TextChunk] = []

    splitter = split_sentences_with_overlap if sentence_aware else split_words_with_overlap

    for doc_page in denoised_pages:
        cleaned = clean_text(doc_page.text)
        if not cleaned:
            continue

        word_chunks = splitter(cleaned, chunk_size=chunk_size, overlap=overlap)
        page_label = doc_page.page if doc_page.page is not None else 0

        for idx, chunk_text in enumerate(word_chunks):
            # Drop ultra-tiny trailing fragments only when an earlier chunk already exists.
            if idx > 0 and len(chunk_text.split()) < min_chunk_words:
                continue

            chunk_id = f"{doc_page.filename}::p{page_label}::c{idx}"
            all_chunks.append(
                TextChunk(
                    chunk_id=chunk_id,
                    text=chunk_text,
                    source_file=doc_page.filename,
                    page=doc_page.page,
                )
            )

    logger.info(
        "Created %d chunk(s) from %d page(s) (chunk_size=%d, overlap=%d, sentence_aware=%s).",
        len(all_chunks),
        len(pages),
        chunk_size,
        overlap,
        sentence_aware,
    )
    return all_chunks
