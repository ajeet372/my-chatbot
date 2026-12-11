"""Document loader module for extracting text from PDF and TXT files.

Supports single files, directories, and in-memory binary streams (used by the
Streamlit web UI). Handles multi-page PDFs, embedded PDF tables, optional OCR
fallback for scanned pages (when pytesseract is available), empty pages, and
encoding fallbacks while attaching file and page metadata.
"""

from __future__ import annotations

import logging
from dataclasses import asdict, dataclass
from io import BytesIO
from pathlib import Path
from typing import Any, BinaryIO, Iterable, Sequence

import pdfplumber

from src.config import DEFAULT_CONFIG

logger = logging.getLogger(__name__)

# Common encodings tried in order when decoding plain text files.
TEXT_ENCODINGS: tuple[str, ...] = ("utf-8", "utf-8-sig", "cp1252", "latin-1")


@dataclass
class DocumentPage:
    """Represents extracted text from a single page (or a full TXT file).

    Attributes:
        text: Extracted raw text content.
        filename: Original name of the source file (e.g., 'notes.pdf').
        page: 1-based page number for PDFs, or None for single-stream TXT files.
    """

    text: str
    filename: str
    page: int | None = None

    def to_dict(self) -> dict[str, str | int | None]:
        """Serialize the document page to a plain dictionary."""
        return asdict(self)


def _decode_bytes(raw_bytes: bytes, filename: str) -> str:
    """Decode raw bytes to string using a safe fallback chain of encodings."""
    for encoding in TEXT_ENCODINGS:
        try:
            text = raw_bytes.decode(encoding)
            if encoding != "utf-8":
                logger.info("Decoded '%s' using fallback encoding '%s'.", filename, encoding)
            return text
        except UnicodeDecodeError:
            continue

    # Last-resort decode so malformed bytes never crash the pipeline.
    logger.warning(
        "All standard encodings failed for '%s'; decoding with replacement characters.",
        filename,
    )
    return raw_bytes.decode("utf-8", errors="replace")


def _format_extracted_tables(tables: Sequence[Sequence[Sequence[str | None]]]) -> str:
    """Format pdfplumber extracted tables into readable text lines."""
    formatted_blocks: list[str] = []
    for table in tables:
        row_lines: list[str] = []
        for row in table:
            cells = [" ".join((cell or "").split()) for cell in row]
            if any(cells):
                row_lines.append(" | ".join(cells))
        if row_lines:
            formatted_blocks.append("\n".join(row_lines))
    return "\n\n".join(formatted_blocks)


def _try_ocr_page(page: Any, display_name: str, page_idx: int) -> str:
    """Attempt optional OCR using pytesseract when a PDF page has no text layer."""
    try:
        import pytesseract
    except ImportError:
        return ""

    try:
        pil_image = page.to_image(resolution=200).original
        ocr_text = pytesseract.image_to_string(pil_image) or ""
        if ocr_text.strip():
            logger.info(
                "Extracted text via OCR from scanned page %d of '%s'.",
                page_idx,
                display_name,
            )
        return ocr_text.strip()
    except Exception as exc:  # noqa: BLE001 - Tesseract binary may be missing
        logger.debug(
            "OCR fallback unavailable/failed for '%s' page %d: %s",
            display_name,
            page_idx,
            exc,
        )
        return ""


def load_txt(source: Path | str | BinaryIO, filename: str | None = None) -> list[DocumentPage]:
    """Load and decode a plain-text (.txt) file or stream.

    Args:
        source: Path to a .txt file or an open binary file-like object.
        filename: Display filename to store in metadata (required for streams).

    Returns:
        A single-element list containing a DocumentPage, or an empty list if empty.
    """
    if isinstance(source, (str, Path)):
        path = Path(source)
        display_name = filename or path.name
        raw_bytes = path.read_bytes()
    else:
        display_name = filename or getattr(source, "name", "uploaded.txt")
        source.seek(0)
        raw_bytes = source.read()

    if not raw_bytes:
        logger.warning("TXT file '%s' is empty.", display_name)
        return []

    text = _decode_bytes(raw_bytes, display_name).strip()
    if not text:
        logger.warning("TXT file '%s' contains only whitespace.", display_name)
        return []

    logger.info("Loaded TXT '%s' (%d characters).", display_name, len(text))
    return [DocumentPage(text=text, filename=display_name, page=None)]


def load_pdf(
    source: Path | str | BinaryIO,
    filename: str | None = None,
    extract_tables: bool = True,
    enable_ocr_fallback: bool = True,
) -> list[DocumentPage]:
    """Extract text (and optional tables / OCR) page-by-page from a PDF.

    Empty pages (e.g., blank or image-only scanned pages without OCR) are skipped
    with a warning rather than raising an exception.

    Args:
        source: Path to a .pdf file or an open binary file-like object.
        filename: Display filename to store in metadata (required for streams).
        extract_tables: Append formatted table rows extracted via pdfplumber.
        enable_ocr_fallback: Try pytesseract OCR on pages with empty text layers.

    Returns:
        List of DocumentPage objects, one per non-empty page.
    """
    if isinstance(source, (str, Path)):
        path = Path(source)
        display_name = filename or path.name
        pdf_input: Path | BinaryIO = path
    else:
        display_name = filename or getattr(source, "name", "uploaded.pdf")
        source.seek(0)
        # Copy into BytesIO so pdfplumber can seek safely on Streamlit UploadedFile objects.
        pdf_input = BytesIO(source.read())

    pages: list[DocumentPage] = []
    try:
        with pdfplumber.open(pdf_input) as pdf:
            total_pages = len(pdf.pages)
            if total_pages == 0:
                logger.warning("PDF '%s' has 0 pages.", display_name)
                return []

            for page_idx, page in enumerate(pdf.pages, start=1):
                try:
                    extracted = page.extract_text() or ""
                except Exception as exc:  # noqa: BLE001 - pdfminer can raise varied parse errors
                    logger.warning(
                        "Failed to extract text from '%s' page %d: %s",
                        display_name,
                        page_idx,
                        exc,
                    )
                    continue

                cleaned = extracted.strip()

                if extract_tables:
                    try:
                        tables = page.extract_tables() or []
                        table_text = _format_extracted_tables(tables)
                        if table_text and table_text not in cleaned:
                            cleaned = f"{cleaned}\n{table_text}".strip() if cleaned else table_text
                    except Exception as exc:  # noqa: BLE001
                        logger.debug(
                            "Table extraction skipped on '%s' page %d: %s",
                            display_name,
                            page_idx,
                            exc,
                        )

                if not cleaned and enable_ocr_fallback:
                    cleaned = _try_ocr_page(page, display_name, page_idx)

                if not cleaned:
                    logger.debug(
                        "Skipping empty/scanned page %d in '%s'.",
                        page_idx,
                        display_name,
                    )
                    continue

                pages.append(
                    DocumentPage(text=cleaned, filename=display_name, page=page_idx)
                )

        if not pages:
            logger.warning(
                "No extractable text found in PDF '%s' (%d pages). "
                "It may be a scanned/image-only PDF.",
                display_name,
                total_pages,
            )
        else:
            logger.info(
                "Loaded PDF '%s': extracted %d/%d non-empty pages.",
                display_name,
                len(pages),
                total_pages,
            )
    except Exception as exc:  # noqa: BLE001
        logger.error("Could not open PDF '%s': %s", display_name, exc)
        raise ValueError(f"Unable to read PDF '{display_name}': {exc}") from exc

    return pages


def load_document(
    source: Path | str | BinaryIO, filename: str | None = None
) -> list[DocumentPage]:
    """Load a single PDF or TXT document based on its file extension.

    Args:
        source: File path or binary stream.
        filename: Optional filename override (used to detect extension for streams).

    Returns:
        List of DocumentPage objects extracted from the document.

    Raises:
        FileNotFoundError: If a path does not exist.
        ValueError: If the file extension is unsupported or the file is unreadable.
    """
    if isinstance(source, (str, Path)):
        path = Path(source)
        if not path.exists():
            raise FileNotFoundError(f"Document not found: {path}")
        resolved_name = filename or path.name
        ext = path.suffix.lower()
    else:
        resolved_name = filename or getattr(source, "name", "")
        ext = Path(resolved_name).suffix.lower()

    if ext == ".pdf":
        return load_pdf(source, filename=resolved_name)
    if ext == ".txt":
        return load_txt(source, filename=resolved_name)

    raise ValueError(
        f"Unsupported file type '{ext}' for '{resolved_name}'. "
        f"Supported types: {', '.join(DEFAULT_CONFIG.supported_extensions)}"
    )


def load_directory(
    directory: Path | str,
    extensions: Sequence[str] = DEFAULT_CONFIG.supported_extensions,
) -> list[DocumentPage]:
    """Recursively load all supported documents from a directory.

    Args:
        directory: Directory path containing PDF/TXT documents.
        extensions: Allowed lowercase file extensions.

    Returns:
        Combined list of DocumentPage objects sorted by filename.
    """
    dir_path = Path(directory)
    if not dir_path.exists() or not dir_path.is_dir():
        raise FileNotFoundError(f"Directory not found: {dir_path}")

    allowed = {ext.lower() for ext in extensions}
    files: Iterable[Path] = sorted(
        p for p in dir_path.rglob("*") if p.is_file() and p.suffix.lower() in allowed
    )

    all_pages: list[DocumentPage] = []
    for file_path in files:
        try:
            all_pages.extend(load_document(file_path))
        except ValueError as exc:
            logger.warning("Skipping '%s': %s", file_path.name, exc)

    logger.info("Loaded %d total page(s) from '%s'.", len(all_pages), dir_path)
    return all_pages
