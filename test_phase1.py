"""Phase 1 smoke-test script for document loading and chunking.

Creates a sample multi-page PDF in data/raw/ if not present, loads all PDF/TXT
documents in data/raw/, chunks them with the configured window/overlap, and
prints a concise summary of extracted pages and generated chunks.

Usage (from qa-system/):
    python test_phase1.py
"""

from __future__ import annotations

from src.chunker import chunk_documents
from src.config import DEFAULT_CONFIG, setup_logging
from src.loader import load_directory


def _build_sample_pdf(pages_text: list[str]) -> bytes:
    """Create a minimal valid multi-page PDF without extra third-party libs."""
    objects: list[bytes] = [b"1 0 obj\n<< /Type /Catalog /Pages 2 0 R >>\nendobj\n"]
    font_obj_id = 3 + len(pages_text) * 2
    kids = " ".join(f"{3 + i * 2} 0 R" for i in range(len(pages_text)))
    objects.append(
        f"2 0 obj\n<< /Type /Pages /Kids [{kids}] /Count {len(pages_text)} >>\nendobj\n".encode(
            "ascii"
        )
    )

    for idx, text in enumerate(pages_text):
        page_id = 3 + idx * 2
        content_id = page_id + 1
        escaped = text.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")
        stream = f"BT /F1 12 Tf 72 720 Td ({escaped}) Tj ET\n".encode("latin-1")
        objects.append(
            (
                f"{page_id} 0 obj\n<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] "
                f"/Resources << /Font << /F1 {font_obj_id} 0 R >> >> "
                f"/Contents {content_id} 0 R >>\nendobj\n"
            ).encode("ascii")
        )
        objects.append(
            f"{content_id} 0 obj\n<< /Length {len(stream)} >>\nstream\n".encode("ascii")
            + stream
            + b"endstream\nendobj\n"
        )

    objects.append(
        (
            f"{font_obj_id} 0 obj\n"
            f"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>\nendobj\n"
        ).encode("ascii")
    )

    body = bytearray(b"%PDF-1.4\n")
    offsets: list[int] = []
    for obj in objects:
        offsets.append(len(body))
        body.extend(obj)

    xref_pos = len(body)
    body.extend(f"xref\n0 {len(objects) + 1}\n0000000000 65535 f \n".encode("ascii"))
    for offset in offsets:
        body.extend(f"{offset:010d} 00000 n \n".encode("ascii"))
    body.extend(
        (
            f"trailer\n<< /Size {len(objects) + 1} /Root 1 0 R >>\n"
            f"startxref\n{xref_pos}\n%%EOF\n"
        ).encode("ascii")
    )
    return bytes(body)


def ensure_sample_pdf() -> None:
    """Create a sample 2-page PDF in data/raw/ if none exists yet."""
    sample_pdf_path = DEFAULT_CONFIG.raw_data_dir / "sample_qa_overview.pdf"
    if sample_pdf_path.exists():
        return

    pdf_bytes = _build_sample_pdf(
        [
            (
                "Automatic Question Answering Overview. "
                "A Retriever-Reader pipeline separates search from answer extraction. "
                "First the retriever selects top candidate passages from uploaded PDF and TXT files."
            ),
            (
                "Page two describes the neural reader. "
                "Fine-tuned DistilBERT predicts start and end token probabilities to extract an answer span "
                "along with a softmax confidence score."
            ),
        ]
    )
    sample_pdf_path.write_bytes(pdf_bytes)


def main() -> None:
    logger = setup_logging()
    ensure_sample_pdf()

    pages = load_directory(DEFAULT_CONFIG.raw_data_dir)
    chunks = chunk_documents(
        pages,
        chunk_size=DEFAULT_CONFIG.chunk_size,
        overlap=DEFAULT_CONFIG.chunk_overlap,
    )

    logger.info("=== Phase 1 Verification Summary ===")
    logger.info("Total non-empty pages loaded : %d", len(pages))
    logger.info("Total chunks created         : %d", len(chunks))

    for chunk in chunks:
        word_count = len(chunk.text.split())
        preview = chunk.text[:110] + ("..." if len(chunk.text) > 110 else "")
        logger.info(
            "[%s] file=%s page=%s words=%d | %s",
            chunk.chunk_id,
            chunk.source_file,
            chunk.page,
            word_count,
            preview,
        )


if __name__ == "__main__":
    main()
