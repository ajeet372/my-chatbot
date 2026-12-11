"""Phase 2 verification & comparison script for all three retrievers.

Loads documents from data/raw/, chunks them, fits TF-IDF, BM25, and Dense
(all-MiniLM-L6-v2 on CPU) retrievers, and prints a side-by-side comparison on
lexical and semantic test questions.

Usage (from qa-system/):
    python test_phase2.py
"""

from __future__ import annotations

import time

from src.chunker import chunk_documents
from src.config import DEFAULT_CONFIG, setup_logging
from src.loader import load_directory
from src.retriever import BM25Retriever, DenseRetriever, TFIDFRetriever


SAMPLE_QUERIES: list[str] = [
    "How many parameters does DistilBERT have?",
    "How does BM25 handle repeated words?",
    "How do bi-encoders match synonyms like cost and price?",
]


def main() -> None:
    logger = setup_logging()

    pages = load_directory(DEFAULT_CONFIG.raw_data_dir)
    chunks = chunk_documents(
        pages,
        chunk_size=DEFAULT_CONFIG.chunk_size,
        overlap=DEFAULT_CONFIG.chunk_overlap,
    )
    if not chunks:
        logger.error("No chunks found in %s. Run test_phase1.py first.", DEFAULT_CONFIG.raw_data_dir)
        return

    retrievers = [
        TFIDFRetriever(),
        BM25Retriever(),
        DenseRetriever(),
    ]

    for retriever in retrievers:
        t0 = time.perf_counter()
        retriever.fit(chunks)
        elapsed_ms = (time.perf_counter() - t0) * 1000
        logger.info("Fitted %-6s in %.1f ms", retriever.name.upper(), elapsed_ms)

    # Verify DenseRetriever cache hit on repeated fit
    t0 = time.perf_counter()
    DenseRetriever().fit(chunks)
    cache_ms = (time.perf_counter() - t0) * 1000
    logger.info("DenseRetriever warm cache fit took %.1f ms", cache_ms)

    print("\n=== Phase 2 Retriever Comparison (Top-3 per Query) ===")
    for query in SAMPLE_QUERIES:
        print(f"\nQuery: {query}")
        print("-" * 78)
        for retriever in retrievers:
            t0 = time.perf_counter()
            hits = retriever.retrieve(query, k=3)
            query_ms = (time.perf_counter() - t0) * 1000
            print(f"  [{retriever.name.upper():<5}] ({query_ms:.1f} ms)")
            for hit in hits:
                snippet = hit.chunk.text[:85] + ("..." if len(hit.chunk.text) > 85 else "")
                print(
                    f"    #{hit.rank} score={hit.score:.4f} | {hit.chunk.chunk_id} | {snippet}"
                )


if __name__ == "__main__":
    main()
