"""Phase 4 CLI test for the complete Retriever + Reader QA pipeline.

Loads sample documents from data/raw/, indexes them with the selected retriever,
loads the fine-tuned reader from models/qa-finetuned/ (or falls back to base
DistilBERT if not trained yet), and runs interactive or preset questions.

Usage (from qa-system/):
    python test_phase4.py
    python test_phase4.py --retriever dense --top-k 4
    python test_phase4.py --question "How many parameters does DistilBERT have?"
"""

from __future__ import annotations

import argparse

from src.chunker import chunk_documents
from src.config import DEFAULT_CONFIG, setup_logging
from src.loader import load_directory
from src.pipeline import QAPipeline
from src.reader import QAReader


PRESET_QUESTIONS: list[str] = [
    "How many parameters does DistilBERT have?",
    "When was the Transformer paper introduced?",
    "What model does the dense retriever use?",
    "Who won the FIFA World Cup in 2022?",  # Should trigger "No answer found"
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="CLI test for the QA pipeline.")
    parser.add_argument(
        "--retriever",
        type=str,
        default="hybrid",
        choices=["tfidf", "bm25", "dense", "hybrid"],
        help="Retriever backend to use.",
    )
    parser.add_argument("--top-k", type=int, default=4, help="Top-k chunks to read.")
    parser.add_argument(
        "--threshold",
        type=float,
        default=DEFAULT_CONFIG.confidence_threshold,
        help="Confidence threshold for 'No answer found'.",
    )
    parser.add_argument(
        "--question",
        type=str,
        default=None,
        help="Optional single question to ask (otherwise runs preset questions).",
    )
    return parser.parse_args()


def main() -> None:
    logger = setup_logging()
    args = parse_args()

    pages = load_directory(DEFAULT_CONFIG.raw_data_dir)
    chunks = chunk_documents(
        pages,
        chunk_size=DEFAULT_CONFIG.chunk_size,
        overlap=DEFAULT_CONFIG.chunk_overlap,
    )
    if not chunks:
        logger.error("No chunks loaded from %s.", DEFAULT_CONFIG.raw_data_dir)
        return

    reader = QAReader()
    pipeline = QAPipeline(
        retriever=args.retriever,
        reader=reader,
        confidence_threshold=args.threshold,
    )
    pipeline.index_chunks(chunks)

    questions = [args.question] if args.question else PRESET_QUESTIONS
    print(
        f"\n=== Phase 4 Pipeline CLI Test "
        f"(retriever={args.retriever}, reader={reader.model_source}, top_k={args.top_k}) ==="
    )

    for q in questions:
        res = pipeline.ask(q, top_k=args.top_k)
        print(f"\nQ: {res.question}")
        print(f"A: {res.answer} (found={res.found}, reader_conf={res.confidence:.3f})")
        if res.best_candidate is not None:
            bc = res.best_candidate
            print(
                f"Source: {bc.chunk.source_file} (page={bc.chunk.page}, "
                f"retriever_score={bc.retriever_score:.4f}, combined={bc.combined_score:.4f})"
            )
            snippet = bc.chunk.text[:140] + ("..." if len(bc.chunk.text) > 140 else "")
            print(f"Passage: {snippet}")
        if res.alternatives:
            print("Top Alternatives:")
            for idx, alt in enumerate(res.alternatives, start=1):
                print(
                    f"  {idx}. '{alt.answer_text}' "
                    f"(conf={alt.confidence:.3f}, combined={alt.combined_score:.4f}, "
                    f"source={alt.chunk.chunk_id})"
                )


if __name__ == "__main__":
    main()
