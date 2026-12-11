"""Evaluation suite for Reader, Retrievers, and End-to-End QA Pipeline.

Computes:
1. Reader Evaluation (SQuAD v1.1 validation subset):
   Exact Match (EM) and token-level F1 comparing pretrained-only DistilBERT vs.
   the fine-tuned reader in `models/qa-finetuned/`.
2. Retriever Evaluation (`data/eval/custom_questions.json`):
   Recall@1, Recall@3, and Recall@5 for TF-IDF vs. BM25 vs. Dense (MiniLM) vs.
   Hybrid (BM25 + Dense RRF).
3. End-to-End Pipeline Evaluation (`data/eval/custom_questions.json`):
   EM, F1, `[CLS]` margin (`score_diff`), and automated error diagnosis
   (`correct`, `retrieval_miss`, `reader_error`, `abstained`).

Saves CSV tables and Matplotlib comparison bar charts into `report/`.

Usage (from qa-system/):
    python src/evaluate.py --quick        # Fast check (100 SQuAD val samples)
    python src/evaluate.py                # Full validation subset (1,000 samples)
    python src/evaluate.py --skip-squad   # Only retriever + pipeline evaluation
"""

from __future__ import annotations

import argparse
import json
import logging
import re
import string
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any, Sequence

# Ensure qa-system/ is on sys.path when invoked directly as `python src/evaluate.py`.
_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

import matplotlib

matplotlib.use("Agg")  # Headless backend for Windows, Linux, and Google Colab.
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.chunker import TextChunk, chunk_documents
from src.config import DEFAULT_CONFIG, setup_logging
from src.loader import load_directory
from src.pipeline import QAPipeline
from src.reader import QAReader
from src.retriever import BaseRetriever, create_retriever
from training.prepare_data import load_squad_subset

logger = logging.getLogger(__name__)

_ARTICLES_RE = re.compile(r"\b(a|an|the)\b", re.UNICODE)
_WHITESPACE_RE = re.compile(r"\s+")

EVAL_RETRIEVERS: tuple[str, ...] = ("tfidf", "bm25", "dense", "hybrid")


def normalize_answer(text: str) -> str:
    """Apply standard SQuAD text normalization (lowercase, strip punctuation/articles)."""
    lowered = text.lower()
    no_punct = "".join(ch for ch in lowered if ch not in string.punctuation)
    no_articles = _ARTICLES_RE.sub(" ", no_punct)
    return _WHITESPACE_RE.sub(" ", no_articles).strip()


def compute_exact_match(prediction: str, ground_truth: str) -> float:
    """Return 1.0 if normalized prediction matches ground truth exactly, else 0.0."""
    return float(normalize_answer(prediction) == normalize_answer(ground_truth))


def compute_f1(prediction: str, ground_truth: str) -> float:
    """Compute token-level F1 score between normalized prediction and ground truth."""
    pred_tokens = normalize_answer(prediction).split()
    truth_tokens = normalize_answer(ground_truth).split()

    if not pred_tokens and not truth_tokens:
        return 1.0
    if not pred_tokens or not truth_tokens:
        return 0.0

    common = Counter(pred_tokens) & Counter(truth_tokens)
    num_same = sum(common.values())
    if num_same == 0:
        return 0.0

    precision = num_same / len(pred_tokens)
    recall = num_same / len(truth_tokens)
    return (2 * precision * recall) / (precision + recall)


def score_against_ground_truths(
    prediction: str, ground_truths: Sequence[str]
) -> tuple[float, float]:
    """Return maximum (EM, F1) over a list of valid SQuAD reference answers."""
    if not ground_truths:
        return 0.0, 0.0
    em = max(compute_exact_match(prediction, gt) for gt in ground_truths)
    f1 = max(compute_f1(prediction, gt) for gt in ground_truths)
    return em, f1


def evaluate_reader_on_squad(
    val_examples: Sequence[dict[str, Any]],
    reader: QAReader,
    label: str,
) -> dict[str, Any]:
    """Evaluate a QAReader instance on SQuAD validation examples."""
    total = len(val_examples)
    em_scores: list[float] = []
    f1_scores: list[float] = []
    latencies_ms: list[float] = []

    logger.info("Evaluating reader '%s' on %d SQuAD validation examples...", label, total)
    for idx, item in enumerate(val_examples, start=1):
        t0 = time.perf_counter()
        ans = reader.answer(item["question"], item["context"])
        latencies_ms.append((time.perf_counter() - t0) * 1000.0)

        refs = item["answers"]["text"]
        em, f1 = score_against_ground_truths(ans.text, refs)
        em_scores.append(em)
        f1_scores.append(f1)

        if idx % 100 == 0 or idx == total:
            logger.info(
                "[%s] Processed %d/%d | running EM=%.2f%% | running F1=%.2f%%",
                label,
                idx,
                total,
                100.0 * float(np.mean(em_scores)),
                100.0 * float(np.mean(f1_scores)),
            )

    return {
        "model": label,
        "model_source": reader.model_source,
        "samples": total,
        "exact_match": round(100.0 * float(np.mean(em_scores)), 2),
        "f1": round(100.0 * float(np.mean(f1_scores)), 2),
        "avg_latency_ms": round(float(np.mean(latencies_ms)), 2),
    }


def _chunk_is_relevant(chunk: TextChunk, question_item: dict[str, str]) -> bool:
    """Check whether a chunk comes from the target source file and contains the answer."""
    if chunk.source_file != question_item["source_file"]:
        return False
    norm_answer = normalize_answer(question_item["answer"])
    if not norm_answer:
        return True
    return norm_answer in normalize_answer(chunk.text)


def evaluate_retrievers(
    custom_questions: Sequence[dict[str, str]],
    chunks: Sequence[TextChunk],
    retriever_names: Sequence[str] = EVAL_RETRIEVERS,
    ks: Sequence[int] = (1, 3, 5),
) -> pd.DataFrame:
    """Evaluate Recall@1, Recall@3, and Recall@5 for all retrievers."""
    max_k = max(ks)
    rows: list[dict[str, Any]] = []

    for name in retriever_names:
        retriever: BaseRetriever = create_retriever(name)
        fit_t0 = time.perf_counter()
        retriever.fit(chunks)
        fit_ms = (time.perf_counter() - fit_t0) * 1000.0

        hits_at_k = {k: 0 for k in ks}
        query_latencies_ms: list[float] = []

        for item in custom_questions:
            # Verify whether any chunk in the corpus actually contains the answer string;
            # if not (e.g., user edited a paraphrased answer), fall back to source_file match.
            strict_possible = any(_chunk_is_relevant(c, item) for c in chunks)

            t0 = time.perf_counter()
            retrieved = retriever.retrieve(item["question"], k=max_k)
            query_latencies_ms.append((time.perf_counter() - t0) * 1000.0)

            for k in ks:
                top_slice = retrieved[:k]
                if strict_possible:
                    matched = any(_chunk_is_relevant(h.chunk, item) for h in top_slice)
                else:
                    matched = any(
                        h.chunk.source_file == item["source_file"] for h in top_slice
                    )
                if matched:
                    hits_at_k[k] += 1

        total = len(custom_questions)
        row: dict[str, Any] = {
            "retriever": name.upper(),
            "questions": total,
            "fit_time_ms": round(fit_ms, 2),
            "avg_query_ms": round(float(np.mean(query_latencies_ms)), 2),
        }
        for k in ks:
            row[f"recall@{k}"] = round(100.0 * hits_at_k[k] / total, 2) if total else 0.0
        rows.append(row)

    return pd.DataFrame(rows)


def _diagnose_error(
    f1: float,
    found: bool,
    best_chunk_relevant: bool,
) -> str:
    """Categorize end-to-end outcome for report error analysis."""
    if f1 >= 0.8:
        return "correct"
    if not found:
        return "abstained"
    if not best_chunk_relevant:
        return "retrieval_miss"
    return "reader_error"


def evaluate_end_to_end_pipeline(
    custom_questions: Sequence[dict[str, str]],
    chunks: Sequence[TextChunk],
    reader: QAReader,
    retriever_names: Sequence[str] = EVAL_RETRIEVERS,
    top_k: int = DEFAULT_CONFIG.default_top_k,
    confidence_threshold: float = DEFAULT_CONFIG.confidence_threshold,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Evaluate full Retriever + Reader EM and F1 on custom questions."""
    summary_rows: list[dict[str, Any]] = []
    prediction_rows: list[dict[str, Any]] = []

    for name in retriever_names:
        pipeline = QAPipeline(
            retriever=name,
            reader=reader,
            confidence_threshold=confidence_threshold,
        )
        pipeline.index_chunks(chunks)

        em_scores: list[float] = []
        f1_scores: list[float] = []
        answered_count = 0
        latencies_ms: list[float] = []

        for item in custom_questions:
            t0 = time.perf_counter()
            res = pipeline.ask(item["question"], top_k=top_k)
            latencies_ms.append((time.perf_counter() - t0) * 1000.0)

            pred_text = res.answer if res.found else ""
            em = compute_exact_match(pred_text, item["answer"])
            f1 = compute_f1(pred_text, item["answer"])
            em_scores.append(em)
            f1_scores.append(f1)
            if res.found:
                answered_count += 1

            best = res.best_candidate
            best_relevant = (
                _chunk_is_relevant(best.chunk, item) if best is not None else False
            )
            diagnosis = _diagnose_error(f1, res.found, best_relevant)

            prediction_rows.append(
                {
                    "retriever": name.upper(),
                    "question": item["question"],
                    "expected_answer": item["answer"],
                    "predicted_answer": res.answer,
                    "found": res.found,
                    "confidence": round(res.confidence, 4),
                    "score_diff": round(best.score_diff, 4) if best else 0.0,
                    "source_file": best.chunk.source_file if best else "",
                    "expected_source": item["source_file"],
                    "em": em,
                    "f1": round(f1, 4),
                    "diagnosis": diagnosis,
                }
            )

        total = len(custom_questions)
        summary_rows.append(
            {
                "pipeline": f"{name.upper()} + DistilBERT",
                "retriever": name.upper(),
                "questions": total,
                "exact_match": round(100.0 * float(np.mean(em_scores)), 2),
                "f1": round(100.0 * float(np.mean(f1_scores)), 2),
                "answer_rate": round(100.0 * answered_count / total, 2) if total else 0.0,
                "avg_latency_ms": round(float(np.mean(latencies_ms)), 2),
            }
        )

    return pd.DataFrame(summary_rows), pd.DataFrame(prediction_rows)


def _save_grouped_bar_chart(
    df: pd.DataFrame,
    category_col: str,
    metric_cols: list[tuple[str, str]],
    title: str,
    ylabel: str,
    output_path: Path,
) -> None:
    """Render and save a clean grouped bar chart with percentage labels."""
    categories = df[category_col].tolist()
    x = np.arange(len(categories))
    n_metrics = len(metric_cols)
    width = 0.72 / max(1, n_metrics)

    fig, ax = plt.subplots(figsize=(8.8, 5.0))
    colors = ["#4C78A8", "#F58518", "#54A24B", "#E45756"]

    for idx, (col_name, legend_label) in enumerate(metric_cols):
        offset = (idx - (n_metrics - 1) / 2.0) * width
        values = df[col_name].tolist()
        bars = ax.bar(
            x + offset,
            values,
            width=width,
            label=legend_label,
            color=colors[idx % len(colors)],
            edgecolor="white",
        )
        ax.bar_label(bars, fmt="%.1f%%", padding=3, fontsize=8.5)

    ax.set_title(title, fontsize=13, fontweight="bold", pad=12)
    ax.set_ylabel(ylabel, fontsize=11)
    ax.set_xticks(x)
    ax.set_xticklabels(categories, fontsize=10)
    ax.set_ylim(0, 114)
    ax.yaxis.grid(True, linestyle="--", alpha=0.5)
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(frameon=True, loc="upper left")

    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=180)
    plt.close(fig)
    logger.info("Saved comparison chart to '%s'.", output_path)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate Reader (SQuAD), Retrievers, and End-to-End QA Pipeline."
    )
    parser.add_argument(
        "--quick",
        action="store_true",
        help="Use 100 SQuAD validation examples instead of 1,000 for fast testing.",
    )
    parser.add_argument(
        "--squad-limit",
        type=int,
        default=1000,
        help="Number of SQuAD validation examples to evaluate (default: 1000).",
    )
    parser.add_argument(
        "--skip-squad",
        action="store_true",
        help="Skip SQuAD reader evaluation and run only custom retriever + pipeline eval.",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=DEFAULT_CONFIG.default_top_k,
        help="Top-k chunks passed to the reader during end-to-end evaluation.",
    )
    parser.add_argument(
        "--custom-eval-path",
        type=Path,
        default=DEFAULT_CONFIG.eval_data_dir / "custom_questions.json",
        help="Path to custom evaluation JSON file.",
    )
    parser.add_argument(
        "--report-dir",
        type=Path,
        default=DEFAULT_CONFIG.report_dir,
        help="Directory for CSV results and PNG charts.",
    )
    return parser.parse_args()


def main() -> None:
    setup_logging()
    args = parse_args()
    args.report_dir.mkdir(parents=True, exist_ok=True)

    # 1. Reader evaluation on SQuAD validation subset (pretrained vs fine-tuned).
    if not args.skip_squad:
        val_limit = 100 if args.quick else args.squad_limit
        subset = load_squad_subset(train_size=8000, val_size=max(val_limit, 1000))
        val_examples = subset["validation"].select(range(min(val_limit, len(subset["validation"]))))

        pretrained_reader = QAReader(use_pretrained_fallback=True)
        finetuned_reader = QAReader(use_pretrained_fallback=False)

        reader_rows = [
            evaluate_reader_on_squad(val_examples, pretrained_reader, "Pretrained Only"),
            evaluate_reader_on_squad(val_examples, finetuned_reader, "Fine-Tuned (Ours)"),
        ]
        reader_df = pd.DataFrame(reader_rows)
        reader_csv = args.report_dir / "reader_evaluation.csv"
        reader_df.to_csv(reader_csv, index=False)

        print("\n=== 1. Reader Evaluation on SQuAD Validation Subset ===")
        print(reader_df.to_string(index=False))

        _save_grouped_bar_chart(
            df=reader_df,
            category_col="model",
            metric_cols=[("exact_match", "Exact Match (%)"), ("f1", "F1 Score (%)")],
            title=f"Reader Evaluation on SQuAD Validation ({len(val_examples)} Samples)",
            ylabel="Score (%)",
            output_path=args.report_dir / "reader_comparison.png",
        )
    else:
        finetuned_reader = QAReader(use_pretrained_fallback=False)

    # 2. Load custom questions and raw documents for Retriever + Pipeline evaluation.
    if not args.custom_eval_path.exists():
        logger.error("Custom evaluation file not found: %s", args.custom_eval_path)
        return

    custom_questions: list[dict[str, str]] = json.loads(
        args.custom_eval_path.read_text(encoding="utf-8")
    )
    pages = load_directory(DEFAULT_CONFIG.raw_data_dir)
    chunks = chunk_documents(
        pages,
        chunk_size=DEFAULT_CONFIG.chunk_size,
        overlap=DEFAULT_CONFIG.chunk_overlap,
    )
    if not chunks:
        logger.error("No chunks available in '%s'.", DEFAULT_CONFIG.raw_data_dir)
        return

    retriever_df = evaluate_retrievers(custom_questions, chunks)
    retriever_csv = args.report_dir / "retriever_evaluation.csv"
    retriever_df.to_csv(retriever_csv, index=False)

    print("\n=== 2. Retriever Evaluation on Custom Questions (Recall@K) ===")
    print(retriever_df.to_string(index=False))

    _save_grouped_bar_chart(
        df=retriever_df,
        category_col="retriever",
        metric_cols=[
            ("recall@1", "Recall@1 (%)"),
            ("recall@3", "Recall@3 (%)"),
            ("recall@5", "Recall@5 (%)"),
        ],
        title="Retriever Comparison on Custom Questions (Recall@K)",
        ylabel="Recall (%)",
        output_path=args.report_dir / "retriever_comparison.png",
    )

    # 3. End-to-End Pipeline evaluation.
    pipeline_df, predictions_df = evaluate_end_to_end_pipeline(
        custom_questions=custom_questions,
        chunks=chunks,
        reader=finetuned_reader,
        top_k=args.top_k,
    )
    pipeline_csv = args.report_dir / "pipeline_evaluation.csv"
    predictions_csv = args.report_dir / "pipeline_predictions.csv"
    pipeline_df.to_csv(pipeline_csv, index=False)
    predictions_df.to_csv(predictions_csv, index=False)

    print("\n=== 3. End-to-End Pipeline Evaluation on Custom Questions ===")
    print(pipeline_df.to_string(index=False))

    _save_grouped_bar_chart(
        df=pipeline_df,
        category_col="retriever",
        metric_cols=[("exact_match", "Exact Match (%)"), ("f1", "F1 Score (%)")],
        title=f"End-to-End Pipeline Performance (top_k={args.top_k})",
        ylabel="Score (%)",
        output_path=args.report_dir / "pipeline_comparison.png",
    )

    logger.info("All evaluation CSVs and charts saved to '%s'.", args.report_dir)


if __name__ == "__main__":
    main()
