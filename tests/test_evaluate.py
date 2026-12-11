"""Offline unit tests for evaluation metrics and Recall@K in src/evaluate.py."""

from __future__ import annotations

import pytest

from src.chunker import TextChunk
from src.evaluate import (
    compute_exact_match,
    compute_f1,
    evaluate_retrievers,
    normalize_answer,
    score_against_ground_truths,
)


def test_normalize_answer_and_em() -> None:
    assert normalize_answer("The Quick, Brown Fox!") == "quick brown fox"
    assert compute_exact_match("The 2017 paper", "2017 paper.") == 1.0
    assert compute_exact_match("2018", "2017") == 0.0


def test_compute_f1_partial_and_edge_cases() -> None:
    assert compute_f1("", "") == 1.0
    assert compute_f1("answer", "") == 0.0
    assert compute_f1("apple", "orange") == 0.0

    # pred: ["66", "million"], truth: ["around", "66", "million", "parameters"]
    # 2 overlap -> precision=2/2=1.0, recall=2/4=0.5 -> F1 = 2/3
    f1 = compute_f1("66 million", "around 66 million parameters")
    assert f1 == pytest.approx(2.0 / 3.0, rel=1e-4)


def test_score_against_multiple_ground_truths() -> None:
    em, f1 = score_against_ground_truths("66 million", ["sixty-six million", "66 million"])
    assert em == 1.0
    assert f1 == 1.0


def test_evaluate_retrievers_recall_at_k() -> None:
    chunks = [
        TextChunk("a.txt::p0::c0", "DistilBERT uses 6 transformer layers.", "a.txt", None),
        TextChunk("b.txt::p0::c0", "BM25 uses parameter k1 for saturation.", "b.txt", None),
    ]
    questions = [
        {
            "question": "How many layers does DistilBERT use?",
            "answer": "6 transformer layers",
            "source_file": "a.txt",
        },
        {
            "question": "Which BM25 parameter controls saturation?",
            "answer": "k1",
            "source_file": "b.txt",
        },
    ]

    df = evaluate_retrievers(
        custom_questions=questions,
        chunks=chunks,
        retriever_names=("tfidf", "bm25"),
        ks=(1, 2),
    )
    assert list(df["retriever"]) == ["TFIDF", "BM25"]
    assert (df["recall@1"] == 100.0).all()
    assert (df["recall@2"] == 100.0).all()
