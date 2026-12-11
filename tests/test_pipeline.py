"""Offline unit tests for src/pipeline.py using a lightweight stub reader."""

from __future__ import annotations

import pytest

from src.chunker import TextChunk
from src.pipeline import NO_ANSWER_MESSAGE, QAPipeline, normalize_retriever_score
from src.reader import ReaderAnswer
from src.retriever import BM25Retriever, CrossEncoderReranker


class _StubReader:
    """Deterministic offline reader stub for testing pipeline ranking & thresholds."""

    model_source = "stub-reader"

    def __init__(
        self,
        answers_by_keyword: dict[str, tuple[str, float]],
        score_diff: float = 2.5,
    ) -> None:
        self._map = answers_by_keyword
        self._score_diff = score_diff

    def answer(self, question: str, context: str) -> ReaderAnswer:
        for keyword, (ans, conf) in self._map.items():
            if keyword in context:
                idx = context.find(ans)
                start = idx if idx >= 0 else 0
                end = start + len(ans) if idx >= 0 else 0
                return ReaderAnswer(
                    text=ans,
                    start_char=start,
                    end_char=end,
                    confidence=conf,
                    model_source=self.model_source,
                    score_diff=self._score_diff,
                )
        return ReaderAnswer(
            text="",
            start_char=0,
            end_char=0,
            confidence=0.02,
            model_source=self.model_source,
            score_diff=-3.0,
        )


@pytest.fixture()
def chunks() -> list[TextChunk]:
    return [
        TextChunk("d1::p1::c0", "DistilBERT has 66 million parameters.", "d1.txt", 1),
        TextChunk("d2::p1::c0", "BERT base has 110 million parameters.", "d2.txt", 1),
        TextChunk("d3::p1::c0", "TF-IDF weights words by frequency.", "d3.txt", 1),
        TextChunk("d4::p1::c0", "BM25 normalizes by document length.", "d4.txt", 1),
        TextChunk("d5::p1::c0", "Transformers use self-attention layers.", "d5.txt", 1),
    ]


def test_pipeline_ranks_combined_score_and_returns_top_3_alternatives(
    chunks: list[TextChunk],
) -> None:
    stub = _StubReader(
        {
            "DistilBERT": ("66 million", 0.90),
            "BERT base": ("110 million", 0.40),
            "TF-IDF": ("frequency", 0.25),
            "BM25": ("document length", 0.20),
            "Transformers": ("self-attention", 0.18),
        }
    )
    pipeline = QAPipeline(
        retriever=BM25Retriever(),
        reader=stub,  # type: ignore[arg-type]
        confidence_threshold=0.15,
    )
    pipeline.index_chunks(chunks)

    result = pipeline.ask("How many parameters does DistilBERT have?", top_k=5)
    assert result.found is True
    assert result.answer == "66 million"
    assert len(result.alternatives) == 3
    assert result.best_candidate is not None
    assert result.best_candidate.chunk.source_file == "d1.txt"
    assert result.best_candidate.combined_score >= result.alternatives[0].combined_score


def test_pipeline_no_answer_threshold(chunks: list[TextChunk]) -> None:
    stub = _StubReader({"DistilBERT": ("66 million", 0.08)})
    pipeline = QAPipeline(
        retriever=BM25Retriever(),
        reader=stub,  # type: ignore[arg-type]
        confidence_threshold=0.15,
    )
    pipeline.index_chunks(chunks)

    result = pipeline.ask("Who won the 2022 World Cup?", top_k=3)
    assert result.found is False
    assert result.answer == NO_ANSWER_MESSAGE


def test_normalize_retriever_score() -> None:
    assert normalize_retriever_score(0.0, "bm25") == 0.0
    assert 0.49 < normalize_retriever_score(1.0, "bm25") < 0.51
    assert normalize_retriever_score(0.85, "tfidf") == 0.85
    assert normalize_retriever_score(-0.2, "dense") == 0.0
    assert normalize_retriever_score(0.92, "hybrid") == 0.92


def test_pipeline_with_reranker_and_null_margin(chunks: list[TextChunk]) -> None:
    class _DummyCrossEncoder:
        def predict(self, pairs: list[tuple[str, str]]) -> list[float]:
            return [4.0 if "DistilBERT" in ctx else -3.0 for _, ctx in pairs]

    stub = _StubReader({"DistilBERT": ("66 million", 0.75)}, score_diff=-0.5)
    pipeline = QAPipeline(
        retriever=BM25Retriever(),
        reader=stub,  # type: ignore[arg-type]
        confidence_threshold=0.15,
        reranker=CrossEncoderReranker(model=_DummyCrossEncoder()),
        null_threshold=0.0,
    )
    pipeline.index_chunks(chunks)

    # Confidence passes (0.75 >= 0.15), but negative [CLS] margin triggers abstention.
    result = pipeline.ask("How many parameters does DistilBERT have?", top_k=2)
    assert result.retriever_name == "bm25+rerank"
    assert result.found is False
    assert result.answer == NO_ANSWER_MESSAGE
