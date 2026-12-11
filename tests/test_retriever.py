"""Unit tests for src/retriever.py."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from src.chunker import TextChunk
from src.retriever import (
    BM25Retriever,
    CrossEncoderReranker,
    DenseRetriever,
    HybridRetriever,
    TFIDFRetriever,
    create_retriever,
)


class _DummyEncoder:
    """Lightweight deterministic encoder for offline unit testing of DenseRetriever."""

    def __init__(self) -> None:
        self.encode_calls = 0

    def encode(self, texts: list[str], **_kwargs: object) -> np.ndarray:
        self.encode_calls += 1
        vectors: list[list[float]] = []
        for text in texts:
            lower = text.lower()
            vectors.append(
                [
                    float("distilbert" in lower or "bert" in lower or "transformer" in lower),
                    float("bm25" in lower or "tfidf" in lower or "retrieval" in lower),
                    float("pizza" in lower or "pasta" in lower or "cooking" in lower),
                ]
            )
        return np.asarray(vectors, dtype=np.float32)


@pytest.fixture()
def sample_chunks() -> list[TextChunk]:
    return [
        TextChunk(
            chunk_id="doc1.txt::p0::c0",
            text="DistilBERT is a distilled version of BERT with 66 million parameters.",
            source_file="doc1.txt",
            page=None,
        ),
        TextChunk(
            chunk_id="doc2.txt::p0::c0",
            text="BM25 retrieval uses term frequency saturation and inverse document frequency.",
            source_file="doc2.txt",
            page=None,
        ),
        TextChunk(
            chunk_id="doc3.txt::p0::c0",
            text="Neapolitan pizza dough ferments slowly before baking in a hot oven.",
            source_file="doc3.txt",
            page=None,
        ),
    ]


@pytest.mark.parametrize("retriever_cls", [TFIDFRetriever, BM25Retriever])
def test_lexical_retrievers_rank_relevant_chunk_first(
    retriever_cls: type[TFIDFRetriever] | type[BM25Retriever],
    sample_chunks: list[TextChunk],
) -> None:
    retriever = retriever_cls().fit(sample_chunks)
    results = retriever.retrieve("How many parameters does DistilBERT have?", k=2)

    assert len(results) == 2
    assert results[0].rank == 1
    assert results[0].chunk.chunk_id == "doc1.txt::p0::c0"
    assert results[0].score >= results[1].score


def test_dense_retriever_ranks_and_uses_disk_cache(
    sample_chunks: list[TextChunk], tmp_path: Path
) -> None:
    encoder1 = _DummyEncoder()
    retriever1 = DenseRetriever(cache_dir=tmp_path, use_cache=True, model=encoder1)
    retriever1.fit(sample_chunks)

    results = retriever1.retrieve("Explain BM25 retrieval", k=2)
    assert results[0].chunk.chunk_id == "doc2.txt::p0::c0"
    assert encoder1.encode_calls == 2  # 1 for corpus fit + 1 for query

    # A second retriever pointing to the same cache_dir should skip corpus encoding.
    encoder2 = _DummyEncoder()
    retriever2 = DenseRetriever(cache_dir=tmp_path, use_cache=True, model=encoder2)
    retriever2.fit(sample_chunks)
    assert encoder2.encode_calls == 0

    results2 = retriever2.retrieve("Tell me about BERT", k=1)
    assert results2[0].chunk.chunk_id == "doc1.txt::p0::c0"
    assert encoder2.encode_calls == 1  # only the query was encoded


def test_retriever_validation_and_edge_cases(sample_chunks: list[TextChunk]) -> None:
    retriever = BM25Retriever()

    with pytest.raises(RuntimeError):
        retriever.retrieve("test query", k=1)

    with pytest.raises(ValueError):
        retriever.fit([])

    retriever.fit(sample_chunks)
    with pytest.raises(ValueError):
        retriever.retrieve("   ", k=1)
    with pytest.raises(ValueError):
        retriever.retrieve("distilbert", k=0)

    # k larger than corpus size should safely clamp to len(sample_chunks).
    all_results = retriever.retrieve("distilbert", k=10)
    assert len(all_results) == len(sample_chunks)


def test_create_retriever_factory() -> None:
    assert isinstance(create_retriever("tfidf"), TFIDFRetriever)
    assert isinstance(create_retriever("BM25"), BM25Retriever)
    assert isinstance(create_retriever("dense"), DenseRetriever)
    assert isinstance(create_retriever("hybrid"), HybridRetriever)
    with pytest.raises(ValueError):
        create_retriever("unknown")


def test_hybrid_retriever_fuses_bm25_and_dense(
    sample_chunks: list[TextChunk], tmp_path: Path
) -> None:
    encoder = _DummyEncoder()
    hybrid = HybridRetriever(
        dense_model=encoder,
        cache_dir=tmp_path,
        use_cache=False,
    ).fit(sample_chunks)

    results = hybrid.retrieve("How many parameters does DistilBERT have?", k=2)
    assert len(results) == 2
    assert results[0].chunk.chunk_id == "doc1.txt::p0::c0"
    assert 0.0 < results[0].score <= 1.0


def test_cross_encoder_reranker_reorders_candidates(
    sample_chunks: list[TextChunk],
) -> None:
    class _DummyCrossEncoder:
        def predict(self, pairs: list[tuple[str, str]]) -> list[float]:
            return [3.0 if "BM25" in text else -2.0 for _, text in pairs]

    bm25_hits = BM25Retriever().fit(sample_chunks).retrieve("DistilBERT BM25", k=3)
    reranker = CrossEncoderReranker(model=_DummyCrossEncoder())
    reranked = reranker.rerank("Explain BM25", bm25_hits, top_k=2)

    assert len(reranked) == 2
    assert reranked[0].chunk.chunk_id == "doc2.txt::p0::c0"
    assert reranked[0].rank == 1
    assert 0.5 < reranked[0].score < 1.0
