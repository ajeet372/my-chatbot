"""End-to-end Retriever + Reader Question Answering pipeline.

Combines any `BaseRetriever` (TF-IDF, BM25, Dense, or Hybrid RRF) with an
optional `CrossEncoderReranker` and `QAReader` to:
1. Retrieve candidate document chunks (and optionally rerank a wider pool).
2. Run the fine-tuned neural reader on each top-k chunk.
3. Rank candidate answers by `normalized_retriever_score * reader_confidence`.
4. Return the best answer, up to 3 alternative answers, and handle low-confidence
   or low `[CLS]`-margin queries gracefully with a "No answer found" response.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Sequence

from src.chunker import TextChunk
from src.config import DEFAULT_CONFIG
from src.reader import QAReader, ReaderAnswer
from src.retriever import BaseRetriever, CrossEncoderReranker, create_retriever

logger = logging.getLogger(__name__)

NO_ANSWER_MESSAGE = "No answer found in the provided documents."


@dataclass
class QACandidate:
    """One candidate answer extracted from a specific retrieved chunk."""

    answer_text: str
    start_char: int
    end_char: int
    confidence: float
    retriever_score: float
    normalized_retriever_score: float
    combined_score: float
    chunk: TextChunk
    score_diff: float = 0.0


@dataclass
class PipelineResult:
    """Structured output returned by `QAPipeline.ask()`."""

    question: str
    found: bool
    answer: str
    confidence: float
    best_candidate: QACandidate | None
    alternatives: list[QACandidate]
    retriever_name: str
    model_source: str


def normalize_retriever_score(score: float, retriever_name: str) -> float:
    """Normalize retriever scores onto [0, 1] before multiplying by reader confidence.

    TF-IDF, Dense cosine, Hybrid RRF, and sigmoid-reranked scores are already
    bounded in [0, 1], whereas BM25 scores are unbounded [0, inf). Applying
    `s / (s + 1)` to BM25 keeps them monotonically scaled in [0, 1).
    """
    clamped = max(0.0, float(score))
    if retriever_name == "bm25":
        return clamped / (clamped + 1.0)
    return min(clamped, 1.0)


class QAPipeline:
    """Orchestrates document indexing and two-stage Retriever-Reader QA."""

    def __init__(
        self,
        retriever: BaseRetriever | str = DEFAULT_CONFIG.default_retriever,
        reader: QAReader | None = None,
        confidence_threshold: float = DEFAULT_CONFIG.confidence_threshold,
        reranker: CrossEncoderReranker | None = None,
        rerank_pool_k: int = DEFAULT_CONFIG.reranker_candidate_pool,
        null_threshold: float | None = None,
    ) -> None:
        if isinstance(retriever, str):
            self.retriever = create_retriever(retriever)
        else:
            self.retriever = retriever

        self.reader = reader if reader is not None else QAReader()
        self.confidence_threshold = confidence_threshold
        self.reranker = reranker
        self.rerank_pool_k = rerank_pool_k
        self.null_threshold = null_threshold
        self._chunks: list[TextChunk] = []

    def index_chunks(self, chunks: Sequence[TextChunk]) -> int:
        """Fit the configured retriever on chunked documents.

        Returns:
            Number of indexed chunks.
        """
        self._chunks = list(chunks)
        self.retriever.fit(self._chunks)
        logger.info(
            "Pipeline indexed %d chunks using '%s' retriever.",
            len(self._chunks),
            self.retriever.name,
        )
        return len(self._chunks)

    def ask(
        self,
        question: str,
        top_k: int = DEFAULT_CONFIG.default_top_k,
        confidence_threshold: float | None = None,
    ) -> PipelineResult:
        """Answer a natural-language question over the indexed chunks.

        Args:
            question: User query string.
            top_k: Number of candidate chunks to pass to the reader.
            confidence_threshold: Optional override for the "No answer found"
                reader confidence threshold.

        Returns:
            PipelineResult with top answer, confidence, source chunk, and up to
            3 alternative candidates.
        """
        if not self.retriever.is_fitted:
            raise RuntimeError(
                "QAPipeline has no indexed documents. Call index_chunks(chunks) first."
            )
        if not question or not question.strip():
            raise ValueError("Question must not be empty.")

        threshold = (
            self.confidence_threshold
            if confidence_threshold is None
            else confidence_threshold
        )

        if self.reranker is not None:
            pool_k = max(top_k, self.rerank_pool_k)
            initial_hits = self.retriever.retrieve(question, k=pool_k)
            retrieved_hits = self.reranker.rerank(question, initial_hits, top_k=top_k)
            active_retriever_name = f"{self.retriever.name}+rerank"
        else:
            retrieved_hits = self.retriever.retrieve(question, k=top_k)
            active_retriever_name = self.retriever.name

        candidates: list[QACandidate] = []
        score_source = "rerank" if self.reranker is not None else self.retriever.name

        for hit in retrieved_hits:
            reader_ans: ReaderAnswer = self.reader.answer(question, hit.chunk.text)
            norm_ret_score = normalize_retriever_score(hit.score, score_source)
            combined = norm_ret_score * reader_ans.confidence

            candidates.append(
                QACandidate(
                    answer_text=reader_ans.text,
                    start_char=reader_ans.start_char,
                    end_char=reader_ans.end_char,
                    confidence=reader_ans.confidence,
                    retriever_score=hit.score,
                    normalized_retriever_score=norm_ret_score,
                    combined_score=combined,
                    chunk=hit.chunk,
                    score_diff=reader_ans.score_diff,
                )
            )

        candidates.sort(
            key=lambda c: (c.combined_score, c.confidence),
            reverse=True,
        )

        if not candidates:
            return PipelineResult(
                question=question,
                found=False,
                answer=NO_ANSWER_MESSAGE,
                confidence=0.0,
                best_candidate=None,
                alternatives=[],
                retriever_name=active_retriever_name,
                model_source=getattr(self.reader, "model_source", "unknown"),
            )

        best = candidates[0]
        alternatives = candidates[1:4]
        passes_conf = bool(best.answer_text.strip()) and best.confidence >= threshold
        passes_margin = (
            True if self.null_threshold is None else best.score_diff >= self.null_threshold
        )
        found = passes_conf and passes_margin

        if not found:
            logger.info(
                "Abstaining (conf=%.4f < %.4f or score_diff=%.2f) for question: '%s'",
                best.confidence,
                threshold,
                best.score_diff,
                question,
            )

        return PipelineResult(
            question=question,
            found=found,
            answer=best.answer_text if found else NO_ANSWER_MESSAGE,
            confidence=best.confidence,
            best_candidate=best,
            alternatives=alternatives,
            retriever_name=active_retriever_name,
            model_source=getattr(self.reader, "model_source", "unknown"),
        )
