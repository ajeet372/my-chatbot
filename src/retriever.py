"""Document retriever module with sparse, dense, hybrid, and reranking retrievers.

Provides a unified interface (`BaseRetriever`) with `fit(chunks)` and
`retrieve(query, k)` across four retrieval strategies:
1. TFIDFRetriever: Sparse lexical baseline using scikit-learn TF-IDF + cosine similarity.
2. BM25Retriever: Probabilistic lexical ranking with term-frequency saturation (BM25Okapi).
3. DenseRetriever: Semantic bi-encoder retrieval using `all-MiniLM-L6-v2` (or BGE)
   on CPU, with in-memory and disk-backed embedding caching.
4. HybridRetriever: Combines BM25 + Dense rankings via Reciprocal Rank Fusion (RRF).

Also provides `CrossEncoderReranker` (`ms-marco-MiniLM-L-6-v2`) to rerank a
candidate pool on CPU before passing passages to the neural QA reader.
"""

from __future__ import annotations

import hashlib
import logging
import re
from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import numpy as np
from rank_bm25 import BM25Okapi
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from src.chunker import TextChunk
from src.config import DEFAULT_CONFIG

logger = logging.getLogger(__name__)

_TOKEN_RE = re.compile(r"\b\w+\b")


@dataclass
class RetrievedChunk:
    """Container pairing a retrieved TextChunk with its relevance score and rank."""

    chunk: TextChunk
    score: float
    rank: int


def _tokenize_for_bm25(text: str) -> list[str]:
    """Lowercase alphanumeric word tokenizer for BM25 lexical matching."""
    return _TOKEN_RE.findall(text.lower())


class BaseRetriever(ABC):
    """Abstract base class defining the shared retriever interface."""

    name: str = "base"

    def __init__(self) -> None:
        self._chunks: list[TextChunk] = []
        self._is_fitted: bool = False

    @property
    def is_fitted(self) -> bool:
        """Whether `fit()` has been called on at least one chunk."""
        return self._is_fitted

    def _validate_before_fit(self, chunks: Sequence[TextChunk]) -> list[TextChunk]:
        chunk_list = list(chunks)
        if not chunk_list:
            raise ValueError("Cannot fit retriever on an empty list of chunks.")
        return chunk_list

    def _validate_before_retrieve(self, query: str, k: int) -> int:
        if not self._is_fitted:
            raise RuntimeError(
                f"{self.__class__.__name__} must be fitted with fit(chunks) before calling retrieve()."
            )
        if not query or not query.strip():
            raise ValueError("Query string must not be empty.")
        if k <= 0:
            raise ValueError(f"k must be a positive integer, got {k}.")
        return min(k, len(self._chunks))

    @abstractmethod
    def fit(self, chunks: Sequence[TextChunk]) -> BaseRetriever:
        """Index a sequence of TextChunk objects."""

    @abstractmethod
    def retrieve(
        self, query: str, k: int = DEFAULT_CONFIG.default_top_k
    ) -> list[RetrievedChunk]:
        """Return the top-k most relevant chunks sorted by descending score."""


class TFIDFRetriever(BaseRetriever):
    """Sparse baseline retriever using TF-IDF vectors and cosine similarity."""

    name: str = "tfidf"

    def __init__(
        self,
        ngram_range: tuple[int, int] = (1, 2),
        stop_words: str | None = "english",
    ) -> None:
        super().__init__()
        self._vectorizer = TfidfVectorizer(
            ngram_range=ngram_range,
            stop_words=stop_words,
            lowercase=True,
        )
        self._doc_matrix: Any = None

    def fit(self, chunks: Sequence[TextChunk]) -> TFIDFRetriever:
        self._chunks = self._validate_before_fit(chunks)
        texts = [c.text for c in self._chunks]
        self._doc_matrix = self._vectorizer.fit_transform(texts)
        self._is_fitted = True
        logger.info(
            "TFIDFRetriever fitted on %d chunks (vocab size=%d).",
            len(self._chunks),
            len(self._vectorizer.vocabulary_),
        )
        return self

    def retrieve(
        self, query: str, k: int = DEFAULT_CONFIG.default_top_k
    ) -> list[RetrievedChunk]:
        top_k = self._validate_before_retrieve(query, k)
        query_vec = self._vectorizer.transform([query])
        scores = cosine_similarity(query_vec, self._doc_matrix).ravel()

        # Sort descending and keep the top_k indices.
        top_indices = np.argsort(scores)[::-1][:top_k]
        return [
            RetrievedChunk(
                chunk=self._chunks[int(idx)],
                score=float(max(0.0, scores[int(idx)])),
                rank=rank,
            )
            for rank, idx in enumerate(top_indices, start=1)
        ]


class BM25Retriever(BaseRetriever):
    """Probabilistic keyword retriever using Okapi BM25."""

    name: str = "bm25"

    def __init__(self, k1: float = 1.5, b: float = 0.75) -> None:
        super().__init__()
        self.k1 = k1
        self.b = b
        self._bm25: BM25Okapi | None = None

    def fit(self, chunks: Sequence[TextChunk]) -> BM25Retriever:
        self._chunks = self._validate_before_fit(chunks)
        tokenized_corpus = [_tokenize_for_bm25(c.text) for c in self._chunks]
        self._bm25 = BM25Okapi(tokenized_corpus, k1=self.k1, b=self.b)
        self._is_fitted = True
        logger.info("BM25Retriever fitted on %d chunks.", len(self._chunks))
        return self

    def retrieve(
        self, query: str, k: int = DEFAULT_CONFIG.default_top_k
    ) -> list[RetrievedChunk]:
        top_k = self._validate_before_retrieve(query, k)
        assert self._bm25 is not None

        tokenized_query = _tokenize_for_bm25(query)
        scores = np.asarray(self._bm25.get_scores(tokenized_query), dtype=np.float32)

        top_indices = np.argsort(scores)[::-1][:top_k]
        return [
            RetrievedChunk(
                chunk=self._chunks[int(idx)],
                score=float(max(0.0, scores[int(idx)])),
                rank=rank,
            )
            for rank, idx in enumerate(top_indices, start=1)
        ]


class DenseRetriever(BaseRetriever):
    """Semantic retriever powered by a CPU SentenceTransformer model with caching."""

    name: str = "dense"

    def __init__(
        self,
        model_name: str = DEFAULT_CONFIG.dense_model_name,
        cache_dir: Path | str | None = None,
        use_cache: bool = True,
        batch_size: int = 32,
        model: Any = None,
    ) -> None:
        """Initialize the dense bi-encoder retriever.

        Args:
            model_name: Hugging Face sentence-transformer model name.
            cache_dir: Directory for storing `.npy` embedding caches on disk.
                Defaults to `<project_root>/.cache/embeddings`.
            use_cache: Enable in-memory and on-disk embedding caching.
            batch_size: Encoding batch size for CPU inference.
            model: Optional pre-loaded encoder instance (useful for testing/UI caching).
        """
        super().__init__()
        self.model_name = model_name
        self.use_cache = use_cache
        self.batch_size = batch_size
        self.cache_dir = (
            Path(cache_dir)
            if cache_dir is not None
            else DEFAULT_CONFIG.project_root / ".cache" / "embeddings"
        )
        self._model = model
        self._embeddings: np.ndarray | None = None
        self._memory_cache: dict[str, np.ndarray] = {}

    def _get_model(self) -> Any:
        """Lazily load SentenceTransformer on CPU to avoid unnecessary startup cost."""
        if self._model is None:
            from sentence_transformers import SentenceTransformer

            logger.info("Loading dense embedding model '%s' on CPU...", self.model_name)
            self._model = SentenceTransformer(self.model_name, device="cpu")
        return self._model

    def _corpus_cache_key(self, texts: Sequence[str]) -> str:
        """Compute a deterministic SHA-256 fingerprint for model + chunk texts."""
        hasher = hashlib.sha256()
        hasher.update(self.model_name.encode("utf-8"))
        for text in texts:
            hasher.update(b"\x00")
            hasher.update(text.encode("utf-8"))
        return hasher.hexdigest()[:24]

    def _encode_texts(self, texts: Sequence[str]) -> np.ndarray:
        """Encode texts into L2-normalized float32 embeddings on CPU."""
        model = self._get_model()
        embeddings = model.encode(
            list(texts),
            batch_size=self.batch_size,
            show_progress_bar=False,
            convert_to_numpy=True,
            normalize_embeddings=True,
        )
        arr = np.asarray(embeddings, dtype=np.float32)
        # Ensure L2 normalization even if a custom/mock encoder skips normalize_embeddings.
        norms = np.linalg.norm(arr, axis=1, keepdims=True)
        norms = np.where(norms == 0, 1.0, norms)
        return arr / norms

    def fit(self, chunks: Sequence[TextChunk]) -> DenseRetriever:
        self._chunks = self._validate_before_fit(chunks)
        texts = [c.text for c in self._chunks]
        cache_key = self._corpus_cache_key(texts)

        if self.use_cache and cache_key in self._memory_cache:
            self._embeddings = self._memory_cache[cache_key]
            self._is_fitted = True
            logger.info(
                "DenseRetriever loaded %d embeddings from in-memory cache.",
                len(self._chunks),
            )
            return self

        disk_cache_path = self.cache_dir / f"{cache_key}.npy"
        if self.use_cache and disk_cache_path.exists():
            cached = np.load(disk_cache_path)
            if cached.shape[0] == len(self._chunks):
                self._embeddings = cached
                self._memory_cache[cache_key] = cached
                self._is_fitted = True
                logger.info(
                    "DenseRetriever loaded %d embeddings from disk cache (%s).",
                    len(self._chunks),
                    disk_cache_path.name,
                )
                return self

        embeddings = self._encode_texts(texts)
        self._embeddings = embeddings
        self._is_fitted = True

        if self.use_cache:
            self._memory_cache[cache_key] = embeddings
            self.cache_dir.mkdir(parents=True, exist_ok=True)
            np.save(disk_cache_path, embeddings)
            logger.info(
                "DenseRetriever encoded %d chunks and cached embeddings to %s.",
                len(self._chunks),
                disk_cache_path.name,
            )
        else:
            logger.info("DenseRetriever encoded %d chunks (cache disabled).", len(self._chunks))

        return self

    def retrieve(
        self, query: str, k: int = DEFAULT_CONFIG.default_top_k
    ) -> list[RetrievedChunk]:
        top_k = self._validate_before_retrieve(query, k)
        assert self._embeddings is not None

        query_vec = self._encode_texts([query])[0]
        # Embeddings are L2-normalized, so dot product equals cosine similarity.
        scores = self._embeddings @ query_vec

        top_indices = np.argsort(scores)[::-1][:top_k]
        return [
            RetrievedChunk(
                chunk=self._chunks[int(idx)],
                score=float(max(0.0, scores[int(idx)])),
                rank=rank,
            )
            for rank, idx in enumerate(top_indices, start=1)
        ]


class HybridRetriever(BaseRetriever):
    """Combines BM25 (lexical) and Dense (semantic) via Reciprocal Rank Fusion."""

    name: str = "hybrid"

    def __init__(
        self,
        bm25_weight: float = 0.5,
        dense_weight: float = 0.5,
        rrf_k: int = 60,
        dense_model_name: str = DEFAULT_CONFIG.dense_model_name,
        dense_model: Any = None,
        cache_dir: Path | str | None = None,
        use_cache: bool = True,
    ) -> None:
        super().__init__()
        self.bm25_weight = bm25_weight
        self.dense_weight = dense_weight
        self.rrf_k = rrf_k
        self._bm25 = BM25Retriever()
        self._dense = DenseRetriever(
            model_name=dense_model_name,
            cache_dir=cache_dir,
            use_cache=use_cache,
            model=dense_model,
        )

    def fit(self, chunks: Sequence[TextChunk]) -> HybridRetriever:
        self._chunks = self._validate_before_fit(chunks)
        self._bm25.fit(self._chunks)
        self._dense.fit(self._chunks)
        self._is_fitted = True
        logger.info("HybridRetriever (BM25 + Dense RRF) fitted on %d chunks.", len(self._chunks))
        return self

    def retrieve(
        self, query: str, k: int = DEFAULT_CONFIG.default_top_k
    ) -> list[RetrievedChunk]:
        top_k = self._validate_before_retrieve(query, k)
        pool_k = len(self._chunks)

        bm25_hits = self._bm25.retrieve(query, k=pool_k)
        dense_hits = self._dense.retrieve(query, k=pool_k)

        rrf_scores: dict[str, float] = {}
        chunk_by_id: dict[str, TextChunk] = {}

        for hit in bm25_hits:
            cid = hit.chunk.chunk_id
            chunk_by_id[cid] = hit.chunk
            # Only reward BM25 matches with non-zero lexical overlap.
            if hit.score > 0.0:
                rrf_scores[cid] = rrf_scores.get(cid, 0.0) + (
                    self.bm25_weight / (self.rrf_k + hit.rank)
                )

        for hit in dense_hits:
            cid = hit.chunk.chunk_id
            chunk_by_id[cid] = hit.chunk
            rrf_scores[cid] = rrf_scores.get(cid, 0.0) + (
                self.dense_weight / (self.rrf_k + hit.rank)
            )

        # Normalize onto [0, 1] relative to the theoretical maximum rank-1 RRF score.
        max_possible = (self.bm25_weight + self.dense_weight) / (self.rrf_k + 1)
        sorted_ids = sorted(
            chunk_by_id.keys(),
            key=lambda cid: rrf_scores.get(cid, 0.0),
            reverse=True,
        )[:top_k]

        return [
            RetrievedChunk(
                chunk=chunk_by_id[cid],
                score=float(min(1.0, rrf_scores.get(cid, 0.0) / max_possible)),
                rank=rank,
            )
            for rank, cid in enumerate(sorted_ids, start=1)
        ]


class CrossEncoderReranker:
    """Lightweight CPU cross-encoder reranker for second-stage passage scoring."""

    def __init__(
        self,
        model_name: str = DEFAULT_CONFIG.reranker_model_name,
        model: Any = None,
    ) -> None:
        self.model_name = model_name
        self._model = model

    def _get_model(self) -> Any:
        if self._model is None:
            from sentence_transformers import CrossEncoder

            logger.info("Loading cross-encoder reranker '%s' on CPU...", self.model_name)
            self._model = CrossEncoder(self.model_name, device="cpu")
        return self._model

    def rerank(
        self,
        query: str,
        candidates: Sequence[RetrievedChunk],
        top_k: int,
    ) -> list[RetrievedChunk]:
        """Score `(query, chunk.text)` pairs jointly and return top_k reranked hits."""
        if not candidates or top_k <= 0:
            return []

        model = self._get_model()
        pairs = [(query, c.chunk.text) for c in candidates]
        raw_scores = np.asarray(model.predict(pairs), dtype=np.float32).ravel()

        # Map unbounded logit scores cleanly onto (0, 1) via sigmoid.
        probs = 1.0 / (1.0 + np.exp(-np.clip(raw_scores, -20.0, 20.0)))
        ranked_indices = np.argsort(probs)[::-1][: min(top_k, len(candidates))]

        return [
            RetrievedChunk(
                chunk=candidates[int(idx)].chunk,
                score=float(probs[int(idx)]),
                rank=rank,
            )
            for rank, idx in enumerate(ranked_indices, start=1)
        ]


RETRIEVER_REGISTRY: dict[str, type[BaseRetriever]] = {
    "tfidf": TFIDFRetriever,
    "bm25": BM25Retriever,
    "dense": DenseRetriever,
    "hybrid": HybridRetriever,
}


def create_retriever(retriever_type: str, **kwargs: Any) -> BaseRetriever:
    """Factory function to instantiate a retriever by name ('tfidf', 'bm25', 'dense', 'hybrid')."""
    key = retriever_type.strip().lower()
    if key not in RETRIEVER_REGISTRY:
        raise ValueError(
            f"Unknown retriever '{retriever_type}'. "
            f"Choose from: {', '.join(RETRIEVER_REGISTRY)}."
        )
    return RETRIEVER_REGISTRY[key](**kwargs)
