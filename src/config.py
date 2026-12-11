"""Central configuration and logging setup for the QA system.

This module stores all project-wide paths, chunking defaults, retrieval
parameters, model identifiers, and a shared logging configuration so no
hardcoded paths or scattered print statements are needed across modules.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path


def get_project_root() -> Path:
    """Return the root directory of the qa-system project."""
    return Path(__file__).resolve().parent.parent


@dataclass(frozen=True)
class QAConfig:
    """Immutable configuration container for paths and pipeline hyperparameters."""

    # Project paths (resolved relative to qa-system/ using pathlib)
    project_root: Path = field(default_factory=get_project_root)
    raw_data_dir: Path = field(init=False)
    squad_subset_dir: Path = field(init=False)
    eval_data_dir: Path = field(init=False)
    finetuned_model_dir: Path = field(init=False)
    report_dir: Path = field(init=False)

    # Chunking parameters
    chunk_size: int = 200
    chunk_overlap: int = 50
    min_chunk_words: int = 10
    sentence_aware_chunking: bool = True

    # Retriever & reranker parameters
    default_retriever: str = "hybrid"
    default_top_k: int = 4
    dense_model_name: str = "sentence-transformers/all-MiniLM-L6-v2"
    reranker_model_name: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"
    reranker_candidate_pool: int = 10

    # Reader & training parameters
    base_model_name: str = "distilbert-base-uncased"
    max_seq_length: int = 256
    doc_stride: int = 128

    # Pipeline threshold for "No answer found"
    confidence_threshold: float = 0.15

    # Supported document formats
    supported_extensions: tuple[str, ...] = (".pdf", ".txt")

    def __post_init__(self) -> None:
        # Use object.__setattr__ because the dataclass is frozen.
        object.__setattr__(self, "raw_data_dir", self.project_root / "data" / "raw")
        object.__setattr__(
            self, "squad_subset_dir", self.project_root / "data" / "squad_subset"
        )
        object.__setattr__(self, "eval_data_dir", self.project_root / "data" / "eval")
        object.__setattr__(
            self, "finetuned_model_dir", self.project_root / "models" / "qa-finetuned"
        )
        object.__setattr__(self, "report_dir", self.project_root / "report")


def setup_logging(level: int = logging.INFO) -> logging.Logger:
    """Configure root logging with a clean timestamped format.

    Args:
        level: Logging threshold (default: logging.INFO).

    Returns:
        Configured package logger named 'qa_system'.
    """
    logging.basicConfig(
        level=level,
        format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )
    return logging.getLogger("qa_system")


# Default singleton config instance for convenient imports
DEFAULT_CONFIG = QAConfig()
