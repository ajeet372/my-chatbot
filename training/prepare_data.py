"""SQuAD v1.1 / v2.0 subset preparation and tokenization for extractive QA training.

Downloads SQuAD v1.1 (`squad`) or SQuAD v2.0 (`squad_v2`) via Hugging Face
`datasets`, samples a configurable train/validation subset (default: 8,000 train
/ 1,000 validation), maps character-level answer offsets into token start/end
indices, and handles long contexts via sliding windows (`max_length=256`,
`doc_stride=128`). Unanswerable questions in SQuAD v2.0 map to `[CLS]` (0).

Usage (from qa-system/):
    python training/prepare_data.py
    python training/prepare_data.py --dataset-version v2 --train-size 20000 --val-size 2000
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path
from typing import Any

# Ensure qa-system/ is on sys.path when executed directly (local or Google Colab).
_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from datasets import Dataset, DatasetDict, load_dataset, load_from_disk
from transformers import AutoTokenizer, PreTrainedTokenizerBase

from src.config import DEFAULT_CONFIG, setup_logging

logger = logging.getLogger(__name__)

DATASET_HUB_MAP: dict[str, str] = {
    "v1": "squad",
    "v2": "squad_v2",
}


def load_squad_subset(
    train_size: int = 8000,
    val_size: int = 1000,
    seed: int = 42,
    save_dir: Path | str | None = None,
    force_rebuild: bool = False,
    dataset_version: str = "v1",
) -> DatasetDict:
    """Load SQuAD v1.1 or v2.0 and return a shuffled subset of train and val splits.

    Caches subsets on disk using `raw_t{train}_v{val}_s{seed}` for v1 (preserving
    existing caches) or `raw_v2_t{train}_v{val}_s{seed}` for v2.
    """
    if dataset_version not in DATASET_HUB_MAP:
        raise ValueError(
            f"Unsupported dataset_version '{dataset_version}'. Use 'v1' or 'v2'."
        )

    target_dir = Path(save_dir) if save_dir is not None else DEFAULT_CONFIG.squad_subset_dir
    prefix = "raw" if dataset_version == "v1" else f"raw_{dataset_version}"
    raw_cache_dir = target_dir / f"{prefix}_t{train_size}_v{val_size}_s{seed}"

    if not force_rebuild and raw_cache_dir.exists():
        logger.info("Loading cached SQuAD %s subset from '%s'.", dataset_version, raw_cache_dir)
        cached = load_from_disk(str(raw_cache_dir))
        assert isinstance(cached, DatasetDict)
        return cached

    hub_name = DATASET_HUB_MAP[dataset_version]
    logger.info("Downloading/loading '%s' from Hugging Face datasets...", hub_name)
    dataset = load_dataset(hub_name)

    train_full: Dataset = dataset["train"].shuffle(seed=seed)
    val_full: Dataset = dataset["validation"].shuffle(seed=seed)

    actual_train = min(train_size, len(train_full))
    actual_val = min(val_size, len(val_full))

    subset = DatasetDict(
        {
            "train": train_full.select(range(actual_train)),
            "validation": val_full.select(range(actual_val)),
        }
    )

    target_dir.mkdir(parents=True, exist_ok=True)
    subset.save_to_disk(str(raw_cache_dir))
    logger.info(
        "Saved SQuAD %s subset (train=%d, validation=%d) to '%s'.",
        dataset_version,
        actual_train,
        actual_val,
        raw_cache_dir,
    )
    return subset


def prepare_train_features(
    examples: dict[str, list[Any]],
    tokenizer: PreTrainedTokenizerBase,
    max_length: int = DEFAULT_CONFIG.max_seq_length,
    doc_stride: int = DEFAULT_CONFIG.doc_stride,
) -> dict[str, list[Any]]:
    """Tokenize QA pairs and map answer character spans to token start/end positions.

    Long contexts exceeding `max_length` are split into overlapping chunks using
    `doc_stride`. If an answer span falls outside a chunk's window (or the
    question is unanswerable in SQuAD v2.0), both start and end labels are set
    to the `[CLS]` token index (0).
    """
    questions = [q.strip() for q in examples["question"]]
    tokenized = tokenizer(
        questions,
        examples["context"],
        truncation="only_second",
        max_length=max_length,
        stride=doc_stride,
        return_overflowing_tokens=True,
        return_offsets_mapping=True,
        padding="max_length",
    )

    sample_mapping = tokenized.pop("overflow_to_sample_mapping")
    offset_mapping = tokenized.pop("offset_mapping")

    start_positions: list[int] = []
    end_positions: list[int] = []

    for feature_idx, offsets in enumerate(offset_mapping):
        input_ids = tokenized["input_ids"][feature_idx]
        cls_index = input_ids.index(tokenizer.cls_token_id)

        # sequence_ids marks 0 for question tokens, 1 for context tokens, None for special/pad.
        sequence_ids = tokenized.sequence_ids(feature_idx)
        sample_idx = sample_mapping[feature_idx]
        answers = examples["answers"][sample_idx]

        if len(answers["answer_start"]) == 0:
            start_positions.append(cls_index)
            end_positions.append(cls_index)
            continue

        start_char = answers["answer_start"][0]
        end_char = start_char + len(answers["text"][0])

        # Locate the first and last token indices belonging to the context sequence.
        token_start_index = 0
        while token_start_index < len(sequence_ids) and sequence_ids[token_start_index] != 1:
            token_start_index += 1

        token_end_index = len(input_ids) - 1
        while token_end_index >= 0 and sequence_ids[token_end_index] != 1:
            token_end_index -= 1

        # If the answer is not completely inside this context window, label with CLS.
        if not (
            token_start_index <= token_end_index
            and offsets[token_start_index][0] <= start_char
            and offsets[token_end_index][1] >= end_char
        ):
            start_positions.append(cls_index)
            end_positions.append(cls_index)
        else:
            # Walk inward from context boundaries to find exact start and end tokens.
            while (
                token_start_index <= token_end_index
                and offsets[token_start_index][0] <= start_char
            ):
                token_start_index += 1
            start_positions.append(token_start_index - 1)

            while (
                token_end_index >= 0
                and sequence_ids[token_end_index] == 1
                and offsets[token_end_index][1] >= end_char
            ):
                token_end_index -= 1
            end_positions.append(token_end_index + 1)

    tokenized["start_positions"] = start_positions
    tokenized["end_positions"] = end_positions
    return tokenized


def tokenize_squad_subset(
    subset: DatasetDict,
    tokenizer: PreTrainedTokenizerBase,
    max_length: int = DEFAULT_CONFIG.max_seq_length,
    doc_stride: int = DEFAULT_CONFIG.doc_stride,
) -> DatasetDict:
    """Tokenize both train and validation splits for Hugging Face Trainer."""
    tokenized_splits = DatasetDict()
    for split_name in ("train", "validation"):
        tokenized_splits[split_name] = subset[split_name].map(
            lambda batch: prepare_train_features(
                batch,
                tokenizer=tokenizer,
                max_length=max_length,
                doc_stride=doc_stride,
            ),
            batched=True,
            remove_columns=subset[split_name].column_names,
            desc=f"Tokenizing {split_name} split",
        )
    return tokenized_splits


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Prepare and tokenize a SQuAD subset for extractive QA training."
    )
    parser.add_argument(
        "--dataset-version",
        type=str,
        default="v1",
        choices=["v1", "v2"],
        help="SQuAD version: 'v1' (answerable only) or 'v2' (includes unanswerable).",
    )
    parser.add_argument("--train-size", type=int, default=8000, help="Number of train examples.")
    parser.add_argument("--val-size", type=int, default=1000, help="Number of validation examples.")
    parser.add_argument("--seed", type=int, default=42, help="Random shuffle seed.")
    parser.add_argument(
        "--model-name",
        type=str,
        default=DEFAULT_CONFIG.base_model_name,
        help="Tokenizer base model name.",
    )
    parser.add_argument(
        "--max-length",
        type=int,
        default=DEFAULT_CONFIG.max_seq_length,
        help="Maximum sequence length per window.",
    )
    parser.add_argument(
        "--doc-stride",
        type=int,
        default=DEFAULT_CONFIG.doc_stride,
        help="Sliding window overlap between chunks.",
    )
    parser.add_argument(
        "--force-rebuild",
        action="store_true",
        help="Rebuild subset even if cached on disk.",
    )
    return parser.parse_args()


def main() -> None:
    setup_logging()
    args = parse_args()

    subset = load_squad_subset(
        train_size=args.train_size,
        val_size=args.val_size,
        seed=args.seed,
        force_rebuild=args.force_rebuild,
        dataset_version=args.dataset_version,
    )
    tokenizer = AutoTokenizer.from_pretrained(args.model_name)
    tokenized = tokenize_squad_subset(
        subset,
        tokenizer=tokenizer,
        max_length=args.max_length,
        doc_stride=args.doc_stride,
    )

    out_dir = (
        DEFAULT_CONFIG.squad_subset_dir
        / f"tokenized_{args.dataset_version}_t{args.train_size}_v{args.val_size}"
    )
    tokenized.save_to_disk(str(out_dir))
    logger.info(
        "Tokenized features ready: train=%d windows, validation=%d windows (saved to %s).",
        len(tokenized["train"]),
        len(tokenized["validation"]),
        out_dir,
    )


if __name__ == "__main__":
    main()
