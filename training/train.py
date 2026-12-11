"""Fine-tune an extractive QA reader (DistilBERT/BERT/RoBERTa) on SQuAD v1.1 or v2.0.

Configured for CPU-only laptops (small sequence length, batch size 8, gradient
accumulation, step-based checkpoints for resume) while automatically accelerating
on CUDA GPUs if run on Google Colab without any code edits.

Usage (from qa-system/):
    # Quick 500-sample smoke test (~1 epoch):
    python training/train.py --quick

    # Full lightweight training (8,000 train / 1,000 val, 2 epochs):
    python training/train.py

    # Higher-accuracy SQuAD v2.0 training (ideal on Google Colab T4 GPU):
    python training/train.py --dataset-version v2 --train-size 30000 --val-size 3000 --epochs 3

    # Resume from the latest saved checkpoint after interruption:
    python training/train.py --resume
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import os
import sys
import time
from pathlib import Path
from typing import Any

# Prevent Hugging Face tokenizer fork warnings on Linux / Google Colab.
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

# Ensure qa-system/ is importable regardless of current working directory.
_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

import torch
from transformers import (
    AutoModelForQuestionAnswering,
    AutoTokenizer,
    DefaultDataCollator,
    Trainer,
    TrainerCallback,
    TrainerControl,
    TrainerState,
    TrainingArguments,
)
from transformers.trainer_utils import get_last_checkpoint

from src.config import DEFAULT_CONFIG, setup_logging
from training.prepare_data import load_squad_subset, tokenize_squad_subset

logger = logging.getLogger(__name__)


class LossLoggingCallback(TrainerCallback):
    """Logs training and evaluation loss cleanly through Python's logging module."""

    def on_log(
        self,
        args: TrainingArguments,
        state: TrainerState,
        control: TrainerControl,
        logs: dict[str, Any] | None = None,
        **kwargs: Any,
    ) -> None:
        if not logs:
            return
        if "loss" in logs:
            logger.info(
                "Step %d/%d | train_loss=%.4f | lr=%.2e",
                state.global_step,
                state.max_steps,
                logs["loss"],
                logs.get("learning_rate", args.learning_rate),
            )
        if "eval_loss" in logs:
            logger.info(
                "Epoch %.2f | eval_loss=%.4f",
                logs.get("epoch", state.epoch or 0.0),
                logs["eval_loss"],
            )


def estimate_training_time(
    num_train_features: int,
    batch_size: int,
    grad_accum_steps: int,
    epochs: int,
    has_cuda: bool,
) -> tuple[int, float]:
    """Return (total_optimizer_steps, rough_estimated_minutes) for user visibility."""
    steps_per_epoch = max(1, math.ceil(num_train_features / (batch_size * grad_accum_steps)))
    total_steps = steps_per_epoch * epochs

    # Conservative empirical per-step estimates for DistilBERT (seq_len=256).
    seconds_per_step = (0.06 if has_cuda else 1.4) * grad_accum_steps
    estimated_minutes = (total_steps * seconds_per_step) / 60.0
    return total_steps, estimated_minutes


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Fine-tune a Transformer QA reader on a SQuAD v1.1 or v2.0 subset."
    )
    parser.add_argument(
        "--quick",
        action="store_true",
        help="Run a fast 500-train / 100-val smoke test (1 epoch).",
    )
    parser.add_argument(
        "--base-model",
        type=str,
        default=DEFAULT_CONFIG.base_model_name,
        help="Pretrained Hugging Face encoder (e.g. distilbert-base-uncased, bert-base-uncased).",
    )
    parser.add_argument(
        "--dataset-version",
        type=str,
        default="v1",
        choices=["v1", "v2"],
        help="SQuAD version: 'v1' (answerable) or 'v2' (answerable + unanswerable).",
    )
    parser.add_argument("--train-size", type=int, default=8000, help="Train sample count.")
    parser.add_argument("--val-size", type=int, default=1000, help="Validation sample count.")
    parser.add_argument("--epochs", type=int, default=2, help="Number of training epochs.")
    parser.add_argument("--batch-size", type=int, default=8, help="Per-device batch size.")
    parser.add_argument(
        "--grad-accum",
        type=int,
        default=2,
        help="Gradient accumulation steps (effective batch = batch_size * grad_accum).",
    )
    parser.add_argument("--lr", type=float, default=3e-5, help="AdamW learning rate.")
    parser.add_argument(
        "--max-length",
        type=int,
        default=DEFAULT_CONFIG.max_seq_length,
        help="Tokenizer max sequence length.",
    )
    parser.add_argument(
        "--doc-stride",
        type=int,
        default=DEFAULT_CONFIG.doc_stride,
        help="Sliding window stride for long contexts.",
    )
    parser.add_argument(
        "--save-steps",
        type=int,
        default=200,
        help="Save a resumable checkpoint every N optimizer steps.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_CONFIG.finetuned_model_dir,
        help="Directory to save the final fine-tuned model and tokenizer.",
    )
    parser.add_argument(
        "--checkpoint-dir",
        type=Path,
        default=DEFAULT_CONFIG.project_root / "models" / "checkpoints",
        help="Directory for intermediate step checkpoints.",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Resume training from the latest checkpoint in --checkpoint-dir.",
    )
    parser.add_argument("--seed", type=int, default=42, help="Random seed.")
    return parser.parse_args()


def main() -> None:
    setup_logging()
    args = parse_args()

    # Override defaults for --quick smoke testing.
    if args.quick:
        args.train_size = 500
        args.val_size = 100
        args.epochs = 1
        args.save_steps = 25
        logger.info("Running in --quick smoke-test mode (500 train / 100 val, 1 epoch).")

    has_cuda = torch.cuda.is_available()
    device_label = torch.cuda.get_device_name(0) if has_cuda else "CPU"
    logger.info("Compute device detected: %s", device_label)

    # 1. Load SQuAD subset and tokenize with offset mappings.
    subset = load_squad_subset(
        train_size=args.train_size,
        val_size=args.val_size,
        seed=args.seed,
        dataset_version=args.dataset_version,
    )
    tokenizer = AutoTokenizer.from_pretrained(args.base_model)
    tokenized = tokenize_squad_subset(
        subset,
        tokenizer=tokenizer,
        max_length=args.max_length,
        doc_stride=args.doc_stride,
    )

    num_train_features = len(tokenized["train"])
    num_val_features = len(tokenized["validation"])
    total_steps, est_minutes = estimate_training_time(
        num_train_features=num_train_features,
        batch_size=args.batch_size,
        grad_accum_steps=args.grad_accum,
        epochs=args.epochs,
        has_cuda=has_cuda,
    )

    logger.info("=== Training Plan ===")
    logger.info("Base model / Dataset: %s / SQuAD %s", args.base_model, args.dataset_version)
    logger.info("Train features      : %d (from %d examples)", num_train_features, args.train_size)
    logger.info("Validation features : %d (from %d examples)", num_val_features, args.val_size)
    logger.info(
        "Batch / GradAccum   : %d x %d (effective=%d)",
        args.batch_size,
        args.grad_accum,
        args.batch_size * args.grad_accum,
    )
    logger.info("Epochs / Total steps: %d / %d", args.epochs, total_steps)
    logger.info("Estimated duration  : ~%.1f min on %s", est_minutes, device_label)

    # 2. Load pretrained encoder with a fresh QA span classification head.
    model = AutoModelForQuestionAnswering.from_pretrained(args.base_model)

    args.checkpoint_dir.mkdir(parents=True, exist_ok=True)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    logging_steps = 10 if args.quick else 50
    training_args = TrainingArguments(
        output_dir=str(args.checkpoint_dir),
        eval_strategy="epoch",
        save_strategy="steps",
        save_steps=args.save_steps,
        save_total_limit=2,
        learning_rate=args.lr,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        num_train_epochs=args.epochs,
        weight_decay=0.01,
        warmup_ratio=0.1,
        logging_strategy="steps",
        logging_steps=logging_steps,
        fp16=has_cuda,
        dataloader_pin_memory=has_cuda,
        dataloader_num_workers=0,
        seed=args.seed,
        # Disable external experiment trackers (e.g., W&B) so Colab/local runs stay offline-safe.
        report_to="none",
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=tokenized["train"],
        eval_dataset=tokenized["validation"],
        tokenizer=tokenizer,
        data_collator=DefaultDataCollator(),
        callbacks=[LossLoggingCallback()],
    )

    resume_checkpoint: str | None = None
    if args.resume:
        last_ckpt = get_last_checkpoint(str(args.checkpoint_dir))
        if last_ckpt is not None:
            resume_checkpoint = last_ckpt
            logger.info("Resuming training from checkpoint: %s", resume_checkpoint)
        else:
            logger.warning(
                "No checkpoint found in '%s'; starting fresh training run.",
                args.checkpoint_dir,
            )

    # 3. Train and evaluate.
    start_time = time.perf_counter()
    train_result = trainer.train(resume_from_checkpoint=resume_checkpoint)
    elapsed_seconds = time.perf_counter() - start_time

    eval_metrics = trainer.evaluate()

    # 4. Save clean final model and tokenizer to models/qa-finetuned/.
    trainer.save_model(str(args.output_dir))
    tokenizer.save_pretrained(str(args.output_dir))

    summary = {
        "base_model": args.base_model,
        "dataset_version": args.dataset_version,
        "quick_mode": args.quick,
        "train_examples": args.train_size,
        "val_examples": args.val_size,
        "train_features": num_train_features,
        "val_features": num_val_features,
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "grad_accum": args.grad_accum,
        "learning_rate": args.lr,
        "max_length": args.max_length,
        "doc_stride": args.doc_stride,
        "device": device_label,
        "elapsed_minutes": round(elapsed_seconds / 60.0, 2),
        "train_loss": round(float(train_result.training_loss), 4),
        "eval_loss": round(float(eval_metrics.get("eval_loss", 0.0)), 4),
    }

    summary_path = args.output_dir / "training_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    logger.info("=== Training Complete ===")
    logger.info("Elapsed time        : %.2f minutes", summary["elapsed_minutes"])
    logger.info("Final train loss    : %.4f", summary["train_loss"])
    logger.info("Validation eval loss: %.4f", summary["eval_loss"])
    logger.info("Saved model & tokenizer to '%s'.", args.output_dir)


if __name__ == "__main__":
    main()
