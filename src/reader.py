"""Extractive Question Answering Reader module using fine-tuned DistilBERT.

Loads the fine-tuned `AutoModelForQuestionAnswering` checkpoint from
`models/qa-finetuned/` (with optional fallback to the base pretrained model for
evaluation comparison). Handles long passages via sliding windows
(`max_length=256`, `doc_stride=128`), computes span confidence from softmax
probabilities over start and end token logits, tracks the `[CLS]` null-score
margin (`score_diff`), and supports optional PyTorch CPU INT8 quantization.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path

import torch
from transformers import AutoModelForQuestionAnswering, AutoTokenizer

from src.config import DEFAULT_CONFIG

logger = logging.getLogger(__name__)


@dataclass
class ReaderAnswer:
    """Single extractive answer returned by the neural QA reader."""

    text: str
    start_char: int
    end_char: int
    confidence: float
    model_source: str
    score_diff: float = 0.0


class QAReader:
    """Transformer-based extractive QA reader over candidate text passages."""

    def __init__(
        self,
        model_path: Path | str | None = None,
        use_pretrained_fallback: bool = False,
        max_length: int = DEFAULT_CONFIG.max_seq_length,
        doc_stride: int = DEFAULT_CONFIG.doc_stride,
        max_answer_length: int = 35,
        n_best_size: int = 20,
        device: str = "cpu",
        quantize_cpu: bool = False,
    ) -> None:
        """Initialize tokenizer and QA model weights.

        Args:
            model_path: Directory containing fine-tuned weights (defaults to
                `models/qa-finetuned/`).
            use_pretrained_fallback: If True, load the un-finetuned base model
                (`distilbert-base-uncased`) instead of fine-tuned weights, used
                as a baseline during evaluation.
            max_length: Maximum token length per sliding window.
            doc_stride: Token overlap between consecutive sliding windows.
            max_answer_length: Maximum allowed answer span length in tokens.
            n_best_size: Top-N start/end logit candidates to inspect per window.
            device: PyTorch device string ('cpu' by default).
            quantize_cpu: Apply PyTorch dynamic INT8 quantization to Linear layers
                when running on CPU for faster inference.
        """
        self.max_length = max_length
        self.doc_stride = doc_stride
        self.max_answer_length = max_answer_length
        self.n_best_size = n_best_size
        self.device = torch.device(device)

        resolved_dir = (
            Path(model_path) if model_path is not None else DEFAULT_CONFIG.finetuned_model_dir
        )

        if use_pretrained_fallback:
            model_id = DEFAULT_CONFIG.base_model_name
            self.model_source = f"pretrained:{model_id}"
            logger.info("Loading pretrained baseline QA model '%s'.", model_id)
        elif resolved_dir.exists() and (resolved_dir / "config.json").exists():
            model_id = str(resolved_dir)
            self.model_source = f"finetuned:{resolved_dir.name}"
            logger.info("Loading fine-tuned QA model from '%s'.", resolved_dir)
        else:
            model_id = DEFAULT_CONFIG.base_model_name
            self.model_source = f"fallback:{model_id}"
            logger.warning(
                "Fine-tuned model not found at '%s'. Falling back to '%s'. "
                "Run training/train.py to create fine-tuned weights.",
                resolved_dir,
                model_id,
            )

        self.tokenizer = AutoTokenizer.from_pretrained(model_id)
        self.model = AutoModelForQuestionAnswering.from_pretrained(model_id)
        self.model.to(self.device)
        self.model.eval()

        if quantize_cpu and self.device.type == "cpu":
            try:
                self.model = torch.ao.quantization.quantize_dynamic(
                    self.model, {torch.nn.Linear}, dtype=torch.qint8
                )
                self.model_source = f"{self.model_source}+int8"
                logger.info("Applied dynamic INT8 CPU quantization to QA reader.")
            except Exception as exc:  # noqa: BLE001
                logger.warning("Dynamic INT8 quantization skipped: %s", exc)

    def answer(self, question: str, context: str) -> ReaderAnswer:
        """Extract the highest-scoring answer span from `context` for `question`.

        Args:
            question: Natural-language user question.
            context: Candidate passage text (e.g., a retrieved TextChunk).

        Returns:
            ReaderAnswer containing verbatim extracted text, character offsets
            relative to `context`, softmax joint confidence in [0, 1],
            `[CLS]` logit margin (`score_diff`), and the model identifier.
        """
        if not question.strip() or not context.strip():
            return ReaderAnswer(
                text="",
                start_char=0,
                end_char=0,
                confidence=0.0,
                model_source=self.model_source,
                score_diff=0.0,
            )

        encoded = self.tokenizer(
            question.strip(),
            context,
            truncation="only_second",
            max_length=self.max_length,
            stride=self.doc_stride,
            return_overflowing_tokens=True,
            return_offsets_mapping=True,
            padding="max_length",
            return_tensors="pt",
        )

        offset_mapping = encoded.pop("offset_mapping").tolist()
        # Capture sequence_ids per window before moving tensors to the device.
        window_seq_ids = [
            encoded.sequence_ids(i) for i in range(len(offset_mapping))
        ]
        encoded.pop("overflow_to_sample_mapping", None)

        model_inputs = {k: v.to(self.device) for k, v in encoded.items()}

        with torch.no_grad():
            outputs = self.model(**model_inputs)
            start_logits_batch = outputs.start_logits.cpu()
            end_logits_batch = outputs.end_logits.cpu()

        best_confidence = -1.0
        best_start_char = 0
        best_end_char = 0
        best_score_diff = 0.0

        for win_idx, offsets in enumerate(offset_mapping):
            seq_ids = window_seq_ids[win_idx]
            context_indices = [i for i, sid in enumerate(seq_ids) if sid == 1]
            if not context_indices:
                continue

            start_logits = start_logits_batch[win_idx]
            end_logits = end_logits_batch[win_idx]
            cls_logit_score = float(start_logits[0].item() + end_logits[0].item())

            # Softmax over the full window includes [CLS], naturally lowering
            # confidence when the model prefers [CLS] (no-answer) over context tokens.
            start_probs = torch.softmax(start_logits, dim=-1)
            end_probs = torch.softmax(end_logits, dim=-1)

            top_starts = sorted(
                context_indices, key=lambda i: float(start_logits[i]), reverse=True
            )[: self.n_best_size]
            top_ends = sorted(
                context_indices, key=lambda i: float(end_logits[i]), reverse=True
            )[: self.n_best_size]

            for s_idx in top_starts:
                for e_idx in top_ends:
                    if e_idx < s_idx or (e_idx - s_idx + 1) > self.max_answer_length:
                        continue

                    s_char, _ = offsets[s_idx]
                    _, e_char = offsets[e_idx]
                    if e_char <= s_char:
                        continue

                    confidence = float(start_probs[s_idx].item() * end_probs[e_idx].item())
                    if confidence > best_confidence:
                        best_confidence = confidence
                        best_start_char = int(s_char)
                        best_end_char = int(e_char)
                        span_logit_score = float(
                            start_logits[s_idx].item() + end_logits[e_idx].item()
                        )
                        best_score_diff = span_logit_score - cls_logit_score

        if best_confidence < 0.0 or best_end_char <= best_start_char:
            return ReaderAnswer(
                text="",
                start_char=0,
                end_char=0,
                confidence=0.0,
                model_source=self.model_source,
                score_diff=0.0,
            )

        extracted_text = context[best_start_char:best_end_char].strip()
        # Adjust char offsets if leading/trailing whitespace was stripped.
        raw_slice = context[best_start_char:best_end_char]
        leading_ws = len(raw_slice) - len(raw_slice.lstrip())
        trailing_ws = len(raw_slice) - len(raw_slice.rstrip())
        adj_start = best_start_char + leading_ws
        adj_end = best_end_char - trailing_ws

        return ReaderAnswer(
            text=extracted_text,
            start_char=adj_start,
            end_char=adj_end,
            confidence=best_confidence,
            model_source=self.model_source,
            score_diff=best_score_diff,
        )
