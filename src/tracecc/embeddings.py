"""Target-span embedding with Hugging Face transformer models."""

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Protocol

import numpy as np
import torch
from transformers import AutoModel, AutoTokenizer

from tracecc.text import TextSpan

DEFAULT_MODEL = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
DEFAULT_MAX_LENGTH = 128


class TokenizerLike(Protocol):
    """Minimal tokenizer interface used by centered target slicing."""

    @property
    def pad_token_id(self) -> int | None: ...

    def __call__(self, text: str, **kwargs: object) -> dict[str, Any]: ...


@dataclass(frozen=True)
class WordTokenMapping:
    """Mapping from a source word/span to tokenizer token ids."""

    word: str
    char_span: tuple[int, int]
    token_ids: list[int]


@dataclass(frozen=True)
class OccurrenceContext:
    """Text context and database metadata for one occurrence."""

    occurrence_id: str
    document_id: str
    concept_id: str
    timestamp: object
    text: str
    target_span: TextSpan


@dataclass(frozen=True)
class TokenWindowContext:
    """One occurrence assigned to a shared, already-tokenized model window."""

    occurrence_id: str
    document_id: str
    concept_id: str
    timestamp: object
    window_id: int
    input_ids: list[int]
    attention_mask: list[int]
    target_token_ids: list[int]
    token_type_ids: list[int] | None = None


@dataclass(frozen=True)
class CenteredTokenSlice:
    """Tokenizer output sliced around a target span and padded to max length."""

    input_ids: list[int]
    attention_mask: list[int]
    offset_mapping: list[tuple[int, int]]
    target_token_ids: list[int]
    token_type_ids: list[int] | None = None


def get_word_token_mapping(
    text: str,
    offsets_mapping: Sequence[tuple[int, int]],
    span: TextSpan,
) -> WordTokenMapping | None:
    """Map one source character span to overlapping tokenizer token ids."""
    token_ids: list[int] = []
    for index, (token_start, token_end) in enumerate(offsets_mapping):
        if token_start == token_end == 0:
            continue
        if token_start < span.end and token_end > span.start:
            token_ids.append(index)
        elif token_start >= span.end:
            break
    if not token_ids:
        return None
    return WordTokenMapping(
        word=text[span.start : span.end],
        char_span=(span.start, span.end),
        token_ids=token_ids,
    )


def l2_normalize(vector: np.ndarray) -> np.ndarray:
    """Return an L2-normalized float vector."""
    norm = float(np.linalg.norm(vector))
    if norm == 0.0:
        return vector.astype(float)
    return (vector / norm).astype(float)


def starts_at_word_boundary(text: str, offset: tuple[int, int]) -> bool:
    """Return whether a token offset starts at a whitespace-delimited word boundary."""
    start, end = offset
    if start == end == 0:
        return False
    return start == 0 or text[start - 1].isspace()


def word_aligned_slice_start(
    text: str,
    offsets: Sequence[tuple[int, int]],
    *,
    desired_start: int,
    target_start: int,
    target_end: int,
    max_length: int,
    token_count: int,
) -> int:
    """Choose a fixed-width token-slice start aligned to a source word boundary."""
    lower_bound = max(0, target_end - max_length)
    upper_bound = min(desired_start, target_start, token_count - max_length)
    if upper_bound < lower_bound:
        return max(0, min(desired_start, token_count - max_length))

    for index in range(upper_bound, lower_bound - 1, -1):
        if index == 0 or starts_at_word_boundary(text, offsets[index]):
            return index
    return max(0, min(desired_start, token_count - max_length))


def centered_token_slice(
    text: str,
    span: TextSpan,
    *,
    tokenizer: TokenizerLike,
    max_length: int,
) -> CenteredTokenSlice | str:
    """Tokenize text and take a fixed-width token slice centered on the target."""
    encoded = tokenizer(
        text,
        padding=False,
        truncation=False,
        return_offsets_mapping=True,
    )
    offsets: list[tuple[int, int]] = [
        (int(start), int(end)) for start, end in encoded["offset_mapping"]
    ]
    mapping = get_word_token_mapping(text, offsets, span)
    if mapping is None:
        return "target span did not map to tokenizer subtokens"

    input_ids = [int(value) for value in encoded["input_ids"]]
    attention_mask = [int(value) for value in encoded["attention_mask"]]
    token_type_ids = (
        [int(value) for value in encoded["token_type_ids"]] if "token_type_ids" in encoded else None
    )

    target_start = min(mapping.token_ids)
    target_end = max(mapping.token_ids) + 1
    if len(input_ids) > max_length:
        target_center = (target_start + target_end) // 2
        desired_start = target_center - (max_length // 2)
        desired_start = max(0, min(desired_start, len(input_ids) - max_length))
        start = word_aligned_slice_start(
            text,
            offsets,
            desired_start=desired_start,
            target_start=target_start,
            target_end=target_end,
            max_length=max_length,
            token_count=len(input_ids),
        )
        end = start + max_length
    else:
        start = 0
        end = len(input_ids)

    sliced_target_ids = [index - start for index in mapping.token_ids if start <= index < end]
    if len(sliced_target_ids) != len(mapping.token_ids):
        return "target span did not fit inside centered tokenizer slice"

    sliced_input_ids = input_ids[start:end]
    sliced_attention_mask = attention_mask[start:end]
    sliced_offsets = offsets[start:end]
    sliced_token_type_ids = token_type_ids[start:end] if token_type_ids is not None else None

    pad_length = max_length - len(sliced_input_ids)
    if pad_length > 0:
        pad_token_id = getattr(tokenizer, "pad_token_id", 0) or 0
        sliced_input_ids.extend([int(pad_token_id)] * pad_length)
        sliced_attention_mask.extend([0] * pad_length)
        sliced_offsets.extend([(0, 0)] * pad_length)
        if sliced_token_type_ids is not None:
            sliced_token_type_ids.extend([0] * pad_length)

    return CenteredTokenSlice(
        input_ids=sliced_input_ids,
        attention_mask=sliced_attention_mask,
        offset_mapping=sliced_offsets,
        target_token_ids=sliced_target_ids,
        token_type_ids=sliced_token_type_ids,
    )


class TransformerSpanEmbedder:
    """Embed target spans by averaging final-layer overlapping subtokens."""

    def __init__(
        self,
        model_name: str = DEFAULT_MODEL,
        *,
        device: str | None = None,
        local_files_only: bool = False,
        max_length: int = DEFAULT_MAX_LENGTH,
        dtype: str = "float32",
    ) -> None:
        self.model_name = model_name
        self.max_length = max_length
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.dtype = dtype
        self.torch_dtype = _torch_dtype(dtype)
        self.tokenizer = AutoTokenizer.from_pretrained(
            model_name,
            use_fast=True,
            local_files_only=local_files_only,
        )
        self.model = AutoModel.from_pretrained(
            model_name,
            local_files_only=local_files_only,
            torch_dtype=self.torch_dtype,
        )
        self.model.to(self.device)
        self.model.eval()

    def encode(
        self,
        contexts: Sequence[OccurrenceContext],
    ) -> tuple[list[list[float]], list[str | None]]:
        """Embed a batch of occurrence contexts."""
        if not contexts:
            return [], []

        vectors: list[list[float]] = [[] for _ in contexts]
        failures: list[str | None] = [None for _ in contexts]
        token_slices: list[CenteredTokenSlice] = []
        context_indexes: list[int] = []
        for index, context in enumerate(contexts):
            token_slice = centered_token_slice(
                context.text,
                context.target_span,
                tokenizer=self.tokenizer,
                max_length=self.max_length,
            )
            if isinstance(token_slice, str):
                failures[index] = token_slice
                continue
            token_slices.append(token_slice)
            context_indexes.append(index)

        if not token_slices:
            return vectors, failures

        model_inputs = {
            "input_ids": torch.tensor(
                [token_slice.input_ids for token_slice in token_slices],
                dtype=torch.long,
                device=self.device,
            ),
            "attention_mask": torch.tensor(
                [token_slice.attention_mask for token_slice in token_slices],
                dtype=torch.long,
                device=self.device,
            ),
        }
        if token_slices[0].token_type_ids is not None:
            model_inputs["token_type_ids"] = torch.tensor(
                [
                    token_slice.token_type_ids
                    for token_slice in token_slices
                    if token_slice.token_type_ids is not None
                ],
                dtype=torch.long,
                device=self.device,
            )

        with torch.inference_mode():
            if self.device == "cuda" and self.torch_dtype is not None:
                with torch.autocast(device_type="cuda", dtype=self.torch_dtype):
                    output = self.model(**model_inputs)
            else:
                output = self.model(**model_inputs)
        hidden = output.last_hidden_state
        if hasattr(hidden, "float"):
            hidden_states = hidden.float().cpu().numpy()
        else:
            hidden_states = hidden.detach().cpu().numpy()

        for row_index, token_slice in enumerate(token_slices):
            context_index = context_indexes[row_index]
            pooled = hidden_states[row_index, token_slice.target_token_ids, :].mean(axis=0)
            vectors[context_index] = l2_normalize(pooled).tolist()
        return vectors, failures

    def encode_token_windows(
        self,
        contexts: Sequence[TokenWindowContext],
    ) -> tuple[list[list[float]], list[str | None]]:
        """Encode each shared token window once and pool all assigned targets."""
        if not contexts:
            return [], []

        windows: dict[int, TokenWindowContext] = {}
        for context in contexts:
            existing = windows.setdefault(context.window_id, context)
            if (
                existing.input_ids != context.input_ids
                or existing.attention_mask != context.attention_mask
                or existing.token_type_ids != context.token_type_ids
            ):
                raise ValueError(f"inconsistent prepared window {context.window_id}")

        ordered_windows = list(windows.values())
        model_inputs = {
            "input_ids": torch.tensor(
                [window.input_ids for window in ordered_windows],
                dtype=torch.long,
                device=self.device,
            ),
            "attention_mask": torch.tensor(
                [window.attention_mask for window in ordered_windows],
                dtype=torch.long,
                device=self.device,
            ),
        }
        if ordered_windows[0].token_type_ids is not None:
            model_inputs["token_type_ids"] = torch.tensor(
                [window.token_type_ids for window in ordered_windows],
                dtype=torch.long,
                device=self.device,
            )

        with torch.inference_mode():
            if self.device == "cuda" and self.torch_dtype is not None:
                with torch.autocast(device_type="cuda", dtype=self.torch_dtype):
                    output = self.model(**model_inputs)
            else:
                output = self.model(**model_inputs)
        hidden = output.last_hidden_state.float().cpu().numpy()
        window_rows = {window.window_id: index for index, window in enumerate(ordered_windows)}

        vectors: list[list[float]] = []
        failures: list[str | None] = []
        for context in contexts:
            if not context.target_token_ids:
                vectors.append([])
                failures.append("target span did not map to tokenizer subtokens")
                continue
            pooled = hidden[
                window_rows[context.window_id], context.target_token_ids, :
            ].mean(axis=0)
            vectors.append(l2_normalize(pooled).tolist())
            failures.append(None)
        return vectors, failures


def _torch_dtype(dtype: str) -> torch.dtype | None:
    if dtype == "float32":
        return None
    if dtype == "float16":
        return torch.float16
    if dtype == "bfloat16":
        return torch.bfloat16
    raise ValueError("dtype must be float32, float16, or bfloat16")
