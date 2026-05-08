"""Target-span embedding with Hugging Face transformer models."""

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

import duckdb
import numpy as np
import pandas as pd
import torch
from transformers import AutoModel, AutoTokenizer

from tracecc.progress import progress_iter, progress_message
from tracecc.text import TextSpan, context_slice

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


def _torch_dtype(dtype: str) -> torch.dtype | None:
    if dtype == "float32":
        return None
    if dtype == "float16":
        return torch.float16
    if dtype == "bfloat16":
        return torch.bfloat16
    raise ValueError("dtype must be float32, float16, or bfloat16")


def occurrence_contexts(
    connection: duckdb.DuckDBPyConnection,
    *,
    context_tokens: int,
    show_progress: bool = False,
) -> list[OccurrenceContext]:
    """Load unembedded occurrence contexts from DuckDB."""
    progress_message("Loading unembedded occurrence rows...", enabled=show_progress)
    rows = connection.execute(
        """
        SELECT
            o.occurrence_id,
            o.document_id,
            o.concept_id,
            o.timestamp,
            d.text,
            o.char_start,
            o.char_end
        FROM occurrences o
        JOIN documents d ON d.document_id = o.document_id
        LEFT JOIN vectors v ON v.occurrence_id = o.occurrence_id
        WHERE v.occurrence_id IS NULL
        ORDER BY o.occurrence_id
        """
    ).fetchall()
    progress_message(f"Preparing {len(rows)} embedding contexts...", enabled=show_progress)
    contexts: list[OccurrenceContext] = []
    context_rows = progress_iter(
        rows,
        enabled=show_progress,
        total=len(rows),
        desc="Preparing contexts",
        unit="occurrences",
    )
    for row in context_rows:
        occurrence_id, document_id, concept_id, timestamp, text, char_start, char_end = row
        span = TextSpan(int(char_start), int(char_end))
        sliced = context_slice(str(text), span, token_radius=context_tokens)
        contexts.append(
            OccurrenceContext(
                occurrence_id=str(occurrence_id),
                document_id=str(document_id),
                concept_id=str(concept_id),
                timestamp=timestamp,
                text=sliced.text,
                target_span=sliced.target_span,
            )
        )
    return contexts


def embed_occurrences(
    connection: duckdb.DuckDBPyConnection,
    *,
    model_name: str = DEFAULT_MODEL,
    context_tokens: int = 64,
    batch_size: int = 16,
    device: str | None = None,
    local_files_only: bool = False,
    max_length: int = DEFAULT_MAX_LENGTH,
    show_progress: bool = False,
) -> int:
    """Embed all currently unembedded occurrences."""
    progress_message(f"Loading embedding model {model_name}...", enabled=show_progress)
    embedder = TransformerSpanEmbedder(
        model_name,
        device=device,
        local_files_only=local_files_only,
        max_length=max_length,
    )
    progress_message("Embedding model loaded.", enabled=show_progress)
    return embed_occurrences_with_embedder(
        connection,
        embedder,
        model_name=model_name,
        context_tokens=context_tokens,
        batch_size=batch_size,
        show_progress=show_progress,
    )


def embed_occurrences_with_embedder(
    connection: duckdb.DuckDBPyConnection,
    embedder: TransformerSpanEmbedder,
    *,
    model_name: str,
    context_tokens: int,
    batch_size: int,
    show_progress: bool = False,
) -> int:
    """Embed occurrences using an already constructed embedder."""
    contexts = occurrence_contexts(
        connection,
        context_tokens=context_tokens,
        show_progress=show_progress,
    )
    embedded_count = 0
    batch_starts = range(0, len(contexts), batch_size)
    for start in progress_iter(
        batch_starts,
        enabled=show_progress,
        total=(len(contexts) + batch_size - 1) // batch_size,
        desc="Embedding occurrences",
        unit="batches",
    ):
        batch = contexts[start : start + batch_size]
        vectors, failures = embedder.encode(batch)
        vector_records: list[dict[str, object]] = []
        failure_records: list[dict[str, object]] = []
        for context, vector, failure in zip(batch, vectors, failures, strict=True):
            if failure is not None:
                failure_records.append(
                    {
                        "occurrence_id": context.occurrence_id,
                        "reason": failure,
                        "model_name": model_name,
                    }
                )
                continue
            vector_records.append(
                {
                    "occurrence_id": context.occurrence_id,
                    "concept_id": context.concept_id,
                    "document_id": context.document_id,
                    "timestamp": context.timestamp,
                    "model_name": model_name,
                    "dimension": len(vector),
                    "vector": vector,
                }
            )

        if vector_records:
            vectors_frame = pd.DataFrame.from_records(vector_records)
            for column in ["occurrence_id", "concept_id", "document_id", "model_name"]:
                vectors_frame[column] = vectors_frame[column].astype(str).astype(object)
            connection.register("_tracecc_vectors", vectors_frame)
            try:
                connection.execute(
                    """
                    INSERT INTO vectors (
                        occurrence_id,
                        concept_id,
                        document_id,
                        timestamp,
                        model_name,
                        dimension,
                        vector
                    )
                    SELECT
                        occurrence_id,
                        concept_id,
                        document_id,
                        timestamp,
                        model_name,
                        dimension,
                        vector
                    FROM _tracecc_vectors
                    ON CONFLICT (occurrence_id) DO UPDATE SET
                        model_name = excluded.model_name,
                        dimension = excluded.dimension,
                        vector = excluded.vector
                    """
                )
            finally:
                connection.unregister("_tracecc_vectors")
            embedded_count += len(vector_records)

        if failure_records:
            failures_frame = pd.DataFrame.from_records(failure_records)
            for column in ["occurrence_id", "reason", "model_name"]:
                failures_frame[column] = failures_frame[column].astype(str).astype(object)
            connection.register("_tracecc_embedding_failures", failures_frame)
            try:
                connection.execute(
                    """
                    INSERT INTO embedding_failures (occurrence_id, reason, model_name)
                    SELECT occurrence_id, reason, model_name
                    FROM _tracecc_embedding_failures
                    ON CONFLICT (occurrence_id) DO UPDATE SET
                        reason = excluded.reason,
                        model_name = excluded.model_name
                    """
                )
            finally:
                connection.unregister("_tracecc_embedding_failures")

    return embedded_count


def warm_model_cache(model_name: str = DEFAULT_MODEL, cache_dir: Path | None = None) -> None:
    """Download model files through the standard transformers cache mechanism."""
    kwargs = {"cache_dir": str(cache_dir)} if cache_dir else {}
    AutoTokenizer.from_pretrained(model_name, use_fast=True, **kwargs)
    AutoModel.from_pretrained(model_name, **kwargs)
