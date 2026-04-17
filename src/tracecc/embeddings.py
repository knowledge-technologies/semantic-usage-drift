"""Target-span embedding with Hugging Face transformer models."""

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd
import torch
from transformers import AutoModel, AutoTokenizer

from tracecc.text import TextSpan, context_slice

DEFAULT_MODEL = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"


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


class TransformerSpanEmbedder:
    """Embed target spans by averaging final-layer overlapping subtokens."""

    def __init__(
        self,
        model_name: str = DEFAULT_MODEL,
        *,
        device: str | None = None,
        local_files_only: bool = False,
    ) -> None:
        self.model_name = model_name
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.tokenizer = AutoTokenizer.from_pretrained(
            model_name,
            use_fast=True,
            local_files_only=local_files_only,
        )
        self.model = AutoModel.from_pretrained(model_name, local_files_only=local_files_only)
        self.model.to(self.device)
        self.model.eval()

    def encode(
        self,
        contexts: Sequence[OccurrenceContext],
    ) -> tuple[list[list[float]], list[str | None]]:
        """Embed a batch of occurrence contexts."""
        if not contexts:
            return [], []

        encoded = self.tokenizer(
            [context.text for context in contexts],
            padding=True,
            truncation=True,
            return_offsets_mapping=True,
            return_tensors="pt",
        )
        offset_mappings = encoded.pop("offset_mapping")
        model_inputs = {key: value.to(self.device) for key, value in encoded.items()}
        with torch.no_grad():
            output = self.model(**model_inputs)
        hidden_states = output.last_hidden_state.detach().cpu().numpy()

        vectors: list[list[float]] = []
        failures: list[str | None] = []
        for row_index, context in enumerate(contexts):
            offsets: list[tuple[int, int]] = [
                (int(start), int(end)) for start, end in offset_mappings[row_index].tolist()
            ]
            mapping = get_word_token_mapping(context.text, offsets, context.target_span)
            if mapping is None:
                vectors.append([])
                failures.append("target span did not map to tokenizer subtokens")
                continue
            pooled = hidden_states[row_index, mapping.token_ids, :].mean(axis=0)
            vectors.append(l2_normalize(pooled).tolist())
            failures.append(None)
        return vectors, failures


def occurrence_contexts(
    connection: duckdb.DuckDBPyConnection,
    *,
    context_tokens: int,
) -> list[OccurrenceContext]:
    """Load unembedded occurrence contexts from DuckDB."""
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
    contexts: list[OccurrenceContext] = []
    for occurrence_id, document_id, concept_id, timestamp, text, char_start, char_end in rows:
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
) -> int:
    """Embed all currently unembedded occurrences."""
    embedder = TransformerSpanEmbedder(
        model_name,
        device=device,
        local_files_only=local_files_only,
    )
    return embed_occurrences_with_embedder(
        connection,
        embedder,
        model_name=model_name,
        context_tokens=context_tokens,
        batch_size=batch_size,
    )


def embed_occurrences_with_embedder(
    connection: duckdb.DuckDBPyConnection,
    embedder: TransformerSpanEmbedder,
    *,
    model_name: str,
    context_tokens: int,
    batch_size: int,
) -> int:
    """Embed occurrences using an already constructed embedder."""
    contexts = occurrence_contexts(connection, context_tokens=context_tokens)
    embedded_count = 0
    for start in range(0, len(contexts), batch_size):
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
