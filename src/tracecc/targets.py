"""Target loading and occurrence materialization."""

import hashlib
from pathlib import Path

import duckdb
import pandas as pd

from tracecc.progress import progress_iter
from tracecc.text import TextSpan, context_window, iter_term_spans, normalize_for_match


class TargetError(ValueError):
    """Raised when targets cannot be loaded or matched."""


def load_target_frame(path: Path) -> pd.DataFrame:
    """Load target concepts from CSV or Parquet."""
    suffix = path.suffix.lower()
    if suffix == ".csv":
        return pd.read_csv(path)
    if suffix == ".parquet":
        return pd.read_parquet(path)
    raise TargetError("Unsupported target format; expected CSV or Parquet")


def normalize_targets(frame: pd.DataFrame) -> pd.DataFrame:
    """Validate target columns and normalize terms."""
    required = {"concept_id", "term"}
    missing = sorted(required.difference(frame.columns))
    if missing:
        raise TargetError(f"Missing target columns: {', '.join(missing)}")

    targets = pd.DataFrame(
        {
            "concept_id": frame["concept_id"].astype(str).astype(object),
            "term": frame["term"].astype(str).astype(object),
        }
    )
    targets["normalized_term"] = pd.Series(
        [normalize_for_match(term).strip() for term in targets["term"]],
        dtype=object,
    )
    if (targets["normalized_term"] == "").any():
        raise TargetError("Target terms must not be empty")
    duplicate_mask = targets.duplicated(["concept_id", "term"])
    if duplicate_mask.any():
        raise TargetError("Duplicate target concept_id/term rows are not allowed")
    return targets


def occurrence_id(*, document_id: str, concept_id: str, term: str, span: TextSpan) -> str:
    """Build a stable occurrence id from document, target, and span."""
    raw = f"{document_id}\0{concept_id}\0{term}\0{span.start}\0{span.end}"
    return hashlib.sha1(raw.encode("utf-8")).hexdigest()


def load_targets(
    connection: duckdb.DuckDBPyConnection,
    path: Path,
) -> int:
    """Load targets into DuckDB."""
    targets = normalize_targets(load_target_frame(path))
    connection.register("_tracecc_targets", targets)
    try:
        connection.execute(
            """
            INSERT INTO targets (concept_id, term, normalized_term)
            SELECT concept_id, term, normalized_term FROM _tracecc_targets
            ON CONFLICT (concept_id, term) DO UPDATE SET
                normalized_term = excluded.normalized_term
            """
        )
    finally:
        connection.unregister("_tracecc_targets")
    return len(targets)


def materialize_occurrences(
    connection: duckdb.DuckDBPyConnection,
    *,
    context_tokens: int = 64,
    show_progress: bool = False,
) -> int:
    """Find all exact target occurrences in currently ingested documents."""
    documents = connection.execute(
        "SELECT document_id, timestamp, text FROM documents ORDER BY document_id"
    ).fetchdf()
    targets = connection.execute(
        "SELECT concept_id, term FROM targets ORDER BY concept_id, term"
    ).fetchdf()
    records: list[dict[str, object]] = []
    document_rows = list(documents.itertuples(index=False, name=None))
    for document_id_value, timestamp, text_value in progress_iter(
        document_rows,
        enabled=show_progress,
        total=len(document_rows),
        desc="Materializing occurrences",
        unit="docs",
    ):
        document_id = str(document_id_value)
        text = str(text_value)
        for concept_id_value, term_value in targets.itertuples(index=False, name=None):
            concept_id = str(concept_id_value)
            term = str(term_value)
            for span in iter_term_spans(text, term):
                records.append(
                    {
                        "occurrence_id": occurrence_id(
                            document_id=document_id,
                            concept_id=concept_id,
                            term=term,
                            span=span,
                        ),
                        "document_id": document_id,
                        "concept_id": concept_id,
                        "term": term,
                        "char_start": span.start,
                        "char_end": span.end,
                        "context_text": context_window(text, span, token_radius=context_tokens),
                        "timestamp": timestamp,
                    }
                )

    if not records:
        return 0

    occurrences = pd.DataFrame.from_records(records)
    for column in ["occurrence_id", "document_id", "concept_id", "term", "context_text"]:
        occurrences[column] = occurrences[column].astype(str).astype(object)
    connection.register("_tracecc_occurrences", occurrences)
    try:
        connection.execute(
            """
            INSERT INTO occurrences (
                occurrence_id,
                document_id,
                concept_id,
                term,
                char_start,
                char_end,
                context_text,
                timestamp
            )
            SELECT
                occurrence_id,
                document_id,
                concept_id,
                term,
                char_start,
                char_end,
                context_text,
                timestamp
            FROM _tracecc_occurrences
            ON CONFLICT (occurrence_id) DO UPDATE SET
                context_text = excluded.context_text,
                timestamp = excluded.timestamp
            """
        )
    finally:
        connection.unregister("_tracecc_occurrences")
    return len(occurrences)
