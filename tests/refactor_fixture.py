"""Shared refactor fixture corpus.

The corpus in ``tests/fixtures/refactor_corpus`` covers exact copies with
different metadata, near copies, source-ID updates and metadata field names
containing dots and spaces. Its rows are in chronological order, so "earliest"
means the same thing by timestamp and by input order.
"""

from __future__ import annotations

import csv
import hashlib
import sys
from pathlib import Path

import duckdb

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from tracecc.db import ensure_schema  # noqa: E402
from tracecc.embeddings import OccurrenceContext  # noqa: E402
from tracecc.indexing import run_occurrence_indexing_pipeline  # noqa: E402
from tracecc.ingest import ImportResult, ingest_corpus  # noqa: E402
from tracecc.occurrence_pipeline import embed_word_occurrences  # noqa: E402
from tracecc.rules import load_target_rules  # noqa: E402

FIXTURE_DIR = ROOT / "tests" / "fixtures" / "refactor_corpus"
CORPUS = FIXTURE_DIR / "corpus.csv"
UPDATE = FIXTURE_DIR / "corpus_update.csv"
TARGETS = FIXTURE_DIR / "targets.txt"
METADATA_COLS = ["timestamp", "source", "pub.date", "publication date", "page", "categories"]
EMBEDDING_DIM = 8
EMBEDDING_MODEL = "fake-hash"


class HashEmbedder:
    """Deterministic fake embedder: a vector derived from the context text."""

    def encode(
        self, contexts: list[OccurrenceContext]
    ) -> tuple[list[list[float]], list[str | None]]:
        vectors = []
        for context in contexts:
            digest = hashlib.sha256(context.text.encode("utf-8")).digest()
            vectors.append([byte / 255.0 + 0.01 for byte in digest[:EMBEDDING_DIM]])
        return vectors, [None] * len(contexts)


def fixture_rows(path: Path = CORPUS) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def input_order() -> dict[str, int]:
    """Document ID -> row index in the fixture corpus (also its time order)."""
    return {row["document_id"]: index for index, row in enumerate(fixture_rows())}


def ingest_fixture(
    connection: duckdb.DuckDBPyConnection, path: Path = CORPUS
) -> ImportResult:
    return ingest_corpus(
        connection,
        path,
        id_col="document_id",
        text_col="text",
        default_ordering="$.timestamp:date",
        metadata_cols=METADATA_COLS,
    )


def index_and_embed(connection: duckdb.DuckDBPyConnection) -> int:
    """Index with the fixture rules and embed missing representatives."""
    run_occurrence_indexing_pipeline(connection, load_target_rules(TARGETS))
    return embed_word_occurrences(
        connection,
        HashEmbedder(),
        model_name=EMBEDDING_MODEL,
        dimension=EMBEDDING_DIM,
        batch_size=4,
        embedding_config={"model": EMBEDDING_MODEL, "embedding_dim": EMBEDDING_DIM},
    )


def build_fixture_database(
    connection: duckdb.DuckDBPyConnection,
    *,
    update: bool = True,
    corpus: Path = CORPUS,
    update_file: Path = UPDATE,
) -> None:
    """Ingest, index and embed the corpus, then optionally apply the update file."""
    ensure_schema(connection)
    ingest_fixture(connection, corpus)
    index_and_embed(connection)
    if update:
        ingest_fixture(connection, update_file)
        index_and_embed(connection)


def table_rows(connection: duckdb.DuckDBPyConnection, query: str) -> list[tuple]:
    return connection.execute(query).fetchall()


def vector_rows(connection: duckdb.DuckDBPyConnection) -> list[tuple]:
    return table_rows(
        connection,
        "SELECT occurrence_id, vector, created_at FROM occurrence_embeddings ORDER BY 1",
    )
