"""Shared refactor fixture corpus and its legacy-database snapshot.

The corpus in ``tests/fixtures/refactor_corpus`` covers exact copies with
different metadata, near copies, source-ID updates and metadata field names
containing dots and spaces. Its rows are in chronological order, so "earliest"
means the same thing by timestamp and by input order.

Run this file to rebuild the legacy snapshot from the fixture with the current
code and a fake embedder::

    python tests/refactor_fixture.py tests/fixtures/legacy_snapshot

The snapshot is a DuckDB ``EXPORT DATABASE`` directory (SQL plus Parquet), not
a database file, whose format can change between DuckDB versions.
"""

from __future__ import annotations

import argparse
import contextlib
import csv
import hashlib
import json
import shutil
import sys
import tempfile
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
LEGACY_SNAPSHOT = ROOT / "tests" / "fixtures" / "legacy_snapshot"
METADATA_COLS = ["source", "pub.date", "publication date", "page", "categories"]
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
        timestamp_col="timestamp",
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


def export_legacy_snapshot(output: Path) -> None:
    """Build the fixture database and export it as SQL and Parquet files."""
    if output.exists():
        shutil.rmtree(output)
    with tempfile.TemporaryDirectory() as scratch:
        database = Path(scratch) / "legacy.duckdb"
        connection = duckdb.connect(str(database))
        try:
            # Relative source paths keep the snapshot independent of the checkout.
            with contextlib.chdir(FIXTURE_DIR):
                build_fixture_database(
                    connection, corpus=Path(CORPUS.name), update_file=Path(UPDATE.name)
                )
        finally:
            connection.close()
        # A fresh connection exports only durable tables, not resolved views.
        connection = duckdb.connect(str(database))
        try:
            with contextlib.chdir(output.parent):
                connection.execute(f"EXPORT DATABASE '{output.name}' (FORMAT parquet)")
            counts = {
                table: int(connection.execute(f"SELECT count(*) FROM {table}").fetchone()[0])
                for table in (
                    "documents",
                    "occurrence_spans",
                    "context_matches",
                    "scanned_documents",
                    "occurrence_embeddings",
                    "pipeline_step_state",
                )
            }
        finally:
            connection.close()
    manifest = {
        "duckdb_version": duckdb.__version__,
        "embedding_model": EMBEDDING_MODEL,
        "embedding_dim": EMBEDDING_DIM,
        "row_counts": counts,
    }
    (output / "manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )


def load_legacy_snapshot(connection: duckdb.DuckDBPyConnection) -> None:
    """Import the checked-in legacy snapshot into an empty database."""
    # The export's load script names files relative to the snapshot's parent.
    with contextlib.chdir(LEGACY_SNAPSHOT.parent):
        connection.execute(f"IMPORT DATABASE '{LEGACY_SNAPSHOT.name}'")


def table_rows(connection: duckdb.DuckDBPyConnection, query: str) -> list[tuple]:
    return connection.execute(query).fetchall()


def vector_rows(connection: duckdb.DuckDBPyConnection) -> list[tuple]:
    return table_rows(
        connection,
        "SELECT occurrence_id, vector, created_at FROM occurrence_embeddings ORDER BY 1",
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Rebuild the legacy fixture snapshot.")
    parser.add_argument("output", type=Path, nargs="?", default=LEGACY_SNAPSHOT)
    export_legacy_snapshot(parser.parse_args().output.resolve())


if __name__ == "__main__":
    main()
