"""Stable concept IDs in the legacy lemmas vocabulary table."""

from collections.abc import Sequence

import duckdb
import pandas as pd


def ensure_concepts(
    connection: duckdb.DuckDBPyConnection, concepts: Sequence[str]
) -> dict[str, int]:
    """Ensure stable IDs for concepts without changing the legacy storage schema."""
    if not concepts:
        return {}
    existing = connection.execute(
        "SELECT lemma_id, lemma FROM lemmas WHERE lemma IN (SELECT UNNEST(?))",
        [list(concepts)],
    ).fetchall()
    mapping = {str(lemma): int(lemma_id) for lemma_id, lemma in existing}
    missing = [lemma for lemma in concepts if lemma not in mapping]
    if missing:
        max_id = connection.execute("SELECT COALESCE(MAX(lemma_id), 0) FROM lemmas").fetchone()[0]
        records = [
            {"lemma_id": int(max_id) + index + 1, "lemma": lemma}
            for index, lemma in enumerate(missing)
        ]
        frame = pd.DataFrame.from_records(records)
        frame["lemma"] = frame["lemma"].astype(str).astype(object)
        connection.register("_tracecc_lemmas", frame)
        try:
            connection.execute(
                """
                INSERT INTO lemmas (lemma_id, lemma)
                SELECT lemma_id, lemma FROM _tracecc_lemmas
                ON CONFLICT (lemma) DO NOTHING
                """
            )
        finally:
            connection.unregister("_tracecc_lemmas")
        existing = connection.execute(
            "SELECT lemma_id, lemma FROM lemmas WHERE lemma IN (SELECT UNNEST(?))",
            [list(concepts)],
        ).fetchall()
        mapping = {str(lemma): int(lemma_id) for lemma_id, lemma in existing}
    return mapping
