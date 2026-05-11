"""Run the social-services prefix pilot for Slovene lemma ``val``."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import duckdb
import pandas as pd

from tracecc.db import ensure_schema
from tracecc.embeddings import TransformerSpanEmbedder
from tracecc.ingest import load_corpus_frame
from tracecc.pipeline_state import record_step_state, step_state_status
from tracecc.prefix_pipeline import (
    DEFAULT_PREFIX_DIM,
    embed_word_occurrences_to_prefix,
)
from tracecc.target_rules import (
    load_target_rules,
    materialize_target_rule_occurrences,
    rules_from_lines,
    target_rules_config,
)

DEFAULT_INPUT = Path("data/social_services-2.0.cleaned.csv")
DEFAULT_DB = Path("data/social_services_prefix.duckdb")
DEFAULT_MODEL = Path("model/focus-v3-pyramid-06-08-s16-nopsl")
DEFAULT_RUN_ID = "xlmr-large-val-v1"

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--db", type=Path, default=DEFAULT_DB)
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--embedding-run-id", default=DEFAULT_RUN_ID)
    parser.add_argument("--prefix-dim", type=int, default=DEFAULT_PREFIX_DIM)
    parser.add_argument("--context-radius", type=int, default=64)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--targets", type=Path, default=None)
    parser.add_argument("--check-config", action="store_true")
    parser.add_argument("--keep-db", action="store_true")
    return parser.parse_args()


def ingest_social_services(connection: duckdb.DuckDBPyConnection, path: Path) -> int:
    frame = load_corpus_frame(path)
    required = ["uuid", "published", "title", "body", "created", "country", "media", "media_type"]
    missing = [column for column in required if column not in frame.columns]
    if missing:
        raise ValueError(f"Missing required columns: {', '.join(missing)}")

    title = frame["title"].fillna("").astype(str)
    body = frame["body"].fillna("").astype(str)
    metadata_cols = ["created", "country", "media", "media_type", "title"]
    metadata_frame = (
        frame.loc[:, metadata_cols].astype(object).where(pd.notna(frame[metadata_cols]), None)
    )
    documents = pd.DataFrame(
        {
            "document_id": frame["uuid"].astype(str).astype(object),
            "timestamp": pd.to_datetime(frame["published"], utc=False, errors="coerce"),
            "text": (title + "\n\n" + body).astype(object),
            "metadata": pd.Series(
                [
                    json.dumps(record, default=str, ensure_ascii=False)
                    for record in metadata_frame.to_dict("records")
                ],
                dtype=object,
            ),
            "source_file": pd.Series(
                [str(path)] * len(frame),
                dtype=object,
            ),
        }
    )
    documents = documents.astype(
        {
            "document_id": object,
            "text": object,
            "metadata": object,
            "source_file": object,
        }
    )
    if documents["timestamp"].isna().any():
        raise ValueError("published contains unparseable timestamps")
    if documents["document_id"].duplicated().any():
        raise ValueError("uuid contains duplicate document ids")

    connection.register("_social_services_documents", documents)
    try:
        connection.execute(
            """
            INSERT INTO documents (document_id, timestamp, text, metadata, source_file)
            SELECT document_id, timestamp, text, metadata::JSON, source_file
            FROM _social_services_documents
            ON CONFLICT (document_id) DO UPDATE SET
                timestamp = excluded.timestamp,
                text = excluded.text,
                metadata = excluded.metadata,
                source_file = excluded.source_file
            """
        )
    finally:
        connection.unregister("_social_services_documents")
    return len(documents)


def main() -> None:
    args = parse_args()
    rule_set = (
        load_target_rules(args.targets)
        if args.targets
        else rules_from_lines(["-*", "+val:match=lemma"])
    )
    index_config = {
        "language": "sl",
        "target_rules": target_rules_config(rule_set),
    }
    embedding_config = {
        "embedding_run_id": args.embedding_run_id,
        "model": str(args.model),
        "prefix_dim": args.prefix_dim,
        "context_radius": args.context_radius,
    }

    if args.check_config:
        connection = duckdb.connect(str(args.db))
        try:
            ensure_schema(connection)
            print(
                "word-index config: "
                f"{step_state_status(connection, step_name='word-index', config=index_config)}"
            )
            print(
                "embedding-prefix config: "
                f"{step_state_status(
                    connection,
                    step_name='embedding-prefix',
                    config=embedding_config,
                )}"
            )
        finally:
            connection.close()
        return

    if args.db.exists() and not args.keep_db:
        args.db.unlink()
    args.db.parent.mkdir(parents=True, exist_ok=True)
    connection = duckdb.connect(str(args.db))
    try:
        ensure_schema(connection)
        if args.keep_db:
            index_status = step_state_status(
                connection,
                step_name="word-index",
                config=index_config,
            )
            embedding_status = step_state_status(
                connection,
                step_name="embedding-prefix",
                config=embedding_config,
            )
            if index_status == "changed" or embedding_status == "changed":
                raise ValueError(
                    "Existing DB was built with different pipeline settings; "
                    "rerun without --keep-db to avoid stale occurrences/prefix rows."
                )

        document_count = ingest_social_services(connection, args.input)
        print(f"Ingested {document_count} documents")

        occurrence_count = materialize_target_rule_occurrences(
            connection,
            rule_set,
            language="sl",
        )
        record_step_state(connection, step_name="word-index", config=index_config)
        print(f"Indexed {occurrence_count} target-rule occurrences")

        embedder = TransformerSpanEmbedder(
            str(args.model),
            local_files_only=True,
        )
        embedded_count = embed_word_occurrences_to_prefix(
            connection,
            embedder,
            embedding_run_id=args.embedding_run_id,
            model_name=str(args.model),
            dimension=args.prefix_dim,
            context_tokens=args.context_radius,
            batch_size=args.batch_size,
        )
        record_step_state(connection, step_name="embedding-prefix", config=embedding_config)
        print(f"Embedded {embedded_count} occurrences into lemma_document_prefix")

        max_cum_n = connection.execute(
            """
            SELECT COALESCE(max(cum_n), 0)
            FROM lemma_document_prefix
            WHERE embedding_run_id = ?
            """,
            [args.embedding_run_id],
        ).fetchone()[0]
        print(f"Max prefix cum_n for {args.embedding_run_id}: {max_cum_n}")
    finally:
        connection.close()


if __name__ == "__main__":
    main()
