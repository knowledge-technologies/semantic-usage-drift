import json
from pathlib import Path

import duckdb
import pandas as pd
import polars as pl
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from typer.testing import CliRunner

import tracecc.dedup as dedup_module
import tracecc.ingest as ingest_module
from tracecc.cli import app
from tracecc.db import ensure_schema
from tracecc.ingest import (
    ImportSource,
    ImportSpec,
    IngestError,
    ingest_batches,
    ingest_corpus,
)
from tracecc.occurrences import index_occurrences
from tracecc.rules import rules_from_lines

CLIMATE_RULES = rules_from_lines(["-*", "+climate:concept=climate"])


def _connection() -> duckdb.DuckDBPyConnection:
    connection = duckdb.connect(":memory:")
    ensure_schema(connection)
    return connection


def _write(path: Path, rows: dict[str, list[object]]) -> Path:
    pd.DataFrame(rows).to_csv(path, index=False)
    return path


def _ingest(connection, path, **kwargs):
    return ingest_corpus(
        connection,
        path,
        id_col="document_id",
        text_col="text",
        **kwargs,
    )


def _documents(connection) -> list[tuple]:
    return connection.execute(
        "SELECT document_id, body, source_file FROM documents ORDER BY document_id"
    ).fetchall()


def _imports(connection) -> list[tuple]:
    return connection.execute(
        """
        SELECT import_id, status, checkpoint_source, checkpoint_row
        FROM imports ORDER BY import_id
        """
    ).fetchall()


def _corpus(tmp_path: Path, name: str = "corpus.csv", count: int = 5) -> Path:
    return _write(
        tmp_path / name,
        {
            "document_id": [f"{name}-{index}" for index in range(count)],
            "text": [f"text {index}" for index in range(count)],
            "timestamp": [f"2020-01-0{index + 1}" for index in range(count)],
        },
    )


def _spec(*names: str) -> ImportSpec:
    return ImportSpec(tuple(ImportSource(name, name, 0) for name in names), {"loader": "test"})


def _staged(source: str, first_row: int, ids: list[str]) -> pa.Table:
    return pa.table(
        {
            "document_id": ids,
            "title": [None] * len(ids),
            "body": [f"body of {document_id}" for document_id in ids],
            "metadata": ["{}"] * len(ids),
            "source_file": [source] * len(ids),
            "input_row": list(range(first_row, first_row + len(ids))),
        }
    )


def test_ingest_corpus_preserves_selected_metadata(tmp_path: Path) -> None:
    corpus = _write(
        tmp_path / "corpus.csv",
        {
            "document_id": ["a", "b"],
            "text": ["First text", "Second text"],
            "timestamp": ["2020-01-01", "2020-01-02"],
            "source": ["paper", None],
        },
    )
    connection = _connection()

    _ingest(connection, corpus, metadata_cols=["source"])

    rows = connection.execute(
        "SELECT document_id, metadata FROM documents ORDER BY document_id"
    ).fetchall()
    assert [(document_id, json.loads(metadata)) for document_id, metadata in rows] == [
        ("a", {"source": "paper"}),
        ("b", {"source": None}),
    ]


def test_ingestion_keeps_dates_as_written_without_parsing(tmp_path: Path) -> None:
    corpus = _write(
        tmp_path / "corpus.csv",
        {"document_id": ["a", "b"], "text": ["A", "B"], "timestamp": ["2020-01-01", "nope"]},
    )
    connection = _connection()

    _ingest(connection, corpus)

    assert connection.execute(
        "SELECT document_id, metadata->>'timestamp' FROM documents ORDER BY position"
    ).fetchall() == [("a", "2020-01-01"), ("b", "nope")]
    assert "timestamp" not in {
        row[0] for row in connection.execute("DESCRIBE documents").fetchall()
    }


def test_ingest_corpus_upserts_documents(tmp_path: Path) -> None:
    corpus = _write(
        tmp_path / "corpus.csv",
        {
            "document_id": ["a", "b"],
            "text": ["First text", "Second text"],
            "timestamp": ["2020-01-01", "2020-01-02"],
            "source": ["paper", "book"],
        },
    )
    connection = _connection()

    result = _ingest(connection, corpus, metadata_cols=["source"])

    assert result.documents == 2
    assert connection.execute("SELECT count(*) FROM documents").fetchone() == (2,)
    source_file = connection.execute(
        "SELECT source_file, import_id FROM documents WHERE document_id = 'a'"
    ).fetchone()
    assert source_file == (str(corpus), result.import_id)
    assert _imports(connection) == [(result.import_id, "complete", 0, 2)]


def test_ingest_reads_parquet_and_json_lines(tmp_path: Path) -> None:
    frame = pd.DataFrame(
        {"document_id": ["p"], "text": ["Parquet"], "timestamp": [pd.Timestamp("2020-01-01")]}
    )
    parquet = tmp_path / "corpus.parquet"
    frame.to_parquet(parquet)
    jsonl = tmp_path / "corpus.jsonl"
    jsonl.write_text(
        json.dumps({"document_id": "j", "text": "JSON", "timestamp": "2020-01-02"}) + "\n",
        encoding="utf-8",
    )
    connection = _connection()

    assert _ingest(connection, [parquet, jsonl]).documents == 2

    assert _documents(connection) == [("j", "JSON", str(jsonl)), ("p", "Parquet", str(parquet))]


def test_reingesting_changed_text_invalidates_derived_rows(tmp_path: Path) -> None:
    corpus = _write(
        tmp_path / "corpus.csv",
        {"document_id": ["a"], "text": ["old"], "timestamp": ["2020-01-01"]},
    )
    connection = _connection()
    _ingest(connection, corpus)
    rules = rules_from_lines(["-*", "+old:concept=old"])
    index_occurrences(connection, rules)
    connection.execute(
        """
        INSERT INTO occurrence_embeddings (occurrence_id, model_name, dimension, vector)
        SELECT occurrence_id, 'test', 2, [1.0, 0.0] FROM occurrence_spans
        """
    )
    _write(corpus, {"document_id": ["a"], "text": ["new"], "timestamp": ["2020-01-01"]})

    _ingest(connection, corpus)

    for table in ("occurrence_spans", "occurrence_embeddings", "scanned_documents"):
        assert connection.execute(f"SELECT count(*) FROM {table}").fetchone() == (0,)
    assert index_occurrences(connection, rules).scanned_documents == 1


def test_ingest_batches_accepts_arrow_polars_and_relations() -> None:
    connection = _connection()
    relation = connection.sql(
        """
        SELECT 'r' AS document_id, NULL AS title, 'body of r' AS body, '{}' AS metadata,
               'c' AS source_file, 1 AS input_row
        """
    )

    def batches(start_source: int, start_row: int):
        assert (start_source, start_row) == (0, 1)
        yield 0, 1, _staged("a", 1, ["a1", "a2"])
        yield 1, 1, pl.from_arrow(_staged("b", 1, ["b1"]))
        yield 2, 1, relation

    result = ingest_batches(connection, _spec("a", "b", "c"), batches)

    assert result.documents == 4
    assert [row[0] for row in _documents(connection)] == ["a1", "a2", "b1", "r"]
    assert _imports(connection) == [(1, "complete", 2, 1)]


def test_duplicate_ids_in_one_batch_are_rejected_before_writes() -> None:
    connection = _connection()

    def batches(start_source: int, start_row: int):
        yield 0, 1, _staged("a", 1, ["x", "y", "x"])

    with pytest.raises(IngestError, match=r"a: duplicate document ids: 'x' \(input rows 1, 3\)"):
        ingest_batches(connection, _spec("a"), batches)

    assert _documents(connection) == []
    assert _imports(connection) == [(1, "failed", None, None)]


@pytest.mark.parametrize("second_source", [0, 1])
def test_ids_must_be_unique_across_batches_and_files(second_source: int) -> None:
    connection = _connection()
    source = ["a", "b"][second_source]

    def batches(start_source: int, start_row: int):
        yield 0, 1, _staged("a", 1, ["x", "y"])
        yield second_source, 3, _staged(source, 3, ["z", "x"])

    with pytest.raises(
        IngestError,
        match=rf"{source}: document id 'x' \(input row 4\) was already imported from a",
    ):
        ingest_batches(connection, _spec("a", "b"), batches)

    # The first batch stays committed; the rejected one wrote nothing.
    assert [row[0] for row in _documents(connection)] == ["x", "y"]
    assert _imports(connection) == [(1, "failed", 0, 2)]


def test_a_later_import_may_update_an_id(tmp_path: Path) -> None:
    connection = _connection()
    first = _write(
        tmp_path / "first.csv",
        {"document_id": ["x"], "text": ["old"], "timestamp": ["2020-01-01"]},
    )
    second = _write(
        tmp_path / "second.csv",
        {"document_id": ["x"], "text": ["new"], "timestamp": ["2020-01-01"]},
    )

    _ingest(connection, first)
    result = _ingest(connection, second)

    assert _documents(connection) == [("x", "new", str(second))]
    assert connection.execute("SELECT import_id FROM documents").fetchone() == (
        result.import_id,
    )


def _positions(connection) -> list[tuple[str, int]]:
    return connection.execute(
        "SELECT document_id, position FROM documents ORDER BY position"
    ).fetchall()


def test_positions_follow_input_order_across_batches_files_and_reopening(
    tmp_path: Path,
) -> None:
    database = tmp_path / "positions.duckdb"
    connection = duckdb.connect(str(database))
    ensure_schema(connection)

    def batches(start_source: int, start_row: int):
        # IDs sort against input order, so positions cannot come from them.
        yield 0, 1, _staged("a", 1, ["z", "m"])
        yield 0, 3, pl.from_arrow(_staged("a", 3, ["a"]))
        yield 1, 1, _staged("b", 1, ["k", "b"])

    ingest_batches(connection, _spec("a", "b"), batches)
    connection.close()
    connection = duckdb.connect(str(database))
    ensure_schema(connection)

    def later(start_source: int, start_row: int):
        yield 0, 1, _staged("c", 1, ["b", "y"])

    ingest_batches(connection, _spec("c"), later)

    assert _positions(connection) == [("z", 1), ("m", 2), ("a", 3), ("k", 4), ("b", 5), ("y", 6)]
    assert connection.execute(
        "SELECT body, source_file FROM documents WHERE document_id = 'b'"
    ).fetchone() == ("body of b", "c")
    connection.close()


def test_positions_do_not_depend_on_staged_row_order() -> None:
    connection = _connection()
    staged = _staged("a", 1, [f"id{index:03d}" for index in range(200)])
    shuffled = staged.take(pa.array(list(range(199, -1, -1))))

    def batches(start_source: int, start_row: int):
        yield 0, 1, shuffled

    ingest_batches(connection, _spec("a"), batches)

    assert [document for document, _position in _positions(connection)] == [
        f"id{index:03d}" for index in range(200)
    ]


class _CrashingConnection:
    """Delegates to a connection but fails one checkpoint, after the batch's writes."""

    def __init__(self, connection: duckdb.DuckDBPyConnection, crash_at: int) -> None:
        self.connection = connection
        self.crash_at = crash_at
        self.checkpoints = 0

    def execute(self, query: str, *args):
        if query.lstrip().startswith("UPDATE imports") and "checkpoint_source" in query:
            self.checkpoints += 1
            if self.checkpoints == self.crash_at:
                raise RuntimeError("simulated crash")
        return self.connection.execute(query, *args)

    def __getattr__(self, name: str):
        return getattr(self.connection, name)


def test_crash_mid_batch_rolls_back_only_that_batch_and_resume_continues(
    tmp_path: Path, monkeypatch
) -> None:
    first = _corpus(tmp_path, "first.csv", count=5)
    second = _corpus(tmp_path, "second.csv", count=2)
    connection = _connection()

    with pytest.raises(RuntimeError, match="simulated crash"):
        _ingest(_CrashingConnection(connection, crash_at=2), [first, second], rows_per_batch=2)

    assert len(_documents(connection)) == 2
    assert _imports(connection) == [(1, "failed", 0, 2)]

    read_from: list[tuple[int, int]] = []
    real_batches = ingest_module.file_batches

    def recording_batches(*args, **kwargs):
        generate = real_batches(*args, **kwargs)

        def wrapped(start_source: int, start_row: int):
            read_from.append((start_source, start_row))
            return generate(start_source, start_row)

        return wrapped

    monkeypatch.setattr(ingest_module, "file_batches", recording_batches)
    result = _ingest(connection, [first, second], rows_per_batch=2)

    assert read_from == [(0, 3)]
    assert result.resumed
    assert result.documents == 5
    assert len(_documents(connection)) == 7
    assert _imports(connection) == [(1, "complete", 1, 2)]


def test_resume_refuses_other_inputs_until_restarted(tmp_path: Path) -> None:
    corpus = _corpus(tmp_path)
    connection = _connection()
    bad = _write(
        tmp_path / "bad.csv",
        {
            "document_id": ["corpus.csv-0", "b", "b"],
            "text": ["x", "y", "z"],
            "timestamp": ["2020-01-01"] * 3,
        },
    )
    with pytest.raises(IngestError, match="already imported"):
        _ingest(connection, bad, rows_per_batch=1)
    assert connection.execute(
        "SELECT document_id, import_id FROM documents ORDER BY 1"
    ).fetchall() == [("b", 1), ("corpus.csv-0", 1)]

    with pytest.raises(IngestError, match="Import 1 of other sources or settings is failed"):
        _ingest(connection, corpus)
    with pytest.raises(IngestError, match="is failed"):
        _ingest(connection, bad, metadata_cols=["text"])

    result = _ingest(connection, corpus, restart=True)

    # The failed import is gone; its documents stay, and those the new import
    # wrote again belong to it, so their IDs do not conflict.
    assert result.import_id == 2
    assert _imports(connection) == [(2, "complete", 0, 5)]
    assert connection.execute(
        "SELECT document_id, import_id FROM documents WHERE document_id IN ('b', 'corpus.csv-0')"
        " ORDER BY 1"
    ).fetchall() == [("b", None), ("corpus.csv-0", 2)]


def test_replaying_a_complete_import_is_a_no_op(tmp_path: Path) -> None:
    corpus = _corpus(tmp_path)
    connection = _connection()
    _ingest(connection, corpus)
    connection.execute("DELETE FROM documents WHERE document_id = 'corpus.csv-0'")

    result = _ingest(connection, corpus)

    assert result.already_complete
    assert result.documents == 0
    assert len(_documents(connection)) == 4
    assert _ingest(connection, corpus, restart=True).already_complete
    _write(corpus, {"document_id": ["n"], "text": ["new"], "timestamp": ["2020-01-01"]})
    assert _ingest(connection, corpus).import_id == 2


def test_moved_unchanged_files_resume_and_replay_by_content(tmp_path: Path) -> None:
    first = _corpus(tmp_path, "first.csv", count=4)
    connection = _connection()
    with pytest.raises(RuntimeError, match="simulated crash"):
        _ingest(_CrashingConnection(connection, crash_at=2), first, rows_per_batch=2)
    moved = tmp_path / "moved"
    moved.mkdir()
    first = first.rename(moved / "renamed.csv")

    result = _ingest(connection, first, rows_per_batch=2)

    assert result.resumed
    assert result.documents == 2
    assert _imports(connection) == [(1, "complete", 0, 4)]
    second_move = first.rename(tmp_path / "back.csv")
    assert _ingest(connection, second_move).already_complete


def test_indexing_and_embedding_warn_during_an_incomplete_import(tmp_path: Path) -> None:
    connection = _connection()

    def batches(start_source: int, start_row: int):
        yield 0, 1, _staged("a", 1, ["x"])
        raise RuntimeError("interrupted")

    with pytest.raises(RuntimeError):
        ingest_batches(connection, _spec("a", "b"), batches)

    with pytest.warns(UserWarning, match="Import 1 is failed"):
        index_occurrences(connection, rules_from_lines(["-*", "+body:concept=body"]))


def test_cli_ingest_restart_and_errors(tmp_path: Path) -> None:
    db = tmp_path / "trace.duckdb"
    bad = _write(
        tmp_path / "bad.csv",
        {"document_id": ["a", None], "text": ["x", "y"], "timestamp": ["2020-01-01"] * 2},
    )
    good = _corpus(tmp_path)
    runner = CliRunner()

    failed = runner.invoke(app, ["ingest", str(bad), "--db", str(db)])
    # The batch with a null ID is rejected before any document is written.
    with duckdb.connect(str(db)) as check:
        assert check.execute("SELECT count(*) FROM documents").fetchone() == (0,)
    refused = runner.invoke(app, ["ingest", str(good), "--db", str(db)])
    restarted = runner.invoke(app, ["ingest", str(good), "--db", str(db), "--restart"])
    replayed = runner.invoke(app, ["ingest", str(good), "--db", str(db)])

    assert failed.exit_code == 1
    assert "document ids must not be null (input rows 2)" in failed.output
    assert refused.exit_code == 1
    assert "restart" in refused.output
    assert restarted.exit_code == 0
    assert "Ingested 5 documents in import 2" in restarted.output
    assert "already complete" in replayed.output


def test_default_metadata_keeps_every_other_column_exactly_as_written(tmp_path: Path) -> None:
    corpus = tmp_path / "corpus.csv"
    corpus.write_text(
        "document_id,text,timestamp,pub.date,publication date,page,author's name\n"
        "001,Body,2020-01-01,01.01.2020,,1.50,yes\n",
        encoding="utf-8",
    )
    connection = _connection()

    _ingest(connection, corpus)

    document_id, metadata = connection.execute(
        "SELECT document_id, metadata FROM documents"
    ).fetchone()
    assert document_id == "001"
    assert json.loads(metadata) == {
        "timestamp": "2020-01-01",
        "pub.date": "01.01.2020",
        "publication date": None,
        "page": "1.50",
        "author's name": "yes",
    }
    assert connection.execute(
        """SELECT metadata->>'$."pub.date"', metadata->>'$."publication date"' FROM documents"""
    ).fetchone() == ("01.01.2020", None)


def test_parquet_and_json_metadata_keep_native_types(tmp_path: Path) -> None:
    parquet = tmp_path / "corpus.parquet"
    pq.write_table(
        pa.table(
            {
                "document_id": ["p"],
                "text": ["Parquet"],
                "timestamp": ["2020-01-01"],
                "page": [7],
                "score": [0.5],
                "flag": [True],
                "tags": [["a", "b"]],
                "source": [{"name": "Post", "issue": 3}],
            }
        ),
        parquet,
    )
    jsonl = tmp_path / "corpus.jsonl"
    jsonl.write_text(
        json.dumps(
            {
                "document_id": "j",
                "text": "JSON",
                "timestamp": "2020-01-02",
                "source": {"name": "Herald", "pages": [1, 2]},
            }
        )
        + "\n",
        encoding="utf-8",
    )
    connection = _connection()

    _ingest(connection, [parquet, jsonl])

    metadata = {
        document_id: json.loads(value)
        for document_id, value in connection.execute(
            "SELECT document_id, metadata FROM documents"
        ).fetchall()
    }
    assert metadata["p"] == {
        "timestamp": "2020-01-01",
        "page": 7,
        "score": 0.5,
        "flag": True,
        "tags": ["a", "b"],
        "source": {"name": "Post", "issue": 3},
    }
    assert metadata["j"]["source"] == {"name": "Herald", "pages": [1, 2]}


def _indexed_with_vectors(tmp_path: Path) -> duckdb.DuckDBPyConnection:
    connection = _connection()
    _ingest(
        connection,
        _write(
            tmp_path / "corpus.csv",
            {
                "document_id": ["a", "b"],
                "text": ["climate here", "more climate"],
                "timestamp": ["2020-01-01", "2020-01-02"],
                "source": ["paper", "book"],
            },
        ),
    )
    index_occurrences(connection, CLIMATE_RULES)
    connection.execute(
        """
        INSERT INTO occurrence_embeddings (occurrence_id, model_name, dimension, vector)
        SELECT occurrence_id, 'test', 2, [1.0, 0.0] FROM occurrence_spans
        """
    )
    return connection


def _spans(connection) -> list[tuple]:
    return connection.execute(
        """
        SELECT o.occurrence_id, o.document_id, o.near_duplicate_id, e.occurrence_id IS NOT NULL
        FROM occurrence_spans o LEFT JOIN occurrence_embeddings e USING (occurrence_id)
        ORDER BY o.occurrence_id
        """
    ).fetchall()


def _update(connection, tmp_path: Path, document_id: str, text: str, timestamp: str, **extra):
    row = {"document_id": [document_id], "text": [text], "timestamp": [timestamp]}
    _ingest(
        connection,
        _write(tmp_path / "update.csv", {**row, **{key: [value] for key, value in extra.items()}}),
    )


def test_metadata_only_update_keeps_spans_and_vectors(tmp_path: Path) -> None:
    connection = _indexed_with_vectors(tmp_path)
    before = _spans(connection)

    _update(connection, tmp_path, "a", "climate here", "2020-01-01", source="corrected")

    assert _spans(connection) == before
    assert connection.execute(
        "SELECT metadata->>'source' FROM documents WHERE document_id = 'a'"
    ).fetchone() == ("corrected",)
    result = index_occurrences(connection, CLIMATE_RULES)
    assert (result.scanned_documents, result.new_occurrences) == (0, 0)


def test_date_update_is_an_ordinary_metadata_edit(tmp_path: Path, monkeypatch) -> None:
    connection = _indexed_with_vectors(tmp_path)
    before = _spans(connection)
    positions = _positions(connection)

    _update(connection, tmp_path, "b", "more climate", "2019-12-31", source="book")

    # Spans, groups, vectors and positions stay; only the raw date changes.
    assert _spans(connection) == before
    assert _positions(connection) == positions
    assert connection.execute(
        "SELECT metadata->>'timestamp' FROM documents WHERE document_id = 'b'"
    ).fetchone() == ("2019-12-31",)
    calls: list[int] = []
    real_group = dedup_module.group_occurrences

    def counting_group(*args, **kwargs):
        calls.append(1)
        return real_group(*args, **kwargs)

    monkeypatch.setattr(dedup_module, "group_occurrences", counting_group)
    assert index_occurrences(connection, CLIMATE_RULES).scanned_documents == 0
    assert calls == []


def test_body_update_forgets_only_that_document(tmp_path: Path) -> None:
    connection = _indexed_with_vectors(tmp_path)
    before = _spans(connection)

    _update(connection, tmp_path, "b", "climate edited", "2020-01-02", source="book")

    assert _spans(connection) == [row for row in before if row[1] == "a"]
    assert index_occurrences(connection, CLIMATE_RULES).scanned_documents == 1


def test_databases_without_positions_must_be_rebuilt() -> None:
    connection = duckdb.connect(":memory:")
    connection.execute(
        "CREATE TABLE documents (document_id TEXT PRIMARY KEY, title TEXT, body TEXT)"
    )

    with pytest.raises(RuntimeError, match="rebuild the database"):
        ensure_schema(connection)


def test_resume_refuses_a_source_edited_in_place_after_a_crash(tmp_path: Path) -> None:
    corpus = _corpus(tmp_path, count=5)
    connection = _connection()
    with pytest.raises(RuntimeError, match="simulated crash"):
        _ingest(_CrashingConnection(connection, crash_at=2), corpus, rows_per_batch=2)

    # Same path, different content: the fingerprint no longer matches.
    _write(
        corpus,
        {
            "document_id": [f"corpus.csv-{index}" for index in range(5)],
            "text": [f"edited {index}" for index in range(5)],
            "timestamp": ["2020-01-01"] * 5,
        },
    )

    with pytest.raises(IngestError, match="is failed"):
        _ingest(connection, corpus, rows_per_batch=2)
    assert len(_documents(connection)) == 2


def test_indexing_between_batches_of_an_unfinished_import_keeps_earlier_groups(
    tmp_path: Path,
) -> None:
    from tracecc.indexing import run_occurrence_indexing_pipeline
    from tracecc.resolution import CONCEPT_OCCURRENCES, ensure_concept_occurrences

    original = (
        "Scientists presented new climate measurements from the polar stations showing "
        "faster warming than the models had predicted for the decade."
    )
    reprint = original.replace("stations showing", "stations, showing")
    corpus = _write(
        tmp_path / "corpus.csv",
        {
            "document_id": ["a", "b", "c", "d"],
            "text": [original, "The climate of the valley is mild.", reprint, "No keyword."],
        },
    )
    connection = _connection()
    with pytest.raises(RuntimeError, match="simulated crash"):
        _ingest(_CrashingConnection(connection, crash_at=2), corpus, rows_per_batch=2)
    with pytest.warns(UserWarning, match="results cover only the documents committed"):
        run_occurrence_indexing_pipeline(connection, CLIMATE_RULES)

    def groups() -> list[tuple]:
        connection.execute(f"DROP TABLE IF EXISTS {CONCEPT_OCCURRENCES}")
        ensure_concept_occurrences(connection)
        return connection.execute(
            f"""
            SELECT document_id, near_duplicate_id, representative FROM {CONCEPT_OCCURRENCES}
            ORDER BY document_id
            """
        ).fetchall()

    before = groups()
    _ingest(connection, corpus, rows_per_batch=2)  # Resumes and finishes the import.
    run_occurrence_indexing_pipeline(connection, CLIMATE_RULES)
    after = groups()

    assert [row[0] for row in before] == ["a", "b"]
    assert after[:2] == before
    # The later reprint joins the earlier group without becoming its representative.
    assert after[2] == ("c", before[0][1], False)
