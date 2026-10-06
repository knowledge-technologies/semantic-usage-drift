from typer.testing import CliRunner

from tracecc.cli import app


def test_version() -> None:
    result = CliRunner().invoke(app, ["version"])

    assert result.exit_code == 0
    assert "0.1.0" in result.stdout


def test_sense_report_help_uses_document_embedding_run() -> None:
    result = CliRunner().invoke(app, ["sense-report", "--help"])

    assert result.exit_code == 0
    assert "Render a whole-timeline sense-cluster report" in result.stdout
    assert "--ranking-bin" in result.stdout


def test_sense_report_refuses_representatives_without_vectors(tmp_path) -> None:
    import duckdb
    import pandas as pd

    from tracecc.db import ensure_schema
    from tracecc.indexing import run_occurrence_indexing_pipeline
    from tracecc.resolution import store_concept_rules
    from tracecc.rules import rules_from_lines

    reprint = "Agencija poroča, da je Tesla predstavila nov model avtomobila za evropski trg."
    filler = " ".join(["Drugo poročilo o vremenu in prometu."] * 4)
    db = tmp_path / "trace.duckdb"
    connection = duckdb.connect(str(db))
    ensure_schema(connection)
    frame = pd.DataFrame(
        {
            "document_id": ["a", "b"],
            "timestamp": pd.to_datetime(["2020-01-01", "2020-01-02"]),
            "body": [reprint + " " + filler + " Nikola Tesla.", reprint],
        }
    )
    connection.register("frame", frame)
    connection.execute(
        """
        INSERT INTO documents (document_id, timestamp, title, body, metadata, source_file)
        SELECT document_id, timestamp, NULL, body, '{}'::JSON, 'test' FROM frame
        """
    )
    rules = ["-*", "+tesla:concept=tesla", "-Nikola Tesla:concept=tesla,scope=document"]
    run_occurrence_indexing_pipeline(connection, rules_from_lines(rules))
    # Embedding used rules without the deny, so only the earlier reprint in "a" has a vector.
    store_concept_rules(connection, rules_from_lines(rules[:2]))
    connection.execute(
        """
        INSERT INTO occurrence_embeddings (occurrence_id, model_name, dimension, vector)
        SELECT occurrence_id, 'fake', 2, [1.0, 0.0] FROM occurrence_spans
        WHERE document_id = 'a' AND char_start = strpos(?, 'Tesla') - 1
        """,
        [reprint],
    )
    connection.close()
    targets = tmp_path / "targets.txt"
    targets.write_text("\n".join(rules) + "\n", encoding="utf-8")

    result = CliRunner().invoke(
        app,
        ["sense-report", "--db", str(db), "--out", str(tmp_path / "r.html"),
         "--targets", str(targets)],
    )

    assert result.exit_code == 1
    assert "1 representative occurrence(s) have no vector: tesla (1)" in result.output
    assert not (tmp_path / "r.html").exists()
