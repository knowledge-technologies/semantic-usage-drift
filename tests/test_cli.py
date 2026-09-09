from typer.testing import CliRunner

from tracecc.cli import app


def test_version() -> None:
    result = CliRunner().invoke(app, ["version"])

    assert result.exit_code == 0
    assert "0.1.0" in result.stdout


def test_migrate_db_help() -> None:
    result = CliRunner().invoke(app, ["migrate-db", "--help"])

    assert result.exit_code == 0
    assert "Apply pending additive database schema migrations" in result.stdout


def test_sense_report_help_uses_document_embedding_run() -> None:
    result = CliRunner().invoke(app, ["sense-report", "--help"])

    assert result.exit_code == 0
    assert "Render a whole-timeline sense-cluster report" in result.stdout
    assert "--ranking-bin" in result.stdout


def test_suppress_duplicate_occurrences_help() -> None:
    result = CliRunner().invoke(app, ["suppress-duplicate-occurrences", "--help"])

    assert result.exit_code == 0
    assert "Mark near-duplicate occurrence embeddings as suppressed" in result.stdout
    assert "--dry-run" in result.stdout
