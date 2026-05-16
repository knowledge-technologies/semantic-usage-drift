from typer.testing import CliRunner

from tracecc.cli import app, resolve_support_thresholds


def test_version() -> None:
    result = CliRunner().invoke(app, ["version"])

    assert result.exit_code == 0
    assert "0.1.0" in result.stdout


def test_heatmap_help() -> None:
    result = CliRunner().invoke(app, ["heatmap", "--help"])

    assert result.exit_code == 0
    assert "Render a concept-by-time drift heatmap" in result.stdout


def test_timeline_help() -> None:
    result = CliRunner().invoke(app, ["timeline", "--help"])

    assert result.exit_code == 0
    assert "Render a single-concept drift timeline" in result.stdout


def test_snippet_report_help() -> None:
    result = CliRunner().invoke(app, ["snippet-report", "--help"])

    assert result.exit_code == 0
    assert "Render a presentation-friendly representative snippet HTML report" in result.stdout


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


def test_min_support_sets_both_thresholds() -> None:
    assert resolve_support_thresholds(
        min_support="10",
        min_current_count=None,
        min_baseline_count=None,
    ) == [(10, 10, 10)]


def test_min_support_defaults_to_single_threshold() -> None:
    assert resolve_support_thresholds(
        min_support=None,
        min_current_count=None,
        min_baseline_count=None,
    ) == [(10, 10, 10)]


def test_min_support_accepts_comma_separated_thresholds() -> None:
    assert resolve_support_thresholds(
        min_support=["10,20", "30"],
        min_current_count=None,
        min_baseline_count=None,
    ) == [(10, 10, 10), (20, 20, 20), (30, 30, 30)]


def test_specific_support_thresholds_override_min_support() -> None:
    assert resolve_support_thresholds(
        min_support="10",
        min_current_count=5,
        min_baseline_count=50,
    ) == [(0, 5, 50)]
