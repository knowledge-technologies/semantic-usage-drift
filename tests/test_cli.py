from typer.testing import CliRunner

from tracecc.cli import app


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
