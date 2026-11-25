import hashlib
import json
import re
import shutil
import sys
from pathlib import Path

import pandas as pd
import pytest
from refactor_fixture import CORPUS, TARGETS
from typer.testing import CliRunner

from tracecc.cli import app
from tracecc.runfile import RunFileError, load_run_file

RUN_TOML = """\
database = "data/fixture.duckdb"

[dataset]
file = "data/corpus.csv"
id_col = "document_id"
text_col = "text"

[index]
rules = "rules/targets.txt"

[embed]
model = "fake-model"
context_radius = 32

[report]
out = "reports/fixture.html"
axis = "$.timestamp:date"
bins = "3M"
show_fields = ["$.source"]
null_permutations = 0
title = "Fixture run"
"""


class FakeTransformerSpanEmbedder:
    """Stands in for the transformer: a vector derived from each context's text."""

    instances = 0

    def __init__(self, model_name: str, **kwargs: object) -> None:
        FakeTransformerSpanEmbedder.instances += 1

    def encode(self, contexts):
        vectors = []
        for context in contexts:
            digest = hashlib.sha256(context.text.encode("utf-8")).digest()
            vectors.append([byte / 255.0 + 0.01 for byte in digest])
        return vectors, [None] * len(contexts)


@pytest.fixture
def project(tmp_path, monkeypatch):
    """A working directory with a run file, a corpus, rules and a fake embedder."""
    import tracecc.embeddings

    monkeypatch.setattr(tracecc.embeddings, "TransformerSpanEmbedder", FakeTransformerSpanEmbedder)
    monkeypatch.chdir(tmp_path)
    (tmp_path / "data").mkdir()
    (tmp_path / "rules").mkdir()
    (tmp_path / "runs").mkdir()
    shutil.copy(CORPUS, tmp_path / "data/corpus.csv")
    shutil.copy(TARGETS, tmp_path / "rules/targets.txt")
    (tmp_path / "runs/fixture.toml").write_text(RUN_TOML, encoding="utf-8")
    return tmp_path


def _write_run(directory: Path, text: str) -> Path:
    path = directory / "run.toml"
    path.write_text(text, encoding="utf-8")
    return path


def _run(*args: str):
    return CliRunner().invoke(app, ["run", "runs/fixture.toml", "--no-progress", *args])


def test_a_valid_run_file_fills_defaults_and_keeps_relative_paths(tmp_path) -> None:
    run = load_run_file(_write_run(tmp_path, RUN_TOML))

    # Relative paths stay relative to the working directory, not the run file.
    assert run.database == Path("data/fixture.duckdb")
    assert run.dataset.file == Path("data/corpus.csv")
    assert run.index.rules == Path("rules/targets.txt")
    assert run.report.out == Path("reports/fixture.html")
    assert run.dataset.title_col is None
    assert run.prepare is None
    assert run.embed.dtype == "float32"
    assert run.embed.context_radius == 32
    assert run.report.max_sample == 50000
    assert run.report.show_fields == ["$.source"]
    assert run.report.filters == []
    assert run.report.resolution is None
    assert (run.report.change_permutations, run.report.bootstrap_resamples) == (None, None)


def test_a_whole_number_resolution_is_read_as_a_number(tmp_path) -> None:
    text = RUN_TOML.replace('bins = "3M"', 'bins = "3M"\nresolution = 1')

    assert load_run_file(_write_run(tmp_path, text)).report.resolution == 1.0


def test_prepare_substitutes_the_dataset_file(tmp_path) -> None:
    text = RUN_TOML.replace(
        'file = "data/corpus.csv"',
        'file = "data/corpus.csv"\n'
        'prepare = ["python", "prep.py", "--output", "{file}", "--out={file}", "{other}"]',
    )

    run = load_run_file(_write_run(tmp_path, text))

    assert run.prepare == [
        "python", "prep.py", "--output", "data/corpus.csv", "--out=data/corpus.csv", "{other}"
    ]


@pytest.mark.parametrize(
    ("old", "new", "message"),
    [
        ('text_col = "text"', 'text_col = "text"\ntext_column = "body"',
         "unknown key dataset.text_column"),
        ('database = "data/fixture.duckdb"', 'database = "x.duckdb"\ndatabse = "y"',
         "unknown key databse"),
        ("[embed]", "[embedding]", "unknown key embedding"),
        ("context_radius = 32", 'context_radius = "32"', "embed.context_radius must be an integer"),
        ("null_permutations = 0", "null_permutations = true",
         "report.null_permutations must be an integer"),
        ('show_fields = ["$.source"]', 'show_fields = "$.source"',
         "report.show_fields must be a list of strings"),
        ('rules = "rules/targets.txt"', "rules = 3", "index.rules must be a string"),
        ('rules = "rules/targets.txt"', "", "missing required key index.rules"),
        ('model = "fake-model"', 'dtype = "int8"', "embed.dtype must be one of"),
        ('bins = "3M"', 'bins = "3 months"', "report.bins: Bins '3 months' must be"),
        ("null_permutations = 0", "null_permutations = -1",
         "report.null_permutations must be at least 0"),
        ('bins = "3M"', 'bins = "3M"\nresolution = "0.4"', "report.resolution must be a number"),
        ('bins = "3M"', 'bins = "3M"\nresolution = true', "report.resolution must be a number"),
        ('bins = "3M"', 'bins = "3M"\nresolution = 0', "report.resolution must be positive"),
        ('bins = "3M"', 'bins = "3M"\nchange_permutations = 0',
         "report.change_permutations must be at least 1"),
        ('bins = "3M"', 'bins = "3M"\nbootstrap_resamples = 2.5',
         "report.bootstrap_resamples must be an integer"),
        ('bins = "3M"', 'bins = "3M"\nresample_by = "source"',
         "report.resample_by must be a JSON path"),
        ('bins = "3M"', 'bins = "3M"\ncomparison = "source=Morning Post"',
         "report.comparison: Filter 'source=Morning Post' must start with a JSON path"),
    ],
)
def test_invalid_run_files_name_the_key(tmp_path, old, new, message) -> None:
    assert old in RUN_TOML
    with pytest.raises(RunFileError, match=message.replace("$", r"\$")):
        load_run_file(_write_run(tmp_path, RUN_TOML.replace(old, new)))


def test_run_writes_the_report_and_a_second_run_does_no_new_work(project) -> None:
    first = _run()

    assert first.exit_code == 0, first.output
    for step in ["[1/5] prepare: skipped", "[2/5] ingest", "[3/5] index", "[4/5] embed",
                 "[5/5] report"]:
        assert step in first.output
    assert "Ingested 30 documents" in first.output
    assert "Indexed 0 new occurrences" not in first.output
    assert "Embedded 0 occurrences" not in first.output
    report = project / "reports/fixture.html"
    assert "<title>Fixture run</title>" in report.read_text(encoding="utf-8")

    report.unlink()
    second = _run("--devices", "cpu", "--batch-size", "4")

    assert second.exit_code == 0, second.output
    assert "already complete" in second.output
    assert "Indexed 0 new occurrences" in second.output
    assert "Embedded 0 occurrences" in second.output
    assert report.exists()


def test_the_run_files_resolution_clusters_the_report_and_is_stated(project) -> None:
    run_file = project / "runs/fixture.toml"
    run_file.write_text(
        RUN_TOML.replace('bins = "3M"', 'bins = "3M"\nresolution = 0.6'), encoding="utf-8"
    )

    result = _run()

    assert result.exit_code == 0, result.output
    report = (project / "reports/fixture.html").read_text(encoding="utf-8")
    assert "Resolution: 0.6 x the graph's edge density" in result.output
    assert "resolution 0.6 x the graph&#x27;s density" in report
    assert "CPM resolution 0.6 x density" in report


def test_the_run_files_test_sizes_reach_the_report_and_are_stated(project) -> None:
    run_file = project / "runs/fixture.toml"
    run_file.write_text(RUN_TOML.replace(
        'bins = "3M"', 'bins = "3M"\nchange_permutations = 40\nbootstrap_resamples = 30'
    ), encoding="utf-8")

    result = _run()

    assert result.exit_code == 0, result.output
    report = (project / "reports/fixture.html").read_text(encoding="utf-8")
    assert "Change tests: 40 permutations, 30 bootstrap resamples" in result.output
    assert "(40 permutations of the bins between resampling units)" in report
    assert "share of 30 bootstrap resamples of units" in report


def test_a_run_with_two_seeds_says_where_each_usage_recurs(project) -> None:
    run_file = project / "runs/fixture.toml"
    run_file.write_text(
        RUN_TOML.replace('bins = "3M"', 'bins = "3M"\nseeds = 2'), encoding="utf-8"
    )

    result = _run()

    assert result.exit_code == 0, result.output
    report = (project / "reports/fixture.html").read_text(encoding="utf-8")
    assert "Runs: 2, with seeds 13, 113" in result.output
    assert re.search(r"recurs in [12] of 2 runs", report)
    assert "Agreement between runs" in report


def test_a_run_compares_only_the_parts_its_agreement_names(project) -> None:
    run_file = project / "runs/fixture.toml"
    run_file.write_text(RUN_TOML.replace(
        'bins = "3M"', 'bins = "3M"\nseeds = 2\nagreement = ["frequency"]'
    ), encoding="utf-8")

    result = _run()

    assert result.exit_code == 0, result.output
    report = (project / "reports/fixture.html").read_text(encoding="utf-8")
    assert "Agreement: frequency" in result.output
    assert not re.search(r"recurs in \d of 2 runs", report)


def test_an_unknown_agreement_part_is_named(tmp_path) -> None:
    path = _write_run(tmp_path, RUN_TOML.replace(
        'bins = "3M"', 'bins = "3M"\nagreement = ["usages", "senses"]'
    ))

    with pytest.raises(RunFileError, match=r"report\.agreement takes usages, words, "
                       r"frequency, drift, not senses"):
        load_run_file(path)


def test_prepare_runs_only_when_neither_file_nor_database_exists(project) -> None:
    corpus = project / "data/corpus.csv"
    source = project / "source.csv"
    corpus.rename(source)
    (project / "prep.py").write_text(
        "import shutil, sys\nprint('preparing')\nshutil.copy('source.csv', sys.argv[1])\n",
        encoding="utf-8",
    )
    run_file = project / "runs/fixture.toml"
    run_file.write_text(
        RUN_TOML.replace(
            'file = "data/corpus.csv"',
            f'file = "data/corpus.csv"\nprepare = ["{Path(sys.executable).as_posix()}", '
            '"prep.py", "{file}"]',
        ),
        encoding="utf-8",
    )

    prepared = _run()
    assert prepared.exit_code == 0, prepared.output
    assert "[1/5] prepare: " in prepared.output and "prep.py data/corpus.csv" in prepared.output
    assert corpus.exists()

    # A copied database without the raw data: no prepare, no ingest, the rest runs.
    corpus.unlink()
    (project / "reports/fixture.html").unlink()
    copied = _run()

    assert copied.exit_code == 0, copied.output
    assert "[1/5] prepare: skipped (data/fixture.duckdb exists)" in copied.output
    assert "[2/5] ingest: skipped (data/corpus.csv is missing" in copied.output
    assert not corpus.exists()
    assert "Indexed 0 new occurrences" in copied.output
    assert "Embedded 0 occurrences" in copied.output
    assert (project / "reports/fixture.html").exists()


def test_a_failing_prepare_stops_the_run(project) -> None:
    (project / "data/corpus.csv").unlink()
    (project / "runs/fixture.toml").write_text(
        RUN_TOML.replace(
            'file = "data/corpus.csv"',
            f'file = "data/corpus.csv"\nprepare = ["{Path(sys.executable).as_posix()}", '
            '"-c", "pass"]',
        ),
        encoding="utf-8",
    )

    result = _run()

    assert result.exit_code == 1
    assert "prepare finished but did not write data/corpus.csv" in result.output
    assert not (project / "data/fixture.duckdb").exists()


def test_missing_file_and_database_without_prepare_is_a_clear_error(project) -> None:
    (project / "data/corpus.csv").unlink()

    result = _run()

    assert result.exit_code == 1
    assert (
        "Error: neither data/corpus.csv nor data/fixture.duckdb exists, "
        "and runs/fixture.toml has no dataset.prepare"
    ) in result.output
    assert "[3/5]" not in result.output


def test_an_invalid_run_file_fails_before_any_step(project) -> None:
    (project / "runs/fixture.toml").write_text("typo = 1\n" + RUN_TOML, encoding="utf-8")

    result = _run()

    assert result.exit_code == 1
    assert "unknown key typo" in result.output
    assert "[1/5]" not in result.output


@pytest.mark.parametrize(
    "name", ["kwmatch", "speriodika-poverty", "social-services-poverty", "global-warming"]
)
def test_the_shipped_run_files_are_valid(name, monkeypatch) -> None:
    root = Path(__file__).resolve().parents[1]
    monkeypatch.chdir(root)

    run = load_run_file(Path(f"runs/{name}.toml"))

    assert run.index.rules.is_file()
    assert run.prepare is not None and Path(run.prepare[1]).is_file()
    assert str(run.dataset.file) in run.prepare


def test_the_shipped_machine_files_are_valid() -> None:
    from tracecc.runfile import load_machine_file

    root = Path(__file__).resolve().parents[1]
    machine = load_machine_file(root / "machines/single-gpu.toml")
    assert machine.batch_size == 2048
    assert machine.index_workers == 8


@pytest.mark.parametrize(
    ("text", "message"),
    [
        ("batch_sise = 8\n", "unknown key machine.batch_sise"),
        ('batch_size = "8"\n', "machine.batch_size must be an integer"),
        ("index_workers = 0\n", "machine.index_workers must be positive"),
        ("devices = 0\n", "machine.devices must be a string"),
    ],
)
def test_invalid_machine_files_name_the_key(tmp_path, text, message) -> None:
    from tracecc.runfile import load_machine_file

    path = tmp_path / "machine.toml"
    path.write_text(text, encoding="utf-8")
    with pytest.raises(RunFileError, match=message):
        load_machine_file(path)


def test_flags_override_the_machine_file_and_reach_the_steps(project, monkeypatch) -> None:
    import tracecc.runfile

    seen: dict[str, object] = {}

    def fake_run_analysis(run, machine, *, show_progress=True):
        seen["machine"] = machine

    monkeypatch.setattr(tracecc.runfile, "run_analysis", fake_run_analysis)
    Path("machine.toml").write_text(
        'devices = "0"\nbatch_size = 2048\nindex_workers = 8\nduckdb_threads = 4\n',
        encoding="utf-8",
    )
    result = CliRunner().invoke(
        app, ["run", "runs/fixture.toml", "--machine", "machine.toml", "--batch-size", "64"]
    )
    assert result.exit_code == 0, result.output
    machine = seen["machine"]
    assert (machine.devices, machine.batch_size, machine.index_workers, machine.duckdb_threads) == (
        "0", 64, 8, 4
    )


def test_machine_settings_reach_index_and_embed(project, monkeypatch) -> None:
    import tracecc.runfile
    from tracecc.runfile import Machine, load_run_file

    calls: dict[str, dict] = {}
    monkeypatch.setattr(
        tracecc.runfile, "index_database", lambda *a, **kw: calls.setdefault("index", kw)
    )
    monkeypatch.setattr(
        tracecc.runfile, "embed_database", lambda *a, **kw: calls.setdefault("embed", kw)
    )
    monkeypatch.setattr(tracecc.runfile, "write_sense_report", lambda *a, **kw: None)
    monkeypatch.delenv("TRACECC_DUCKDB_THREADS", raising=False)
    tracecc.runfile.run_analysis(
        load_run_file(Path("runs/fixture.toml")),
        Machine(devices="1", batch_size=2048, index_workers=8, duckdb_threads=4),
        show_progress=False,
    )
    assert calls["index"]["index_workers"] == 8
    assert calls["embed"]["batch_size"] == 2048
    assert calls["embed"]["embedding_devices"] == "1"
    import os

    assert os.environ["TRACECC_DUCKDB_THREADS"] == "4"
    monkeypatch.delenv("TRACECC_DUCKDB_THREADS")


def _exported(project, selection: dict, *args: str):
    spec = project / "reports/selection.json"
    spec.write_text(json.dumps({"assignments": "fixture.assignments.parquet", **selection}),
                    encoding="utf-8")
    return CliRunner().invoke(app, ["export", str(spec), "--out", "out.csv", *args])


def test_a_report_writes_the_usage_of_each_sampled_occurrence_next_to_its_page(project) -> None:
    from tracecc.export import read_assignments

    assert _run().exit_code == 0
    report = (project / "reports/fixture.html").read_text(encoding="utf-8")
    assigned, metadata = read_assignments(project / "reports/fixture.assignments.parquet")

    assert 'data-assignments="fixture.assignments.parquet"' in report
    assert list(assigned.columns) == ["concept_id", "occurrence_id", "usage", "word"]
    assert not assigned.duplicated(["concept_id", "occurrence_id"]).any()
    assert metadata["report"]["bins"] == "3M"
    for concept, usages in metadata["usages"].items():
        sizes = assigned[assigned["concept_id"] == concept]["usage"].value_counts()
        assert {usage["label"]: usage["size"] for usage in usages}.items() <= dict(sizes).items()


def test_the_assignments_keep_each_occurrences_drift_positions(tmp_path, monkeypatch) -> None:
    from tracecc import export

    monkeypatch.setattr(export, "spans_digest", lambda _connection, _ids: "digest")
    path = tmp_path / "r.assignments.parquet"
    export.write_assignments(path, None, [
        ("a", 1, "U1", "w", (0.5, -1.25)), ("b", 2, "U1", "w", (2.0,)), ("c", 3, "U1", "w", ()),
    ], {"report": {}})
    assigned, _metadata = export.read_assignments(path)

    assert list(assigned.columns[-2:]) == ["drift_axis_1", "drift_axis_2"]
    assert assigned["drift_axis_1"].tolist()[:2] == [0.5, 2.0]
    assert assigned["drift_axis_2"].isna().tolist() == [False, True, True]


def test_an_export_selects_usages_and_bins_and_adds_passages(project) -> None:
    from tracecc.export import read_assignments

    assert _run().exit_code == 0
    assigned, _metadata = read_assignments(project / "reports/fixture.assignments.parquet")
    concept = assigned["concept_id"].iloc[0]
    usage = assigned[assigned["concept_id"] == concept]["usage"].iloc[0]

    everything = _exported(project, {"concepts": [concept]})
    assert everything.exit_code == 0, everything.output
    rows = pd.read_csv(project / "out.csv", encoding="utf-8-sig")
    assert len(rows) == (assigned["concept_id"] == concept).sum()
    assert rows["match"].notna().all() and (rows["left"].fillna("") != "").any()

    bins = sorted(rows["bin"].unique())
    narrow = _exported(project, {"concepts": [concept], "usages": [usage],
                                 "bins": [bins[0], bins[0]], "columns": ["$.source"]})
    assert narrow.exit_code == 0, narrow.output
    selected = pd.read_csv(project / "out.csv", encoding="utf-8-sig")
    assert set(selected["usage"]) <= {usage} and set(selected["bin"]) <= {bins[0]}
    assert "source" in selected.columns
    assert len(selected) == ((rows["usage"] == usage) & (rows["bin"] == bins[0])).sum()


def test_an_export_refuses_rules_that_changed_since_the_report(project) -> None:
    assert _run().exit_code == 0
    rules = project / "rules/targets.txt"
    rules.write_text(rules.read_text(encoding="utf-8") + "\n# edited\n", encoding="utf-8")

    result = _exported(project, {})

    assert result.exit_code != 0
    assert "changed since the report" in result.output


def test_the_served_report_exports_a_selection_as_a_download(project) -> None:
    import threading
    import urllib.request

    from tracecc.serve import report_server

    assert _run().exit_code == 0
    server = report_server(project / "reports/fixture.html", port=0)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{server.server_address[1]}"
    try:
        assert json.load(urllib.request.urlopen(f"{base}/export")) == {"export": True}
        request = urllib.request.Request(f"{base}/export", data=json.dumps({
            "assignments": "fixture.assignments.parquet", "format": "jsonl",
        }).encode(), method="POST")
        with urllib.request.urlopen(request) as response:
            lines = response.read().decode("utf-8").splitlines()
            assert "attachment" in response.headers["Content-Disposition"]
        assert len(lines) == int(response.headers["X-Export-Rows"]) > 0
        assert {"concept_id", "usage", "bin", "match"} <= json.loads(lines[0]).keys()
        outside = urllib.request.Request(f"{base}/export", data=json.dumps({
            "assignments": "../fixture.assignments.parquet"}).encode(), method="POST")
        with pytest.raises(urllib.error.HTTPError) as refused:
            urllib.request.urlopen(outside)
        assert refused.value.code == 400
    finally:
        server.shutdown()
        server.server_close()
