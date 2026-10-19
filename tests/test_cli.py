from typer.testing import CliRunner

from tracecc.cli import app


def test_version() -> None:
    result = CliRunner().invoke(app, ["version"])

    assert result.exit_code == 0
    assert "0.1.0" in result.stdout


def test_sense_report_help_uses_document_embedding_run() -> None:
    result = CliRunner().invoke(app, ["sense-report", "--help"])

    assert result.exit_code == 0
    assert "Render a sense-cluster report over the report axis" in result.stdout
    assert "--axis" in result.stdout and "--ordering" not in result.stdout
    assert "--bins" in result.stdout and "--ranking-bin" not in result.stdout


def test_sense_report_refuses_representatives_without_vectors(tmp_path) -> None:
    import duckdb
    import pandas as pd

    from tracecc.db import ensure_schema
    from tracecc.dedup import ensure_grouped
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
        INSERT INTO documents (document_id, title, body, metadata, source_file)
        SELECT document_id, NULL, body, json_object('date', timestamp), 'test' FROM frame
        ORDER BY timestamp
        """
    )
    rules = ["-*", "+tesla:concept=tesla", "-Nikola Tesla:concept=tesla,scope=document"]
    run_occurrence_indexing_pipeline(connection, rules_from_lines(rules))
    ensure_grouped(connection)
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
         "--targets", str(targets), "--axis", "$.date:date"],
    )

    assert result.exit_code == 1
    assert "1 representative occurrence(s) have no vector: tesla (1)" in result.output
    assert not (tmp_path / "r.html").exists()


def _keyword_corpus(tmp_path):
    import pandas as pd

    corpus = tmp_path / "keywords.parquet"
    pd.DataFrame(
        {
            "uuid": ["a", "b", "c"],
            "published": ["2020-01-01T10:00:00.000Z", "", "not a date"],
            "created": ["2019-01-01", "2020-02-02T00:00:00Z", "2020-03-03"],
            "categories": ["['tesla']", "['other']", "[]"],
            "media_name": ["Delo", "Večer", None],
            "title": ["Tesla", "", None],
            "body": ["Tesla in Europe.", "Tesla again.", None],
        }
    ).to_parquet(corpus)
    return corpus


def test_generic_ingest_index_and_embed_commands(tmp_path) -> None:
    import json

    import duckdb

    from tracecc.resolution import CONCEPT_OCCURRENCES, ensure_concept_occurrences

    db = tmp_path / "trace.duckdb"
    corpus = _keyword_corpus(tmp_path)
    targets = tmp_path / "targets.txt"
    targets.write_text("-*\n+tesla:concept=tesla\n", encoding="utf-8")
    runner = CliRunner()

    ingested = runner.invoke(
        app,
        [
            "ingest", str(corpus), "--db", str(db), "--id-col", "uuid", "--title-col", "title",
            "--text-col", "body",
        ],
    )
    bad_axis = runner.invoke(
        app,
        ["sense-report", "--db", str(db), "--out", str(tmp_path / "r.html"),
         "--axis", "$.x:weekday"],
    )
    corpus_order_report = runner.invoke(
        app, ["sense-report", "--db", str(db), "--out", str(tmp_path / "r.html")]
    )
    unchecked = runner.invoke(app, ["index", "--db", str(db), "--targets", str(targets),
                                    "--check-config"])
    indexed = runner.invoke(
        app,
        ["index", "--db", str(db), "--targets", str(targets), "--no-progress"],
    )
    current = runner.invoke(
        app,
        ["index", "--db", str(db), "--targets", str(targets), "--check-config"],
    )
    targets.write_text(targets.read_text() + "\n+NATO:concept=nato\n")
    changed = runner.invoke(app, ["index", "--db", str(db), "--targets", str(targets),
                                  "--check-config"])
    embed_check = runner.invoke(app, ["embed", "--db", str(db), "--check-config"])

    assert ingested.exit_code == 0, ingested.output
    assert "Ingested 3 documents" in ingested.output
    assert bad_axis.exit_code == 2
    assert "Unknown metadata dtype" in bad_axis.output
    assert unchecked.output.strip() == "index config: missing"
    assert indexed.exit_code == 0, indexed.output
    assert current.output.strip() == "index config: current"
    assert changed.output.strip() == "index config: changed"
    assert embed_check.output.strip() == "embedding config: missing"
    connection = duckdb.connect(str(db))
    rows = connection.execute(
        "SELECT document_id, position, title, body, metadata FROM documents ORDER BY 1"
    ).fetchall()
    # Dates stay raw in metadata; ID, title and text stay out of it.
    assert [row[:4] for row in rows] == [
        ("a", 1, "Tesla", "Tesla in Europe."),
        ("b", 2, None, "Tesla again."),
        ("c", 3, None, ""),
    ]
    assert json.loads(rows[2][4]) == {
        "published": "not a date",
        "created": "2020-03-03",
        "categories": "[]",
        "media_name": None,
    }
    connection.close()
    # Without --axis a report uses corpus order; before indexing it stops clearly.
    assert corpus_order_report.exit_code == 1
    assert "no concept rules are stored" in corpus_order_report.output
    connection = duckdb.connect(str(db))
    ensure_concept_occurrences(connection)
    # Text rules qualify both documents, regardless of their metadata labels.
    assert connection.execute(
        f"SELECT document_id FROM {CONCEPT_OCCURRENCES} ORDER BY document_id"
    ).fetchall() == [("a",), ("b",)]
    connection.close()


def test_embed_refuses_an_unindexed_database(tmp_path) -> None:
    result = CliRunner().invoke(app, ["embed", "--db", str(tmp_path / "empty.duckdb")])

    assert result.exit_code == 1
    assert "no occurrences are indexed" in result.output


def test_embedding_device_names_normalize_cuda_ordinals() -> None:
    from tracecc.cli import embedding_device_names

    assert embedding_device_names("0,1,cuda:2,cpu") == ["cuda:0", "cuda:1", "cuda:2", "cpu"]
    assert embedding_device_names("") == []


def test_sense_report_states_its_axis_filters_and_exclusions(tmp_path) -> None:
    import duckdb
    from refactor_fixture import build_fixture_database

    db = tmp_path / "fixture.duckdb"
    connection = duckdb.connect(str(db))
    build_fixture_database(connection)
    connection.close()
    out = tmp_path / "report.html"

    result = CliRunner().invoke(
        app,
        [
            "sense-report", "--db", str(db), "--out", str(out),
            "--axis", '$."publication date"', "--bins", "3M",
            "--filter", "$.source=Morning Post,Daily Echo,Evening Herald",
            "--null-permutations", "0",
        ],
    )

    assert result.exit_code == 0, result.output
    assert (
        'Axis: $."publication date", dtype date (detected: 100% of 12 non-empty values '
        "parsed as dates)." in result.output
    )
    assert "year-only value in bins finer than a year: 1 of" in result.output
    html = out.read_text(encoding="utf-8")
    assert "Report settings" in html
    assert "<th>Filters</th><td>$.source=Morning Post,Daily Echo,Evening Herald" in html


def test_corpus_order_sense_report_uses_position_bins_and_warns_about_files(tmp_path) -> None:
    import re

    import duckdb
    from refactor_fixture import build_fixture_database

    db = tmp_path / "fixture.duckdb"
    connection = duckdb.connect(str(db))
    build_fixture_database(connection)  # The corpus and its update are two source files.
    connection.close()
    out = tmp_path / "report.html"

    result = CliRunner().invoke(
        app,
        ["sense-report", "--db", str(db), "--out", str(out), "--bins", "4",
         "--null-permutations", "0"],
    )
    bad_bins = CliRunner().invoke(
        app, ["sense-report", "--db", str(db), "--out", str(out), "--bins", "1Y"]
    )
    position = CliRunner().invoke(
        app, ["sense-report", "--db", str(db), "--out", str(out), "--axis", "position"]
    )

    assert result.exit_code == 0, result.output
    assert "Axis: none (corpus order, ingestion position)." in result.output
    html = out.read_text(encoding="utf-8")
    assert '<p class="reportWarning">Warning: corpus order mixes 2 source files' in html
    assert "4 equal-width position bins" in html
    assert "in corpus order" in html
    # Examples are placed by position; no corpus date appears anywhere.
    assert 'class="exampleTimestamp">position ' in html
    assert "2020-0" not in re.sub(r'src="data:[^"]*"', "", html)
    assert bad_bins.exit_code == 1
    assert "corpus order (no --axis) takes a count" in bad_bins.output
    assert position.exit_code == 2
    assert "omit --axis to use corpus order" in position.output



def test_sense_report_compares_groups_on_the_same_clusters(tmp_path) -> None:
    import html as html_lib
    import json
    import re

    import duckdb
    from refactor_fixture import build_fixture_database

    db = tmp_path / "fixture.duckdb"
    connection = duckdb.connect(str(db))
    build_fixture_database(connection)
    connection.close()
    out = tmp_path / "report.html"
    base = ["sense-report", "--db", str(db), "--out", str(out), "--null-permutations", "0"]

    result = CliRunner().invoke(
        app,
        [*base, "--axis", "$.timestamp:date", "--bins", "3M",
         "--comparison", "$.source=Morning Post,Daily Echo", "--resample-by", "$.source"],
    )
    category = CliRunner().invoke(
        app, [*base, "--axis", "$.source:category", "--comparison", "$.source=Morning Post"]
    )

    assert result.exit_code == 0, result.output
    page = out.read_text(encoding="utf-8")
    assert "<th>Comparison</th><td>$.source=Morning Post,Daily Echo" in page
    assert "<th>Resampling unit</th><td>$.source; permutation tests" in page
    # Each setting says how else it can be set, from the dataset's own fields.
    assert "<th>Other options</th>" in page and "<th>Seed</th><td>13</td>" in page
    resample = re.search(r"--resample-by \(run file: report.resample_by\): ([^<]*)", page)
    assert resample and "$.source" in resample.group(1)
    assert page.count('<div class="senseComparison"></div>') == page.count("data-sense-mix=")
    mixes = [
        json.loads(html_lib.unescape(value))
        for value in re.findall(r'data-sense-mix="([^"]*)"', page)
    ]
    assert mixes
    assert page.count('<div class="changePoints">') == len(mixes)
    # One tab per concept after the overview, each linked from the tab bar.
    assert page.count('<section class="tab target" id="') == len(mixes)
    assert '<a href="#overview">Overview</a>' in page
    assert '<section class="legend dataset"><h2>Dataset</h2>' in page
    assert "Matched occurrences" in page and "Exact duplicates" in page
    for concept in re.findall(r'<section class="tab target" id="([^"]*)"', page):
        assert f'<a href="#{concept}">' in page
    # Every "How?" link from a concept tab leads to a method on the overview.
    links = set(re.findall(r'class="methodLink" href="#(method-[a-z]+)"', page))
    assert {"method-changes", "method-frequency", "method-usages"} <= links
    for link in links:
        assert f'id="{link}"' in page
    frequencies = [
        json.loads(html_lib.unescape(value))
        for value in re.findall(r'data-frequency="([^"]*)"', page)
    ]
    assert len(frequencies) == len(mixes)
    for frequency, mix in zip(frequencies, mixes, strict=True):
        assert frequency["bins"] == mix["bins"]
        # Every sampled occurrence is in the frequency, over positive word counts.
        assert sum(frequency["occurrences"]) >= sum(map(sum, mix["counts"]))
        assert all(rate is None or words > 0
                   for rate, words in zip(frequency["rates"], frequency["words"], strict=True))
    assert all(mix["breakpoints"] == [] or max(mix["breakpoints"]) < len(mix["bins"])
               for mix in mixes)
    for mix in mixes:
        assert mix["groups"][:2] == ["Morning Post", "Daily Echo"]
        assert set(mix["groups"][2:]) <= {"All others"}
        # Every sampled occurrence falls in exactly one group.
        summed = [
            [sum(group[b][s] for group in mix["groupCounts"]) for s in range(len(mix["senses"]))]
            for b in range(len(mix["bins"]))
        ]
        assert summed == mix["counts"]
    assert category.exit_code == 1
    assert "A comparison needs a date axis or corpus order" in category.output
