import re
from pathlib import Path

import duckdb
import pandas as pd
import pytest

import tracecc.matcher as target_rules
from tracecc.db import ensure_schema
from tracecc.ingest import ingest_corpus
from tracecc.matcher import (
    SurfaceAllow,
    _concepts_for_categories,
    _iter_phrase_spans,
    _surface_target_regex,
    compile_matcher,
)
from tracecc.occurrences import scan_patterns
from tracecc.resolution import resolve_concepts
from tracecc.rules import (
    EXPANSION_LIMIT,
    TargetRuleWarning,
    escape_target,
)
from tracecc.target_rules import (
    TargetRuleError,
    load_target_rules,
    resolve_text_occurrences,
    rules_from_lines,
    run_occurrence_indexing_pipeline,
)


@pytest.mark.parametrize(
    "target",
    ["tesla", "t", "_", "Тесла", "é", "a_b", "U.S.A.", "САД-у", "United States", ".net"],
)
def test_literal_first_regex_preserves_boundary_spans(target: str) -> None:
    escaped = r"\s+".join(re.escape(part) for part in target.split())
    word_prefix = target[0].isalnum() or target[0] == "_"
    phrase_pattern = (r"(?<!\w)" if word_prefix else "") + escaped + r"(?!\w)"
    surface_pattern = (
        rf"(?<![\w-]){re.escape(target)}(?![\w-])"
        if target.isalnum() or target == "_"
        else phrase_pattern
    )
    variants = [target, target.replace(" ", "\t\n ")]
    boundaries = ["", " ", "\n", "-", "_", "a", "é", "Ж", "1", ".", "\u200b"]
    text = "\n".join(
        left + variant + right
        for variant in variants
        for left in boundaries
        for right in boundaries
    )
    expected = [match.span() for match in re.finditer(surface_pattern, text)]
    actual = [match.span() for match in re.finditer(_surface_target_regex(target), text)]
    assert actual == expected
    assert [(span.start, span.end) for span in _iter_phrase_spans(
        text, target, case_sensitive=True
    )] == [match.span() for match in re.finditer(phrase_pattern, text)]


def test_fast_surface_skips_deny_checks_and_normalization_without_allow_match(monkeypatch) -> None:
    rules = rules_from_lines(
        [
            "+Tesla:case=sensitive,concept=tesla",
            "-Nikola Tesla:concept=tesla,scope=document",
            "-Tesla Electric:concept=tesla",
        ]
    )
    index = compile_matcher(rules)
    assert index is not None

    def unexpected_work(*args, **kwargs):
        pytest.fail("unmatched concepts must not normalize text or evaluate deny rules")

    monkeypatch.setattr(target_rules, "normalize_for_match_with_offsets", unexpected_work)
    assert index.resolve("Unrelated news article") == []


@pytest.mark.parametrize("sensitive", [False, True])
def test_surface_alternation_without_captures_preserves_rule_metadata(sensitive: bool) -> None:
    suffix = ":concept=place" + (",case=sensitive" if sensitive else "")
    rules = rules_from_lines(
        ["+United States" + suffix, "+United States of America" + suffix,
         "+USA" + suffix, "+USA" + suffix, "+Straße" + suffix]
    )
    matcher = compile_matcher(rules)
    instruction = matcher.instructions[0]
    assert isinstance(instruction, SurfaceAllow)
    assert instruction.regex.groups == 0
    text = "xUSA United\tStates of America; United\nStates; USA; Straße"
    occurrences = matcher.resolve(text)
    assert [(item.matched_term, item.order) for item in occurrences] == [
        ("United\tStates of America", 1), ("United\nStates", 0), ("USA", 3), ("Straße", 4)
    ]
    assert all(text[item.span.start:item.span.end] == item.matched_term for item in occurrences)


def test_capture_free_metadata_keeps_first_equivalent_whitespace_branch() -> None:
    rules = rules_from_lines(
        ["+New York:concept=place,case=sensitive",
         "+New  York:concept=place,case=sensitive"]
    )
    occurrences = compile_matcher(rules).resolve("New\tYork; New York")
    # The longer spelling sorts first even though both regexes accept each hit.
    assert [(item.matched_term, item.order) for item in occurrences] == [
        ("New\tYork", 1), ("New York", 1)
    ]


def test_fast_surface_unselected_insensitive_concept_does_not_normalize(monkeypatch) -> None:
    rules = rules_from_lines(
        [
            "+Tesla:case=sensitive,concept=tesla",
            "-Nikola Tesla:case=sensitive,concept=tesla,scope=document",
            "+warming:concept=climate",
        ]
    )
    index = compile_matcher(rules)
    assert index is not None

    def unexpected_normalization(*args):
        pytest.fail("selected case-sensitive rules must not normalize the document")

    monkeypatch.setattr(target_rules, "normalize_for_match_with_offsets", unexpected_normalization)
    records = index.resolve("Tesla warming", categories="['tesla']", restrict_to_categories=True)
    assert [(item.concept_id, item.span.start, item.span.end) for item in records] == [
        ("tesla", 0, 5),
    ]


@pytest.mark.parametrize("blocked", [False, True])
def test_fast_surface_lazy_normalization_preserves_mixed_case_rule_spans(
    monkeypatch, blocked
) -> None:
    rules = rules_from_lines(
        [
            "+Tesla Motors:case=sensitive,concept=tesla",
            "+strasse:concept=tesla",
            "-blocked:concept=tesla,scope=document",
            "-fake strasse:concept=tesla",
        ]
    )
    index = compile_matcher(rules)
    assert index is not None
    normalize = target_rules.normalize_for_match_with_offsets
    calls = []

    def counted_normalization(text):
        calls.append(text)
        return normalize(text)

    monkeypatch.setattr(target_rules, "normalize_for_match_with_offsets", counted_normalization)
    text = "\u2026 Tesla Motors, Stra\u00dfe, fake Stra\u00dfe" + (" BLOCKED" if blocked else "")
    records = index.resolve(text)
    expected = [] if blocked else ["Tesla Motors", "Stra\u00dfe"]
    assert [item.matched_term for item in records] == expected
    assert calls == [text]


@pytest.mark.parametrize("index_workers", [1, 2])
@pytest.mark.parametrize(
    "long_sensitive,short_sensitive", [(False, False), (True, False), (False, True), (True, True)]
)
def test_nested_concept_variants_count_once(
    tmp_path: Path, index_workers: int, long_sensitive: bool, short_sensitive: bool
) -> None:
    text = "\u2026 United States of America; United States; USA."
    rules = rules_from_lines(
        [
            "-*",
            "+United States:concept=zda" + (",case=sensitive" if short_sensitive else ""),
            "+United States of America:concept=zda" + (",case=sensitive" if long_sensitive else ""),
            "+America:concept=zda",
            "+USA:case=sensitive,concept=zda",
            "+United States:concept=other",
        ]
    )
    index = compile_matcher(rules)
    assert index is not None
    # Case-sensitive variants search source text; the others search normalized
    # text. Each mode has one alternation, including any number of variants.
    assert (
        sum(
            isinstance(item, SurfaceAllow) and item.concept_id == "zda"
            for item in index.instructions
        )
        <= 2
    )
    resolved = resolve_text_occurrences(text, rules)
    assert [item.matched_term for item in resolved if item.concept_id == "zda"] == [
        "United States of America",
        "United States",
        "USA",
    ]
    corpus = tmp_path / "corpus.csv"
    pd.DataFrame({"document_id": ["d1"], "text": [text], "timestamp": ["2020-01-01"]}).to_csv(
        corpus, index=False
    )
    connection = duckdb.connect(":memory:")
    ensure_schema(connection)
    ingest_corpus(
        connection, corpus, id_col="document_id", text_col="text", timestamp_col="timestamp"
    )
    run_occurrence_indexing_pipeline(connection, rules, index_workers=index_workers)
    resolve_concepts(connection, rules)
    rows = connection.execute("""
        SELECT concept_id, char_start, char_end FROM concept_occurrences
        ORDER BY char_start, char_end, concept_id
    """).fetchall()
    assert rows == [(item.concept_id, item.span.start, item.span.end) for item in resolved]
    assert sum(row[0] == "other" for row in rows) == 2


@pytest.mark.parametrize("categories,expected", [
    (["zda", "nato"], ["zda", "nato"]),
    ("['zda']", ["zda"]),
    ('["zda", "nato", "zda"]', ["zda", "nato"]),
    ("['zda_extra']", []),
    ("['ZDA']", []),
    ("['unknown']", []),
    ("[]", []),
    ("", []),
    (None, []),
])
def test_category_selection_requires_exact_list_membership(categories, expected) -> None:
    assert _concepts_for_categories(categories, concepts=["z", "zda", "nato"]) == expected


@pytest.mark.parametrize("categories", [
    "zda", '"zda"', "['zda'", '{"zda": true}', "[1]", ["zda", 1], "('zda',)",
])
def test_category_selection_rejects_malformed_lists(categories) -> None:
    with pytest.raises(TargetRuleError, match="categories must be a list of strings"):
        _concepts_for_categories(categories, concepts=["zda"])


@pytest.mark.parametrize("language,index_workers", [(None, 1), (None, 2), ("sl", 1)])
def test_category_filter_is_opt_in_and_needs_no_reindexing(
    tmp_path: Path, language: str | None, index_workers: int
) -> None:
    corpus = tmp_path / "corpus.csv"
    pd.DataFrame({
        "document_id": ["exact", "substring", "multiple", "empty", "missing"],
        "text": [f"Document {index} Tesla NATO world" for index in range(5)],
        "timestamp": ["2020-01-01"] * 5,
        "categories": ["['zda']", "['zda_extra']", '["nato", "zda"]', "[]", None],
    }).to_csv(corpus, index=False)
    connection = duckdb.connect(":memory:")
    ensure_schema(connection)
    ingest_corpus(
        connection, corpus, id_col="document_id", text_col="text", timestamp_col="timestamp",
        metadata_cols=["categories"],
    )
    # Native JSON arrays and serialized list literals follow the same policy.
    connection.execute("""
        UPDATE documents SET metadata = '{"categories":["nato","zda"]}'::JSON
        WHERE document_id = 'multiple'
    """)
    rules = rules_from_lines([
        "+Tesla:concept=zda", "+NATO:concept=nato,case=sensitive", "+world:concept=z",
    ])
    run_occurrence_indexing_pipeline(
        connection, rules, language=language, index_workers=index_workers
    )

    def resolved(restrict: bool) -> list[tuple[str, str]]:
        resolve_concepts(
            connection,
            rules,
            language=language,
            category_field="$.categories" if restrict else None,
        )
        return connection.execute(
            "SELECT document_id, concept_id FROM concept_occurrences "
            "ORDER BY document_id, concept_id"
        ).fetchall()

    assert len(resolved(False)) == 15
    assert resolved(True) == [("exact", "zda"), ("multiple", "nato"), ("multiple", "zda")]
    assert len(resolved(False)) == 15


def test_disabled_category_filter_ignores_malformed_metadata(tmp_path: Path) -> None:
    corpus = tmp_path / "corpus.csv"
    pd.DataFrame({
        "document_id": ["d1"], "text": ["Tesla"], "timestamp": ["2020-01-01"],
        "categories": ["not a category list"],
    }).to_csv(corpus, index=False)
    connection = duckdb.connect(":memory:")
    ensure_schema(connection)
    ingest_corpus(
        connection, corpus, id_col="document_id", text_col="text", timestamp_col="timestamp",
        metadata_cols=["categories"],
    )
    rules = rules_from_lines(["+Tesla:concept=zda"])
    run_occurrence_indexing_pipeline(connection, rules)
    assert resolve_concepts(connection, rules) == 1
    with pytest.raises(TargetRuleError, match="categories must be a list of strings"):
        resolve_concepts(connection, rules, category_field="$.categories")


def test_rule_changes_keep_existing_vectors(tmp_path: Path) -> None:
    corpus = tmp_path / "corpus.csv"
    pd.DataFrame(
        {
            "document_id": ["d1"],
            "text": ["alpha beta gamma"],
            "timestamp": ["2020-01-01"],
        }
    ).to_csv(corpus, index=False)
    connection = duckdb.connect(":memory:")
    ensure_schema(connection)
    ingest_corpus(
        connection,
        corpus,
        id_col="document_id",
        text_col="text",
        timestamp_col="timestamp",
    )
    run_occurrence_indexing_pipeline(connection, rules_from_lines(["-*", "+alpha", "+beta"]))
    connection.execute(
        """
        INSERT INTO occurrence_embeddings (occurrence_id, model_name, dimension, vector)
        SELECT occurrence_id, 'test', 2, [1.0, 0.0] FROM occurrence_spans
        """
    )

    rules = rules_from_lines(["-*", "+beta", "+gamma"])
    run_occurrence_indexing_pipeline(connection, rules)
    resolve_concepts(connection, rules)

    def texts(query: str) -> list[tuple[str]]:
        return connection.execute(
            f"SELECT o.matched_text FROM occurrence_spans o WHERE o.occurrence_id IN ({query}) "
            "ORDER BY o.matched_text"
        ).fetchall()

    # Vectors are dropped only with their document; alpha's survives for later rules.
    assert texts("SELECT occurrence_id FROM occurrence_embeddings") == [("alpha",), ("beta",)]
    assert texts("SELECT occurrence_id FROM concept_occurrences") == [("beta",), ("gamma",)]


def test_target_rules_parse_includes_options_and_comments(tmp_path: Path) -> None:
    variants = tmp_path / "usa.txt"
    variants.write_text("USA\nU.S.A.\nUnited States\n", encoding="utf-8")
    stopwords = tmp_path / "stopwords.txt"
    stopwords.write_text("biti\nimeti # inline comment\n", encoding="utf-8")
    targets = tmp_path / "targets.txt"
    targets.write_text(
        "\n".join(
            [
                "-*",
                "+*:match=lemma",
                "-@stopwords.txt:match=lemma",
                "+@usa.txt:case=insensitive,concept=zda",
            ]
        ),
        encoding="utf-8",
    )

    rule_set = load_target_rules(targets)

    assert [rule.action for rule in rule_set.rules] == [
        "deny",
        "allow",
        "deny",
        "deny",
        "allow",
        "allow",
        "allow",
    ]
    assert rule_set.rules[-1].concept_id == "zda"
    assert str(variants.resolve()) in rule_set.file_hashes


def test_target_rules_parse_document_scope_deny() -> None:
    rule_set = rules_from_lines(
        [
            "-*",
            "+tesla:concept=tesla",
            "-Nikola Tesla:scope=document,concept=tesla",
        ]
    )

    document_deny = rule_set.rules[-1]

    assert document_deny.action == "deny"
    assert document_deny.concept_id == "tesla"
    assert document_deny.deny_scope == "document"


def test_target_rules_reject_invalid_shorthand_and_include_cycles(tmp_path: Path) -> None:
    shorthand = tmp_path / "bad.txt"
    shorthand.write_text("-Val 202:val\n", encoding="utf-8")
    with pytest.raises(TargetRuleError, match="key=value"):
        load_target_rules(shorthand)

    a = tmp_path / "a.txt"
    b = tmp_path / "b.txt"
    a.write_text("+@b.txt:match=lemma\n", encoding="utf-8")
    b.write_text("@a.txt\n", encoding="utf-8")
    with pytest.raises(TargetRuleError, match="nested includes"):
        load_target_rules(a)

    with pytest.raises(TargetRuleError, match="requires concept"):
        rules_from_lines(["-Nikola Tesla:scope=document"])


def test_resolver_last_matching_rule_wins_and_scoped_deny() -> None:
    rule_set = rules_from_lines(
        [
            "-*",
            "+*:match=lemma",
            "-Val 202:concept=val",
            "+U.S.A.:concept=zda",
        ]
    )

    occurrences = resolve_text_occurrences(
        "Val 202 je projekt. U.S.A. ostane.",
        rule_set,
        language="sl",
    )

    assert ("val", "Val") not in {
        (occurrence.concept_id, occurrence.matched_term)
        for occurrence in occurrences
    }
    assert ("zda", "U.S.A.") in {
        (occurrence.concept_id, occurrence.matched_term)
        for occurrence in occurrences
    }


def test_case_sensitive_surface_rule_does_not_match_lowercase_conjunction() -> None:
    rule_set = rules_from_lines(
        [
            "-*",
            "+NATO:case=sensitive,concept=nato",
            "+NATU:concept=nato,case=sensitive",
            "+НАТО:concept=nato,case=sensitive",
            "+НАТУ:case=sensitive,concept=nato",
        ]
    )

    occurrences = resolve_text_occurrences(
        "NATO je omenjen, nato pride veznik in NATU. НАТО je omenjen, нато ni, НАТУ je.",
        rule_set,
    )

    assert [(item.concept_id, item.matched_term) for item in occurrences] == [
        ("nato", "NATO"),
        ("nato", "NATU"),
        ("nato", "НАТО"),
        ("nato", "НАТУ"),
    ]


def test_case_sensitive_zda_acronym_rules_skip_lowercase_words() -> None:
    rule_set = rules_from_lines(
        [
            "-*",
            "+USA:case=sensitive,concept=zda",
            "+U.S.A.:concept=zda,case=sensitive",
            "+ZDA:concept=zda,case=sensitive",
            "+SAD:case=sensitive,concept=zda",
            "+САД:concept=zda,case=sensitive",
            "+САД-у:case=sensitive,concept=zda",
        ]
    )

    occurrences = resolve_text_occurrences(
        "USA, U.S.A., ZDA, SAD in САД so akronimi; sad, zda in сад niso.",
        rule_set,
    )

    assert [(item.concept_id, item.matched_term) for item in occurrences] == [
        ("zda", "USA"),
        ("zda", "U.S.A."),
        ("zda", "ZDA"),
        ("zda", "SAD"),
        ("zda", "САД"),
    ]


def test_scoped_phrase_deny_removes_tesla_inside_nikola_tesla() -> None:
    rule_set = rules_from_lines(
        [
            "-*",
            "+tesla:concept=tesla",
            "+tesle:concept=tesla",
            "+тесла:concept=tesla",
            "+тесле:concept=tesla",
            "-Nikola Tesla:concept=tesla",
            "-Nikole Tesle:concept=tesla",
            "-Никола Тесла:concept=tesla",
            "-Николе Тесле:concept=tesla",
            "-Tesla Electric Company:concept=tesla",
        ]
    )

    occurrences = resolve_text_occurrences(
        "Tesla in Nikola Tesla. Tesle in Nikole Tesle. Тесла и Никола Тесла. "
        "Тесле и Николе Тесле. Tesla Electric Company.",
        rule_set,
    )

    assert [(item.concept_id, item.matched_term) for item in occurrences] == [
        ("tesla", "Tesla"),
        ("tesla", "Tesle"),
        ("tesla", "Тесла"),
        ("tesla", "Тесле"),
    ]


def test_document_scope_deny_removes_all_concept_occurrences_in_document() -> None:
    rule_set = rules_from_lines(
        [
            "-*",
            "+tesla:concept=tesla",
            "+tesle:concept=tesla",
            "-Nikola Tesla:concept=tesla,scope=document",
        ]
    )

    occurrences = resolve_text_occurrences(
        "Tesla je omenjena pred Nikola Tesla, Tesle pa kasneje.",
        rule_set,
    )

    assert occurrences == []


def test_phrase_rule_spans_remain_source_offsets_after_normalization_expansion() -> None:
    rule_set = rules_from_lines(["-*", "+globalno segrevanje:concept=global_warming"])
    text = "Straße omenja globalno segrevanje še enkrat."

    occurrences = resolve_text_occurrences(text, rule_set)

    assert len(occurrences) == 1
    occurrence = occurrences[0]
    assert occurrence.concept_id == "global_warming"
    assert text[occurrence.span.start : occurrence.span.end] == "globalno segrevanje"


def test_resolution_groups_occurrences_by_concept(tmp_path: Path) -> None:
    corpus = tmp_path / "corpus.csv"
    pd.DataFrame(
        {
            "document_id": ["d1", "d2"],
            "text": ["U.S.A. and ZDA", "Valovi brez Val 202"],
            "timestamp": ["2020-01-01", "2020-01-02"],
        }
    ).to_csv(corpus, index=False)
    connection = duckdb.connect(":memory:")
    ensure_schema(connection)
    ingest_corpus(
        connection,
        corpus,
        id_col="document_id",
        text_col="text",
        timestamp_col="timestamp",
    )
    rule_set = rules_from_lines(
        [
            "-*",
            "+U.S.A.:concept=zda",
            "+ZDA:concept=zda",
            "+val:match=lemma",
            "-Val 202:concept=val",
        ]
    )

    run_occurrence_indexing_pipeline(connection, rule_set, language="sl")
    resolve_concepts(connection, rule_set, language="sl")

    rows = connection.execute(
        """
        SELECT concept_id, count(*)
        FROM concept_occurrences
        GROUP BY concept_id
        ORDER BY concept_id
        """
    ).fetchall()
    assert rows == [("val", 1), ("zda", 2)]


def test_fast_surface_regex_indexes_required_occurrence_fields(tmp_path: Path) -> None:
    corpus = tmp_path / "corpus.csv"
    text = (
        "ZDA met U.S.A. and United States. "
        "NATO met северноатлантски савез, nato ignored. "
        "globalno segrevanje affects Volkswagen and Тесла."
    )
    pd.DataFrame(
        {
            "document_id": ["d1"],
            "text": [text],
            "timestamp": ["2020-01-01T12:34:56"],
        }
    ).to_csv(corpus, index=False)
    connection = duckdb.connect(":memory:")
    ensure_schema(connection)
    ingest_corpus(
        connection,
        corpus,
        id_col="document_id",
        text_col="text",
        timestamp_col="timestamp",
    )
    rule_set = rules_from_lines(
        [
            "-*",
            "+zda:concept=zda",
            "+u.s.a.:concept=zda",
            "+united states:concept=zda",
            "+NATO:case=sensitive,concept=nato",
            "+северноатлантски савез:concept=nato",
            "+globalno segrevanje:concept=global_warming",
            "+volkswagen:concept=volkswagen",
            "+тесла:concept=tesla",
        ]
    )

    expected = [
        (occurrence.concept_id, occurrence.span.start, occurrence.span.end)
        for occurrence in resolve_text_occurrences(text, rule_set)
    ]
    count = run_occurrence_indexing_pipeline(
        connection, rule_set, chunk_size=1, index_workers=2
    ).indexed_occurrences
    resolve_concepts(connection, rule_set)

    rows = connection.execute(
        """
        SELECT
            c.concept_id,
            c.document_id,
            c.char_start,
            c.char_end,
            c.timestamp,
            o.matched_text
        FROM concept_occurrences c
        JOIN occurrence_spans o USING (occurrence_id)
        ORDER BY c.char_start, c.char_end, c.concept_id
        """
    ).fetchall()
    actual = [(row[0], row[2], row[3]) for row in rows]

    assert count == len(expected) == 8
    assert actual == expected
    assert rows == [
        ("zda", "d1", 0, 3, pd.Timestamp("2020-01-01T12:34:56").to_pydatetime(), "ZDA"),
        ("zda", "d1", 8, 14, pd.Timestamp("2020-01-01T12:34:56").to_pydatetime(), "U.S.A."),
        (
            "zda",
            "d1",
            19,
            32,
            pd.Timestamp("2020-01-01T12:34:56").to_pydatetime(),
            "United States",
        ),
        ("nato", "d1", 34, 38, pd.Timestamp("2020-01-01T12:34:56").to_pydatetime(), "NATO"),
        (
            "nato",
            "d1",
            43,
            65,
            pd.Timestamp("2020-01-01T12:34:56").to_pydatetime(),
            "северноатлантски савез",
        ),
        (
            "global_warming",
            "d1",
            81,
            100,
            pd.Timestamp("2020-01-01T12:34:56").to_pydatetime(),
            "globalno segrevanje",
        ),
        (
            "volkswagen",
            "d1",
            109,
            119,
            pd.Timestamp("2020-01-01T12:34:56").to_pydatetime(),
            "Volkswagen",
        ),
        (
            "tesla",
            "d1",
            124,
            129,
            pd.Timestamp("2020-01-01T12:34:56").to_pydatetime(),
            "Тесла",
        ),
    ]


def test_fast_surface_index_applies_scoped_phrase_denies(tmp_path: Path) -> None:
    corpus = tmp_path / "corpus.csv"
    pd.DataFrame(
        {
            "document_id": ["d1", "d2"],
            "text": [
                "Tesla ostane, Nikola Tesla ne. Tesla Electric Company tudi ne.",
                "Тесла остане, Никола Тесла не.",
            ],
            "timestamp": ["2020-01-01", "2020-01-02"],
        }
    ).to_csv(corpus, index=False)
    connection = duckdb.connect(":memory:")
    ensure_schema(connection)
    ingest_corpus(
        connection,
        corpus,
        id_col="document_id",
        text_col="text",
        timestamp_col="timestamp",
    )
    rule_set = rules_from_lines(
        [
            "-*",
            "+tesla:concept=tesla",
            "+тесла:concept=tesla",
            "-Nikola Tesla:concept=tesla",
            "-Tesla Electric Company:concept=tesla",
            "-Никола Тесла:concept=tesla",
        ]
    )

    run_occurrence_indexing_pipeline(connection, rule_set, index_workers=2)
    count = resolve_concepts(connection, rule_set)

    rows = connection.execute(
        """
        SELECT c.document_id, o.matched_text
        FROM concept_occurrences c
        JOIN occurrence_spans o USING (occurrence_id)
        WHERE c.concept_id = 'tesla'
        ORDER BY c.document_id, c.char_start
        """
    ).fetchall()
    assert count == 2
    assert rows == [("d1", "Tesla"), ("d2", "Тесла")]


def test_fast_surface_index_applies_document_scope_denies(tmp_path: Path) -> None:
    corpus = tmp_path / "corpus.csv"
    pd.DataFrame(
        {
            "document_id": ["d1", "d2"],
            "text": [
                "Tesla ostane v samostojnem dokumentu.",
                "Tesla se omenja, ampak tudi Nikola Tesla.",
            ],
            "timestamp": ["2020-01-01", "2020-01-02"],
        }
    ).to_csv(corpus, index=False)
    connection = duckdb.connect(":memory:")
    ensure_schema(connection)
    ingest_corpus(
        connection,
        corpus,
        id_col="document_id",
        text_col="text",
        timestamp_col="timestamp",
    )
    rule_set = rules_from_lines(
        [
            "-*",
            "+tesla:concept=tesla",
            "-Nikola Tesla:concept=tesla,scope=document",
        ]
    )

    run_occurrence_indexing_pipeline(connection, rule_set, index_workers=2)
    count = resolve_concepts(connection, rule_set)

    rows = connection.execute(
        """
        SELECT c.document_id, o.matched_text
        FROM concept_occurrences c
        JOIN occurrence_spans o USING (occurrence_id)
        WHERE c.concept_id = 'tesla'
        ORDER BY c.document_id, c.char_start
        """
    ).fetchall()
    assert count == 1
    assert rows == [("d1", "Tesla")]


def test_fast_surface_index_accepts_token_denies(tmp_path: Path) -> None:
    corpus = tmp_path / "corpus.csv"
    pd.DataFrame(
        {
            "document_id": ["d1", "d2", "d3"],
            "text": [
                "Tesla ostane, tesla lowercase ne.",
                "Tesla se omenja pri EricssonNikola.",
                "Tesla se omenja pri Ericsson Tesla.",
            ],
            "timestamp": ["2020-01-01", "2020-01-02", "2020-01-03"],
        }
    ).to_csv(corpus, index=False)
    connection = duckdb.connect(":memory:")
    ensure_schema(connection)
    ingest_corpus(
        connection,
        corpus,
        id_col="document_id",
        text_col="text",
        timestamp_col="timestamp",
    )
    rule_set = rules_from_lines(
        [
            "-*",
            "+tesla:concept=tesla",
            "-EricssonNikola:concept=tesla,scope=document",
            "-tesla:concept=tesla,case=sensitive",
            "-Ericsson Tesla:concept=tesla,scope=document",
        ]
    )

    run_occurrence_indexing_pipeline(connection, rule_set, index_workers=2)
    count = resolve_concepts(connection, rule_set)

    rows = connection.execute(
        """
        SELECT c.document_id, o.matched_text
        FROM concept_occurrences c
        JOIN occurrence_spans o USING (occurrence_id)
        WHERE c.concept_id = 'tesla'
        ORDER BY c.document_id, c.char_start
        """
    ).fetchall()
    assert count == 1
    assert rows == [("d1", "Tesla")]


@pytest.mark.parametrize("language", [None, "sl"])
@pytest.mark.parametrize(
    "extra", [[], ["+absent:match=lemma,concept=extra"], ["+absent*:concept=extra"]]
)
def test_ordered_surface_results_do_not_depend_on_token_rules_or_language(language, extra):
    rules = rules_from_lines(
        [
            "-*",
            "+tesla:concept=tesla",
            "-Nikola Tesla:concept=tesla,scope=document",
            "+Tesla Motors:concept=tesla",
            "+NATO:case=sensitive,concept=nato",
            *extra,
        ]
    )
    # The later allow intentionally overrides the preceding document deny.
    text = "Nikola Tesla; Tesla Motors and NATO"
    matcher = compile_matcher(rules, language=language)
    assert [(item.concept_id, item.matched_term) for item in matcher.resolve(text)] == [
        ("tesla", "Tesla Motors"),
        ("nato", "NATO"),
    ]
    assert [
        (item.concept_id, item.matched_term)
        for item in matcher.resolve(
            text,
            categories="['tesla']",
            restrict_to_categories=True,
        )
    ] == [("tesla", "Tesla Motors")]


def test_mixed_matcher_normalizes_document_once(monkeypatch):
    text = "Straße phrase one phrase two Tesla"
    rules = rules_from_lines(
        [
            "+strasse:concept=street",
            "+phrase one:concept=one",
            "+phrase two:concept=two",
            "+tesla:match=lemma,concept=tesla",
        ]
    )
    original = target_rules.normalize_for_match_with_offsets
    calls = []

    def normalize(value):
        calls.append(value)
        return original(value)

    monkeypatch.setattr(target_rules, "normalize_for_match_with_offsets", normalize)
    assert len(compile_matcher(rules).resolve(text)) == 4
    assert calls == [text]


def test_index_patterns_ignore_comments_paths_and_concept_names(tmp_path):
    from tracecc.rules import target_rules_config

    first = tmp_path / "first.txt"
    second = tmp_path / "elsewhere.txt"
    first.write_text("-*\n+Tesla:concept=tesla\n+NATO:concept=nato\n")
    second.write_text(
        "# new comment\n-* # reset\n+Tesla:concept=tesla # company\n+NATO:concept=nato\n"
    )
    original = load_target_rules(first)
    equivalent = load_target_rules(second)
    assert target_rules_config(original) == target_rules_config(equivalent)

    def keys(rule_set):
        return {pattern.key for pattern in scan_patterns(rule_set)}

    assert keys(original) == keys(equivalent)
    renamed = rules_from_lines(["-*", "+Tesla:concept=company", "+NATO:concept=alliance"])
    assert keys(renamed) == keys(original)
    widened = rules_from_lines(["-*", "+Tesla Motors:concept=tesla", "+Tesla:concept=tesla"])
    assert keys(widened) - keys(original) == {
        pattern.key for pattern in scan_patterns(rules_from_lines(["+Tesla Motors"]))
    }


@pytest.mark.parametrize("extra_rule", [
    "+absent:match=lemma", "+absent:match=lemma,concept=extra", "+absent*:concept=extra",
])
def test_unrelated_token_rule_does_not_split_overlapping_surface_variants(extra_rule):
    text = "New York City"
    baseline = rules_from_lines([
        "+New York:concept=place", "+York City:concept=place", "-New York:concept=place",
    ])
    mixed = rules_from_lines([
        "+New York:concept=place", extra_rule,
        "+York City:concept=place", "-New York:concept=place",
    ])
    assert compile_matcher(baseline).resolve(text) == []
    assert compile_matcher(mixed).resolve(text) == []


def _targets(rule_set) -> list[tuple[str, str, str | None]]:
    return [(rule.action, rule.raw_target, rule.concept_id) for rule in rule_set.rules]


def test_ending_lists_expand_to_literal_rules_in_place() -> None:
    rule_set = rules_from_lines(
        [
            "-*",
            "+tesl{a,e,om}:concept=tesla",
            "+SAD{,-u}:concept=zda,case=sensitive",
            "-teslin{a,e}:concept=tesla",
        ]
    )

    assert _targets(rule_set) == [
        ("deny", "*", None),
        ("allow", "tesla", "tesla"),
        ("allow", "tesle", "tesla"),
        ("allow", "teslom", "tesla"),
        ("allow", "SAD", "zda"),
        ("allow", "SAD-u", "zda"),
        ("deny", "teslina", "tesla"),
        ("deny", "tesline", "tesla"),
    ]
    assert [rule.order for rule in rule_set.rules] == list(range(8))
    assert [rule.line_number for rule in rule_set.rules] == [1, 2, 2, 2, 3, 3, 4, 4]
    assert all(rule.case_sensitive for rule in rule_set.rules[4:6])


def test_ending_lists_match_and_hash_like_explicit_rules() -> None:
    braced = rules_from_lines(["-*", "+tesl{a,e,om}:concept=tesla", "+globaln{o,ega} segrevanje"])
    explicit = rules_from_lines(
        [
            "-*",
            "+tesla:concept=tesla",
            "+tesle:concept=tesla",
            "+teslom:concept=tesla",
            "+globalno segrevanje",
            "+globalnega segrevanje",
        ]
    )
    text = "Tesla, Tesle in Teslom; globalno segrevanje ter globalnega segrevanje."

    def spans(rule_set):
        return [
            (item.concept_id, item.span) for item in compile_matcher(rule_set).resolve(text)
        ]

    assert spans(braced) == spans(explicit)
    assert len(spans(braced)) == 5
    # Converting a rule file to ending lists must not trigger re-indexing.
    assert {pattern.key for pattern in scan_patterns(braced)} == {
        pattern.key for pattern in scan_patterns(explicit)
    }


def test_ending_lists_expand_every_combination_and_drop_duplicates() -> None:
    rule_set = rules_from_lines(["+{a,b}{x,y}", "+t{a,a,e}"])

    assert [rule.raw_target for rule in rule_set.rules] == ["ax", "ay", "bx", "by", "ta", "te"]


def test_ending_lists_expand_in_included_files(tmp_path: Path) -> None:
    (tmp_path / "forms.txt").write_text("tesl{a,e}\nikea\n", encoding="utf-8")
    targets = tmp_path / "targets.txt"
    targets.write_text("-*\n+@forms.txt:concept=tesla\n", encoding="utf-8")

    rule_set = load_target_rules(targets)

    assert [rule.raw_target for rule in rule_set.rules] == ["*", "tesla", "tesle", "ikea"]
    assert {rule.concept_id for rule in rule_set.rules[1:]} == {"tesla"}


@pytest.mark.parametrize(
    ("line", "message"),
    [
        ("+tesl[aeo]:concept=t", "character classes"),
        ("+tesl{a,[eo]}:concept=t", "character classes"),
        ("+tesl{a,e:concept=t", "not closed"),
        ("+tesla}:concept=t", "no matching"),
        ("+tesl{a,{e,o}}:concept=t", "cannot be nested"),
        ("+tesl{}:concept=t", "is empty"),
        ("+tesla\\:concept=t", "must not end"),
        ("+tes\\la:concept=t", "not a supported escape"),
        ("+tes\\-la:concept=t", "not a supported escape"),
    ],
)
def test_unsupported_wildcard_syntax_is_rejected(line: str, message: str) -> None:
    with pytest.raises(TargetRuleError, match=message) as error:
        rules_from_lines(["-*", line])

    assert "<memory>:2:" in str(error.value)


def test_rule_file_errors_name_the_original_line(tmp_path: Path) -> None:
    targets = tmp_path / "targets.txt"
    targets.write_text("-*\n+tesla:concept=tesla\n\n+tesl[ae]:concept=tesla\n", encoding="utf-8")

    with pytest.raises(TargetRuleError, match=r"targets\.txt:4: character classes"):
        load_target_rules(targets)


def test_large_expansions_warn_and_runaway_expansions_fail() -> None:
    ten = "{" + ",".join("abcdefghij") + "}"

    with pytest.warns(TargetRuleWarning, match="expand to 1000 targets"):
        rule_set = rules_from_lines([f"+{ten}{ten}{ten}"])
    assert len(rule_set.rules) == 1000

    with pytest.raises(TargetRuleError, match=f"the limit is {EXPANSION_LIMIT}"):
        rules_from_lines([f"+{ten}{ten}{ten}{ten}{ten}"])


def test_escaped_characters_match_literally() -> None:
    literal = "what? {braces}, [x]"
    rule_set = rules_from_lines([f"+{escape_target(literal)}:concept=q"])

    assert [rule.literal_target for rule in rule_set.rules] == [literal]
    assert not rule_set.rules[0].is_glob
    assert _matched(
        [f"+{escape_target(literal)}:concept=q"], f"Ask: {literal} now; what! no"
    ) == [("q", literal)]
    assert rules_from_lines(["+a\\,b{c\\,d,e}"]).rules[0].raw_target == "a,bc,d"
    star = rules_from_lines(["+5\\*:concept=q"])
    assert not star.rules[0].is_glob
    assert _matched(["+5\\*:concept=q"], "5* and 55") == [("q", "5*")]


def _matched(lines: list[str], text: str) -> list[tuple[str, str]]:
    return [
        (item.concept_id, item.matched_term)
        for item in compile_matcher(rules_from_lines(lines)).resolve(text)
    ]


def test_wildcards_match_whole_words_without_crossing_hyphens_or_spaces() -> None:
    text = "Tesla, Tesle, Teslom, tesl, Tesla-Motors, Teslin izum in teslametri."

    assert _matched(["-*", "+tesl*:concept=tesla"], text) == [
        ("tesla", "Tesla"),
        ("tesla", "Tesle"),
        ("tesla", "Teslom"),
        ("tesla", "tesl"),
        ("tesla", "Teslin"),
        ("tesla", "teslametri"),
    ]
    assert _matched(["-*", "+tesl?:concept=tesla"], text) == [
        ("tesla", "Tesla"),
        ("tesla", "Tesle"),
    ]
    assert _matched(["-*", "+tesl??:concept=tesla"], text) == [
        ("tesla", "Teslom"),
        ("tesla", "Teslin"),
    ]
    # A word made only of '*' still needs at least one character.
    assert _matched(["-*", "+*:concept=any"], "a b-c") == [("any", "a")]


def test_wildcards_work_in_any_word_of_a_phrase() -> None:
    text = "Nikola Tesla in Nikole Tesle, ne pa Nikola  Teslametri ali Nikolai Tesla."

    assert _matched(["-*", "+nikol? tesl?:concept=person"], text) == [
        ("person", "Nikola Tesla"),
        ("person", "Nikole Tesle"),
    ]
    assert _matched(["-*", "+nikol* tesl*:concept=person"], text) == [
        ("person", "Nikola Tesla"),
        ("person", "Nikole Tesle"),
        ("person", "Nikola  Teslametri"),
        ("person", "Nikolai Tesla"),
    ]


def test_layered_wildcards_follow_rule_order() -> None:
    text = "Tesla in Tesle ter Teslo; Teslin izum, Teslina banka, teslametri in Teslarji."
    rules = [
        "-*",
        "+tesl*:concept=tesla",
        "-teslin*:concept=tesla",
        "+teslina:concept=tesla",
        "-teslamet*:concept=tesla",
    ]

    assert [term for _, term in _matched(rules, text)] == [
        "Tesla",
        "Tesle",
        "Teslo",
        "Teslina",
        "Teslarji",
    ]


def test_wildcard_document_deny_and_token_rule_wildcards() -> None:
    text = "Nikolom Teslom je bil izumitelj. Tesla prodaja avtomobile."

    assert _matched(
        ["-*", "+tesl*:concept=tesla", "-nikol* tesl*:concept=tesla,scope=document"], text
    ) == []
    # Concept-less denies in open-vocabulary rules match whole tokens.
    assert _matched(["+*:match=lemma", "-t?e"], "the tie toe tree") == [("tree", "tree")]


def test_leading_wildcards_warn_about_speed() -> None:
    with pytest.warns(TargetRuleWarning, match="starts with a wildcard"):
        rule_set = rules_from_lines(["-*", "+*esla:concept=tesla"])

    matcher = compile_matcher(rule_set)
    assert [item.matched_term for item in matcher.resolve("Tesla in Ljubljana")] == ["Tesla"]


def test_only_wildcard_rules_change_rule_hashes() -> None:
    literal = rules_from_lines(["-*", "+tesla:concept=tesla"])
    wildcard = rules_from_lines(["-*", "+tesl*:concept=tesla"])

    assert "wildcards" not in literal.rules[0].as_config()
    assert "wildcards" not in literal.rules[1].as_config()
    assert wildcard.rules[1].as_config()["wildcards"] == "word-regex-v1"


def test_concept_less_wildcard_allows_emit_each_matched_form() -> None:
    # Regression: an open-vocabulary allow was also compiled as a deny and dropped.
    assert _matched(["-*", "+tesl*"], "Tesla in Tesle, ne pa Ikea.") == [
        ("tesla", "Tesla"),
        ("tesle", "Tesle"),
    ]


def _naive_word_regex(pattern: str) -> str:
    """Reference translation: every `*` greedy, as before atomic segments."""
    from tracecc.rules import target_words

    words = target_words(pattern)
    hyphenated = len(words) == 1 and all(
        kind != "literal" or value.isalnum() for kind, value in words[0]
    )
    boundary = r"[\w-]" if hyphenated else r"\w"
    body = r"\s+".join(
        r"\w+" if all(kind == "any" for kind, _ in word) else "".join(
            re.escape(value) if kind == "literal" else (r"\w*" if kind == "any" else r"\w")
            for kind, value in word
        )
        for word in words
    )
    return rf"(?<!{boundary}){body}(?!{boundary})"


def test_wildcard_translation_matches_naive_reference() -> None:
    import fnmatch
    import random

    from tracecc.matcher import _value_regex

    rng = random.Random(3)
    for _ in range(600):
        pattern = " ".join(
            "a" + "".join(rng.choice("ab*?") for _ in range(rng.randint(0, 5)))
            for _ in range(rng.choice([1, 1, 2]))
        )
        compiled = re.compile(_surface_target_regex(pattern))
        reference = re.compile(_naive_word_regex(pattern))
        for _ in range(10):
            text = "".join(rng.choice("aab -") for _ in range(rng.randint(0, 20)))
            assert [m.span() for m in compiled.finditer(text)] == [
                m.span() for m in reference.finditer(text)
            ], (pattern, text)
            assert (_value_regex(pattern).fullmatch(text) is not None) == fnmatch.fnmatchcase(
                text, pattern
            ), (pattern, text)


def test_many_wildcards_do_not_backtrack_catastrophically() -> None:
    import time

    from tracecc.matcher import _value_regex

    word = "a" * 3000
    started = time.perf_counter()
    assert re.compile(_surface_target_regex("a*a*a*a*a*b")).search(word) is None
    assert _value_regex("a*a*a*a*a*b").fullmatch(word) is None
    assert re.compile(_surface_target_regex("a*a*a*a*a*b")).search(word + "b") is not None
    # The naive translation needs seconds for 300 characters.
    assert time.perf_counter() - started < 0.5


def test_bare_wildcard_rule_matches_whole_words_like_literal_rules() -> None:
    # `*` never crosses a hyphen, so hyphen-joined parts are not separate words.
    assert _matched(["-*", "+*:concept=any"], "a b-c") == [("any", "a")]
    assert _matched(["-*", "+b:concept=any"], "a b-c") == []
