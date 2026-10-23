import json
from pathlib import Path

import duckdb
import pandas as pd
import pytest

from tracecc.db import ensure_schema, one_row
from tracecc.ingest import ingest_corpus
from tracecc.matcher import compile_matcher
from tracecc.occurrences import index_occurrences, is_context_rule
from tracecc.resolution import FormEvaluator, ResolutionError, resolve_concepts
from tracecc.rules import rules_from_lines


def _connection(documents: list[tuple[str, str, str, list[str] | None]]):
    """Documents (id, date, body, categories), positioned in date order."""
    connection = duckdb.connect(":memory:")
    ensure_schema(connection)
    frame = pd.DataFrame(
        {
            "document_id": [doc for doc, _, _, _ in documents],
            "timestamp": pd.to_datetime([ts for _, ts, _, _ in documents]),
            "title": [None] * len(documents),
            "body": [body for _, _, body, _ in documents],
            "metadata": [
                json.dumps({"categories": str(cats)} if cats is not None else {})
                for _, _, _, cats in documents
            ],
            "source_file": "test",
        }
    )
    connection.register("frame", frame)
    connection.execute(
        """
        INSERT INTO documents (document_id, position, title, body, metadata, source_file)
        SELECT document_id, row_number() OVER (ORDER BY timestamp, document_id),
               title, body, metadata::JSON, source_file
        FROM frame
        """
    )
    connection.unregister("frame")
    return connection


def _resolved(connection, rules, **kwargs) -> set[tuple[str, str, int, int]]:
    """Resolved occurrences expanded to the exact-duplicate members that qualify."""
    resolve_concepts(connection, rules, **kwargs)
    return set(
        connection.execute(
            """
            SELECT c.concept_id, m.document_id, c.char_start, c.char_end
            FROM concept_occurrences c JOIN concept_members m USING (concept_id, occurrence_id)
            """
        ).fetchall()
    )


def _matcher(documents, rules, **kwargs) -> set[tuple[str, str, int, int]]:
    matcher = compile_matcher(rules)
    return {
        (item.concept_id, doc, item.span.start, item.span.end)
        for doc, _, body, cats in documents
        for item in matcher.resolve(body, **kwargs)
    }


DOCUMENTS = [
    ("d1", "2020-01-01", "ZDA in SAD-u, NOVI SAD ter SAD. United States of America!", None),
    ("d2", "2020-01-02", "Nikola Tesla je izumil marsikaj. Tesla danes prodaja avtomobile.", None),
    ("d3", "2020-01-03", "Tesla, Tesle, Teslom, Teslin izum, Teslina banka, teslametri.", None),
    ("d4", "2020-01-04", "the cat and the dog; tesla units; what? yes", None),
    ("d5", "2020-01-05", "Kino Tesla in IKEA; ike turner; Ikea danes.", None),
]
RULE_SETS = {
    "case and hyphen": ["-*", "+SAD:concept=zda,case=sensitive", "+ZDA:concept=zda,case=sensitive"],
    "phrase deny": [
        "-*", "+SAD:concept=zda,case=sensitive", "-NOVI SAD:concept=zda,case=sensitive",
    ],
    "nested variants": [
        "-*", "+united states:concept=zda", "+united states of america:concept=zda",
    ],
    "document deny": ["-*", "+tesl*:concept=tesla", "-Nikola Tesla:concept=tesla,scope=document"],
    "layered wildcards": [
        "-*", "+tesl*:concept=tesla", "-teslin*:concept=tesla", "+teslina:concept=tesla",
        "-teslamet*:concept=tesla",
    ],
    "case-sensitive word deny": [
        "-*", "+tesla:concept=tesla", "-tesla:concept=tesla,case=sensitive",
    ],
    "two concepts share forms": ["-*", "+tesla:concept=tesla", "+tesl?:concept=tesla_old"],
    "concept-less allows and deny": ["-*", "+tesla", "+ikea", "-ikea"],
    "open vocabulary": ["+*:match=lemma", "-the", "-t?e"],
    "concept-less wildcard": ["-*", "+tesl*", "+ike?"],
    "escaped literal": ["-*", "+what\\?:concept=q"],
    "allow after word deny": ["-*", "-tesla:concept=tesla", "+tesla:concept=tesla"],
}


@pytest.mark.parametrize("name", RULE_SETS)
def test_index_and_resolution_match_the_document_matcher(name: str) -> None:
    rules = rules_from_lines(RULE_SETS[name])
    connection = _connection(DOCUMENTS)
    index_occurrences(connection, rules)

    assert _resolved(connection, rules) == _matcher(DOCUMENTS, rules)


SLOVENE_DOCUMENTS = [
    ("s1", "2020-01-01", "Tesla in valovi.", None),
    ("s2", "2020-01-02", "Teslo nese val, valove pa veter.", None),
    ("s3", "2020-01-03", "Morski valovi in Tesla-kino.", None),
    ("s4", "2020-01-04", "Tesla danes prodaja avtomobile.", None),
]
SLOVENE_RULE_SETS = {
    "lemma deny of surface allow": ["-*", "+valovi:concept=val", "-val:match=lemma,concept=val"],
    "concept-less lemma deny of surface allow": [
        "-*", "+valovi", "+tesla", "-val:match=lemma",
    ],
    "lemma allow then surface deny": [
        "-*", "+val:match=lemma,concept=val", "-valove:concept=val",
    ],
    "document lemma deny": [
        "-*", "+tesl*:concept=tesla", "-val:match=lemma,concept=tesla,scope=document",
    ],
}


@pytest.mark.parametrize("name", SLOVENE_RULE_SETS)
def test_lemma_rules_match_the_document_matcher(name: str) -> None:
    rules = rules_from_lines(SLOVENE_RULE_SETS[name])
    connection = _connection(SLOVENE_DOCUMENTS)
    index_occurrences(connection, rules, language="sl")
    matcher = compile_matcher(rules, language="sl")
    expected = {
        (item.concept_id, doc, item.span.start, item.span.end)
        for doc, _, body, _ in SLOVENE_DOCUMENTS
        for item in matcher.resolve(body)
    }

    assert _resolved(connection, rules, language="sl") == expected


def test_document_lemma_deny_excludes_by_lemma() -> None:
    rules = rules_from_lines(
        ["-*", "+tesl*:concept=tesla", "-val:match=lemma,concept=tesla,scope=document"]
    )
    connection = _connection(SLOVENE_DOCUMENTS)
    index_occurrences(connection, rules, language="sl")

    assert {doc for _, doc, _, _ in _resolved(connection, rules, language="sl")} == {"s4"}


def test_context_denies_always_win_regardless_of_position() -> None:
    rules = rules_from_lines(
        ["-*", "-Nikola Tesla:concept=tesla,scope=document", "+tesl*:concept=tesla"]
    )
    connection = _connection(DOCUMENTS)
    index_occurrences(connection, rules)

    assert is_context_rule(rules.rules[1])
    assert not any(doc == "d2" for _, doc, _, _ in _resolved(connection, rules))


def _occurrence_ids(connection) -> dict[tuple[str, int, int], int]:
    return {
        (doc, start, end): occurrence_id
        for occurrence_id, doc, start, end in connection.execute(
            "SELECT occurrence_id, document_id, char_start, char_end FROM occurrence_spans"
        ).fetchall()
    }


def test_renaming_or_relayering_concepts_needs_no_reindexing() -> None:
    connection = _connection(DOCUMENTS)
    original = rules_from_lines(["-*", "+tesl*:concept=tesla", "-teslin*:concept=tesla"])
    index_occurrences(connection, original)
    ids = _occurrence_ids(connection)

    for lines, new_patterns in (
        (["-*", "+tesl*:concept=otan"], 0),
        (["-*", "+tesl*:concept=tesla", "+tesl*:concept=tesla_copy"], 0),
        # A new literal is scanned once but finds only spans already indexed.
        (["-*", "+tesl*:concept=tesla", "+teslin:concept=tesla"], 1),
    ):
        rules = rules_from_lines(lines)
        result = index_occurrences(connection, rules)
        assert (result.new_patterns, result.new_occurrences) == (new_patterns, 0)
        assert _occurrence_ids(connection) == ids
        assert _resolved(connection, rules) == _matcher(DOCUMENTS, rules)


def test_new_patterns_scan_only_for_themselves_and_keep_existing_ids() -> None:
    connection = _connection(DOCUMENTS)
    index_occurrences(connection, rules_from_lines(["-*", "+tesla:concept=tesla"]))
    ids = _occurrence_ids(connection)

    rules = rules_from_lines(["-*", "+tesla:concept=tesla", "+ikea:concept=ikea"])
    result = index_occurrences(connection, rules)

    assert result.new_patterns == 1
    assert result.new_occurrences == 2
    assert {key: _occurrence_ids(connection)[key] for key in ids} == ids
    assert _resolved(connection, rules) == _matcher(DOCUMENTS, rules)
    assert index_occurrences(connection, rules).new_occurrences == 0


def test_unindexed_patterns_are_reported_instead_of_silently_missing() -> None:
    connection = _connection(DOCUMENTS)
    index_occurrences(connection, rules_from_lines(["-*", "+tesla:concept=tesla"]))

    with pytest.raises(ResolutionError, match="not indexed"):
        resolve_concepts(connection, rules_from_lines(["-*", "+ikea:concept=ikea"]))
    with pytest.raises(ResolutionError, match="not indexed"):
        resolve_concepts(
            connection,
            rules_from_lines(
                ["-*", "+tesla:concept=tesla", "-Nikola Tesla:concept=tesla,scope=document"]
            ),
        )


def test_changed_documents_are_rescanned_for_every_pattern(tmp_path: Path) -> None:
    connection = duckdb.connect(":memory:")
    ensure_schema(connection)
    corpus = tmp_path / "corpus.csv"
    pd.DataFrame(
        {"id": ["a", "b"], "text": ["Tesla.", "IKEA."], "ts": ["2020-01-01", "2020-01-02"]}
    ).to_csv(corpus, index=False)
    ingest_corpus(connection, corpus, id_col="id", text_col="text")
    rules = rules_from_lines(["-*", "+tesla:concept=tesla", "+ikea:concept=ikea"])
    index_occurrences(connection, rules)
    untouched = _occurrence_ids(connection)[("b", 0, 4)]

    pd.DataFrame(
        {
            "id": ["a", "b"],
            "text": ["Nova IKEA in Tesla.", "IKEA."],
            "ts": ["2020-01-01", "2020-01-02"],
        }
    ).to_csv(corpus, index=False)
    ingest_corpus(connection, corpus, id_col="id", text_col="text")
    result = index_occurrences(connection, rules)

    assert result.scanned_documents == 1
    assert _occurrence_ids(connection)[("b", 0, 4)] == untouched
    assert _resolved(connection, rules) == {
        ("ikea", "a", 5, 9), ("tesla", "a", 13, 18), ("ikea", "b", 0, 4),
    }


def test_language_change_rebuilds_the_index() -> None:
    connection = _connection(DOCUMENTS)
    rules = rules_from_lines(["-*", "+tesla:concept=tesla"])
    index_occurrences(connection, rules)
    connection.execute(
        "INSERT INTO occurrence_embeddings (occurrence_id, model_name, dimension, vector) "
        "SELECT occurrence_id, 'm', 1, [1.0] FROM occurrence_spans"
    )

    result = index_occurrences(connection, rules, language="sl")

    assert result.scanned_documents == len(DOCUMENTS)
    assert one_row(connection.execute("SELECT count(*) FROM occurrence_embeddings"))[0] == 0
    with pytest.raises(ResolutionError):
        resolve_concepts(connection, rules)
    assert _resolved(connection, rules, language="sl") == _matcher(DOCUMENTS, rules)


REPRINT = "Agencija poroča, da je {word} predstavila nov model avtomobila za evropski trg."


def test_each_concept_is_represented_by_its_earliest_included_reprint() -> None:
    # The mention of Nikola Tesla lies outside the dedup window of the reprint,
    # so all three reprints form one group but copy "a" is denied for tesla.
    filler = " ".join(["Drugo poročilo o vremenu in prometu."] * 4)
    documents = [
        ("a", "2020-01-01", REPRINT.format(word="Tesla") + " " + filler + " Nikola Tesla.", None),
        ("b", "2020-01-02", REPRINT.format(word="Tesla"), None),
        ("c", "2020-01-03", REPRINT.format(word="Tesla"), None),
    ]
    position = REPRINT.index("{word}")
    rules = rules_from_lines(
        [
            "-*",
            "+tesla:concept=tesla",
            "+tesla:concept=tesla_old",
            "-Nikola Tesla:concept=tesla,scope=document",
        ]
    )
    connection = _connection(documents)
    index_occurrences(connection, rules)
    resolve_concepts(connection, rules)

    assert one_row(connection.execute(
        "SELECT count(DISTINCT near_duplicate_id) FROM occurrence_spans WHERE char_start = ?",
        [position],
    ))[0] == 1
    representatives = connection.execute(
        """
        SELECT concept_id, document_id FROM concept_occurrences
        WHERE representative AND char_start = ? ORDER BY concept_id
        """,
        [position],
    ).fetchall()
    assert representatives == [("tesla", "b"), ("tesla_old", "a")]


def test_ocr_variants_of_a_reprint_share_a_group() -> None:
    documents = [
        ("a", "2020-01-01", REPRINT.format(word="Tesla"), None),
        ("b", "2020-01-02", REPRINT.format(word="Tesle"), None),
    ]
    rules = rules_from_lines(["-*", "+tesl?:concept=tesla"])
    connection = _connection(documents)
    index_occurrences(connection, rules)

    groups = connection.execute(
        "SELECT DISTINCT near_duplicate_id FROM occurrence_spans"
    ).fetchall()
    assert len(groups) == 1
    resolve_concepts(connection, rules)
    assert connection.execute(
        "SELECT document_id FROM concept_occurrences WHERE representative"
    ).fetchall() == [("a",)]


CONTEXT_DOCUMENTS = [
    ("c1", "2020-01-01", "Prejema denarno socialno pomoč. Socialna država je drugo.", None),
    ("c2", "2020-01-02", "Socialna služba in socialni delavci; denar ni bil glavna tema.", None),
    ("c3", "2020-01-03", "Socialni transferji, denarni in drugi, rastejo. 5. Maja socialno.", None),
]


def _forms(connection, rules) -> set[tuple[str, str]]:
    resolve_concepts(connection, rules)
    return set(connection.execute(
        """
        SELECT c.concept_id, d.document_id || ':' || substring(d.body, c.char_start + 1,
               c.char_end - c.char_start)
        FROM concept_occurrences c JOIN documents d USING (document_id)
        """
    ).fetchall())


def test_context_rules_apply_only_near_their_context_word_in_one_sentence() -> None:
    connection = _connection(CONTEXT_DOCUMENTS)
    rules = rules_from_lines(["-*", "+socialn*:concept=money,context=denar*,window=3"])
    index_occurrences(connection, rules)

    # c1: "socialno" follows "denarno"; "Socialna" is past a sentence end.
    # c2: "socialni" is two words before "denar"; "Socialna" is five.
    # c3: commas do not end a sentence; "5. Maja" is an ordinal, not a sentence end,
    # but "socialno" is more than three words from "denarni".
    assert _forms(connection, rules) == {
        ("money", "c1:socialno"), ("money", "c2:socialni"), ("money", "c3:Socialni"),
    }


def test_context_rules_keep_last_match_wins_and_other_rules_per_form() -> None:
    connection = _connection(CONTEXT_DOCUMENTS)
    rules = rules_from_lines([
        "-*",
        "+socialn*:concept=social",
        "-socialn*:concept=social,context=denar*|transfer*,window=2",
        "+služb*:concept=social",
    ])
    index_occurrences(connection, rules)

    # Near "denar*" or "transfer*" the deny wins over the earlier allow; elsewhere
    # the allow stands, and "služba" has no context rule at all.
    assert _forms(connection, rules) == {
        ("social", "c1:Socialna"), ("social", "c2:Socialna"), ("social", "c2:služba"),
        ("social", "c3:socialno"),
    }


def test_changing_a_context_window_needs_no_reindexing() -> None:
    connection = _connection(CONTEXT_DOCUMENTS)
    index_occurrences(connection, rules_from_lines(
        ["-*", "+socialn*:concept=money,context=denar*,window=1"]
    ))
    wider = rules_from_lines(["-*", "+socialn*:concept=money,context=denar*,window=5"])

    assert ("money", "c1:socialno") in _forms(connection, wider)
    with pytest.raises(ResolutionError, match="not indexed"):
        _forms(connection, rules_from_lines(
            ["-*", "+socialn*:concept=money,context=transfer*"]
        ))


def test_lemma_context_rules_match_context_words_by_lemma() -> None:
    # Only s2 has a form of "nesti" ("nese") near forms of "val".
    rules = rules_from_lines(["-*", "+val:match=lemma,concept=val,context=nesti"])
    connection = _connection(SLOVENE_DOCUMENTS)
    index_occurrences(connection, rules, language="sl")

    found = _resolved(connection, rules, language="sl")
    assert {doc for _, doc, _, _ in found} == {"s2"}


def test_a_dot_in_a_context_word_does_not_end_the_sentence() -> None:
    connection = _connection([
        ("a1", "2020-01-01", "Poroča „Rus. Invalid\" o vojni. Mi. Invalid je bil doma.", None),
    ])
    rules = rules_from_lines([
        "-*", "+invalid*:concept=disability",
        "-Invalid*:concept=disability,case=sensitive,context=Rus.,window=1",
    ])
    index_occurrences(connection, rules)

    # "Rus." is the context word, so its dot is no sentence end; "Mi." is not
    # matched, so the dot after it still ends the sentence before "Invalid".
    assert _forms(connection, rules) == {("disability", "a1:Invalid")}
    body = one_row(connection.execute("SELECT body FROM documents"))[0]
    kept = connection.execute("SELECT char_start FROM concept_occurrences").fetchall()
    assert kept == [(body.rindex("Invalid"),)]


def test_the_admitting_rule_is_the_last_allow_rule_for_the_concept() -> None:
    rules = rules_from_lines([
        "-*",
        "+revšč*:concept=poverty",
        "+revščin*:concept=poverty",
        "+revščin*:concept=word",
        "-duševn* revščin*:concept=poverty",
        "+bed*:concept=poverty,context=v,window=1",
        "+siromašt{vo,va}:concept=poverty",
    ])
    evaluator = FormEvaluator(rules.rules)

    def target(text: str, concept: str) -> str | None:
        rule = evaluator.admitting_rule(text, None, False, concept)
        return None if rule is None else rule.written

    assert target("revščino", "poverty") == "revščin*"
    assert target("revščak", "poverty") == "revšč*"
    assert target("revščino", "word") == "revščin*"
    # A context rule labels only forms that no other allow rule admits.
    assert target("bedo", "poverty") == "bed*"
    assert target("bedo", "word") is None
    # An ending list is one word, as written.
    assert target("siromaštva", "poverty") == "siromašt{vo,va}"
