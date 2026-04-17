from pathlib import Path

import duckdb
import pandas as pd
import pytest

from tracecc.db import ensure_schema
from tracecc.ingest import ingest_corpus
from tracecc.targets import TargetError, load_targets, materialize_occurrences, normalize_targets
from tracecc.text import (
    TextSpan,
    context_window,
    delete_ocr_noise,
    is_ocr_noise_token,
    iter_term_spans,
    mask_ocr_noise,
    ocr_noise_ranges,
)


def test_iter_term_spans_matches_casefolded_phrase() -> None:
    spans = list(iter_term_spans("Climate   Change and climate change.", "climate change"))

    assert spans == [TextSpan(0, 16), TextSpan(21, 35)]


def test_context_window_returns_token_radius() -> None:
    text = "zero one two target three four five"

    context = context_window(text, TextSpan(13, 19), token_radius=2)

    assert context == "one two target three four"


def test_mask_ocr_noise_removes_image_artifact_span() -> None:
    text = (
        "Before socialno delo "
        "fBHS|b^^^^^^^HB | J*® t lk_—_ 1 _~_^__ i^MHKMMMMMMtBm^m^^^t "
        "after socialna pomoč"
    )

    masked = mask_ocr_noise(text)

    assert len(masked) == len(text)
    assert "socialno delo" in masked
    assert "socialna pomoč" in masked
    assert "^^^^^^^" not in masked
    assert "MHKMMMMMM" not in masked


def test_delete_ocr_noise_removes_image_artifact_span() -> None:
    text = (
        "Before socialno delo "
        "fBHS|b^^^^^^^HB | J*® t lk_—_ 1 _~_^__ i^MHKMMMMMMtBm^m^^^t "
        "after socialna pomoč"
    )

    cleaned = delete_ocr_noise(text)

    assert len(cleaned) < len(text)
    assert cleaned == "Before socialno delo after socialna pomoč"


def test_ocr_noise_ranges_preserve_text_between_separate_artifacts() -> None:
    text = "Normal text fBHS|b^^^^^^^HB socialno delo _^_^_^_^_ end"

    ranges = ocr_noise_ranges(text)
    spans = list(iter_term_spans(text, "socialno delo"))

    assert ranges == [(12, 27), (42, 51)]
    assert spans == [TextSpan(28, 41)]


def test_context_window_uses_cleaned_input() -> None:
    text = (
        "before words socialno delo "
        "fBHS|b^^^^^^^HB | J*® t lk_—_ 1 _~_^__ i^MHKMMMMMMtBm^m^^^t "
        "after words"
    )
    cleaned = delete_ocr_noise(text)

    context = context_window(cleaned, TextSpan(13, 26), token_radius=12)

    assert "socialno delo" in context
    assert "^^^^^^^" not in context
    assert "after words" in context


def test_is_ocr_noise_token_keeps_normal_words() -> None:
    assert is_ocr_noise_token("socialno") is False
    assert is_ocr_noise_token("fBHS|b^^^^^^^HB") is True


def test_normalize_targets_rejects_missing_columns() -> None:
    with pytest.raises(TargetError, match="Missing target columns"):
        normalize_targets(pd.DataFrame({"concept": ["x"]}))


def test_load_targets_and_materialize_occurrences(tmp_path: Path) -> None:
    corpus = tmp_path / "corpus.csv"
    targets = tmp_path / "targets.csv"
    pd.DataFrame(
        {
            "document_id": ["d1", "d2"],
            "text": ["Climate change is discussed.", "No match here."],
            "timestamp": ["2020-01-01", "2020-01-02"],
        }
    ).to_csv(corpus, index=False)
    pd.DataFrame({"concept_id": ["climate"], "term": ["climate change"]}).to_csv(
        targets,
        index=False,
    )
    connection = duckdb.connect(":memory:")
    ensure_schema(connection)
    ingest_corpus(
        connection,
        corpus,
        id_col="document_id",
        text_col="text",
        timestamp_col="timestamp",
    )

    target_count = load_targets(connection, targets)
    occurrence_count = materialize_occurrences(connection, context_tokens=4)

    assert target_count == 1
    assert occurrence_count == 1
    occurrence = connection.execute(
        "SELECT concept_id, term, char_start, char_end FROM occurrences"
    ).fetchone()
    assert occurrence == ("climate", "climate change", 0, 14)
