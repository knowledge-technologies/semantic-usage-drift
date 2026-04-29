from tracecc.snippets import PERIOD_METADATA_COLUMNS, SNIPPET_COLUMNS


def test_snippet_outputs_preserve_event_selection_metadata() -> None:
    for column in [
        "scale",
        "source_score_max",
        "source_score_mean",
        "source_score_median",
        "source_score_prominence",
        "source_prominence_area",
    ]:
        assert column in PERIOD_METADATA_COLUMNS
        assert column in SNIPPET_COLUMNS
