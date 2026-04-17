from pathlib import Path

import pandas as pd

from tracecc.clean import clean_corpus_file


def test_clean_corpus_file_deletes_ocr_artifacts(tmp_path: Path) -> None:
    source = tmp_path / "corpus.csv"
    output = tmp_path / "clean.csv"
    pd.DataFrame(
        {
            "uuid": ["d1", "d2"],
            "body": [
                "Before socialno delo fBHS|b^^^^^^^HB | J*® t lk_—_ 1 _~_^__ after",
                "Clean socialna pomoč text",
            ],
        }
    ).to_csv(source, index=False)

    changed_rows, deleted_spans, deleted_chars = clean_corpus_file(
        source,
        output,
        text_col="body",
    )

    cleaned = pd.read_csv(output)
    assert changed_rows == 1
    assert deleted_spans >= 1
    assert deleted_chars > 0
    assert "^^^^^^^" not in cleaned.loc[0, "body"]
    assert cleaned.loc[1, "body"] == "Clean socialna pomoč text"
