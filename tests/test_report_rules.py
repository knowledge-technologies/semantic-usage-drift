from pathlib import Path

from tracecc.report_rules import concept_rules_html, shared_rules_html
from tracecc.rules import load_target_rules


def test_rules_show_their_lines_comments_and_counts(tmp_path: Path) -> None:
    path = tmp_path / "rules.txt"
    path.write_text(
        "-*\n"
        "\n"
        "# --- Poverty -------\n"
        "# beda, not bedak\n"
        "+bed{a,e}:concept=poverty,word=beda\n"
        "-duševn* bed*:concept=poverty\n"
        "+revščin*:concept=poverty\n"
        "+delavec:concept=labour\n",
        encoding="utf-8",
    )
    rules = load_target_rules(path).rules
    source = str(path.resolve())
    html = concept_rules_html(rules, "poverty", [(source, 5, 30), (source, 7, 10)])

    assert "Rules (3)" in html
    # One row for the expanded line, as written, with the comment above it.
    assert html.count("+bed{a,e}:concept=poverty,word=beda") == 1
    assert "Poverty<br>beda, not bedak" in html and "---" not in html
    assert "30 (75%)" in html and "10 (25%)" in html
    assert 'class="ruleDeny"' in html and "rules.txt:6" in html
    assert "delavec" not in html and "-*" not in html
    assert "-*" in shared_rules_html(rules)
