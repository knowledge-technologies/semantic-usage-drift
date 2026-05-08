from pathlib import Path

import pandas as pd

from tracecc.clean import (
    clean_corpus_file,
    clean_corpus_file_second_pass,
    clean_corpus_file_with_second_pass,
    clean_main_ocr_text,
    clean_second_pass_text,
)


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


def test_main_cleaner_removes_noisy_ocr_preamble() -> None:
    noisy_prefix = (
        "£9 :-.: * ■ m m b^:sih^i^^^bhhhhhhhi^h * *\"?? -'w$ i/ . :< "
        "Bffi9B v c tj v y j c i-iii) hfj i šniika f aw;<Jn i&fl?Wi "
        "VWi»fl llffldf«MiIlM™ Eatltnitnmmai-M "
    )
    body = noisy_prefix + "Pooblašteni prodajalec Autocornmerce, HC Ljubljana"

    cleaned, ranges = clean_main_ocr_text(body)

    assert ranges
    assert cleaned.startswith("Pooblašteni prodajalec Autocornmerce")
    assert "Bffi9B" not in cleaned


def test_second_pass_cleaner_removes_leftover_artifacts_and_preserves_caps(tmp_path: Path) -> None:
    source = tmp_path / "corpus.csv"
    output = tmp_path / "clean2.csv"
    pd.DataFrame(
        {
            "uuid": ["d1", "d2"],
            "title": ["JAVNI RAZPIS ZA DELO", "Normalen naslov"],
            "body": [
                "Uvod BBSajMMBMMMBwMPw HHBHBBONM8iniH konec.",
                "SOCIALNO VARSTVO IN POMOČ ostane zapisano.",
            ],
        }
    ).to_csv(source, index=False)

    changed_rows, deleted_spans, deleted_chars = clean_corpus_file_second_pass(
        source,
        output,
        text_cols=["title", "body"],
    )

    cleaned = pd.read_csv(output)
    assert changed_rows == 1
    assert deleted_spans == 2
    assert deleted_chars > 0
    assert "BBSajMMBMMMBwMPw" not in cleaned.loc[0, "body"]
    assert "HHBHBBONM8iniH" not in cleaned.loc[0, "body"]
    assert cleaned.loc[0, "title"] == "JAVNI RAZPIS ZA DELO"
    assert cleaned.loc[1, "body"] == "SOCIALNO VARSTVO IN POMOČ ostane zapisano."


def test_second_pass_cleaner_removes_twenty_character_tokens(tmp_path: Path) -> None:
    source = tmp_path / "corpus.csv"
    output = tmp_path / "clean-long-token.csv"
    pd.DataFrame(
        {
            "uuid": ["d1"],
            "title": [
                "FORCATENATO-s DOTËMUNDTËKALO]NËSHUMËMËSHPE]TËNËPËRKORRIDORIN8"
            ],
            "body": ["NATO ostane kot normalna beseda."],
        }
    ).to_csv(source, index=False)

    changed_rows, deleted_spans, deleted_chars = clean_corpus_file_second_pass(
        source,
        output,
        text_cols=["title", "body"],
    )

    cleaned = pd.read_csv(output)
    assert changed_rows == 1
    assert deleted_spans == 1
    assert deleted_chars > 0
    assert cleaned.loc[0, "title"] == "FORCATENATO-s "
    assert cleaned.loc[0, "body"] == "NATO ostane kot normalna beseda."


def test_second_pass_cleaner_preserves_normal_punctuation_and_long_words() -> None:
    title = (
        "U BiH najdulje boravili turisti iz Latvije, Irana, Ukrajine, "
        "Kuvajta, Egipta... Gazela primorsko-notranjske regije"
    )

    cleaned, ranges = clean_second_pass_text(title)

    assert ranges == []
    assert cleaned == title


def test_second_pass_cleaner_normalizes_common_scraped_unicode() -> None:
    cleaned, ranges = clean_second_pass_text(
        "\uff21\uff22\uff23\u00a0homeopatsko\u2028zdravilo"
        "\u202fmehka\u00advezava\ufeff"
    )

    assert ranges == []
    assert cleaned == "ABC homeopatsko zdravilo mehkavezava"


def test_second_pass_cleaner_splits_comma_joined_words() -> None:
    cleaned, ranges = clean_second_pass_text(
        "ZDA,NATO,Ukrajina in 1,000 ostane številka"
    )

    assert ranges == []
    assert cleaned == "ZDA, NATO, Ukrajina in 1,000 ostane številka"


def test_second_pass_cleaner_decodes_common_south_slavic_html_entities() -> None:
    cleaned, ranges = clean_second_pass_text(
        "Granice zlo&amp;ccaron;ina i Višnji&cacute; uživao &zcaron;ivot"
    )

    assert ranges == []
    assert cleaned == "Granice zločina i Višnjić uživao život"


def test_combined_cleaner_runs_main_and_second_pass_with_one_write(tmp_path: Path) -> None:
    source = tmp_path / "corpus.csv"
    output = tmp_path / "clean-combined.csv"
    pd.DataFrame(
        {
            "uuid": ["d1"],
            "title": ["JAVNI RAZPIS ZA DELO"],
            "body": [
                "Before fBHS|b^^^^^^^HB | J*® t lk_—_ 1 _~_^__ "
                "BBSajMMBMMMBwMPw HHBHBBONM8iniH after"
            ],
        }
    ).to_csv(source, index=False)

    main_stats, second_stats = clean_corpus_file_with_second_pass(
        source,
        output,
        main_text_col="body",
        second_pass_text_cols=["title", "body"],
    )

    cleaned = pd.read_csv(output)
    assert main_stats[0] == 1
    assert second_stats[0] == 1
    assert "^^^^^^^" not in cleaned.loc[0, "body"]
    assert "BBSajMMBMMMBwMPw" not in cleaned.loc[0, "body"]
    assert cleaned.loc[0, "title"] == "JAVNI RAZPIS ZA DELO"
