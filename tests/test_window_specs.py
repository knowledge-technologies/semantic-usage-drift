import pandas as pd

from tracecc.sketch import DEFAULT_MULTISCALE_WINDOWS, parse_window_spec


def test_default_multiscale_windows_use_distinct_month_and_year_units() -> None:
    assert DEFAULT_MULTISCALE_WINDOWS == ("30D", "6M", "2Y")


def test_parse_window_spec_supports_day_month_and_year_units() -> None:
    day_label, day_delta = parse_window_spec("30D")
    month_label, month_delta = parse_window_spec("6m")
    year_label, year_delta = parse_window_spec("2Y")

    assert day_label == "30D"
    assert month_label == "6M"
    assert year_label == "2Y"
    assert day_delta == pd.Timedelta(days=30)
    assert month_delta > pd.Timedelta(days=180)
    assert month_delta < pd.Timedelta(days=183)
    assert year_delta > pd.Timedelta(days=730)
    assert year_delta < pd.Timedelta(days=731)
