"""Deterministic LSH sketching and drift scoring."""

from collections import Counter
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import cast

import duckdb
import numpy as np
import pandas as pd

from tracecc.progress import progress_iter


def random_hyperplanes(
    *,
    dimension: int,
    num_tables: int,
    num_bits: int,
    seed: int,
) -> np.ndarray:
    """Create deterministic random hyperplanes for LSH signatures."""
    rng = np.random.default_rng(seed)
    return rng.standard_normal((num_tables, num_bits, dimension))


def vector_signatures(vector: Iterable[float], hyperplanes: np.ndarray) -> list[str]:
    """Map one vector to one binary signature per LSH table."""
    array = np.asarray(list(vector), dtype=float)
    projections = hyperplanes @ array
    return ["".join("1" if value >= 0 else "0" for value in row) for row in projections]


def build_sketches(
    connection: duckdb.DuckDBPyConnection,
    *,
    num_tables: int = 16,
    num_bits: int = 64,
    seed: int = 13,
) -> int:
    """Build mergeable per-concept, per-day LSH sketch counts from stored vectors."""
    rows = connection.execute(
        """
        SELECT concept_id, CAST(timestamp AS DATE) AS temporal_unit, dimension, vector
        FROM vectors
        ORDER BY concept_id, temporal_unit
        """
    ).fetchall()
    if not rows:
        return 0

    dimension = int(rows[0][2])
    hyperplanes = random_hyperplanes(
        dimension=dimension,
        num_tables=num_tables,
        num_bits=num_bits,
        seed=seed,
    )
    counter: Counter[tuple[str, object, int, str]] = Counter()
    for concept_id, temporal_unit, row_dimension, vector in rows:
        if int(row_dimension) != dimension:
            raise ValueError("All vectors must have the same dimension for one sketch run")
        for table_index, signature in enumerate(vector_signatures(vector, hyperplanes)):
            counter[(str(concept_id), temporal_unit, table_index, signature)] += 1

    records = [
        {
            "concept_id": concept_id,
            "temporal_unit": temporal_unit,
            "table_index": table_index,
            "signature": signature,
            "count": count,
            "num_tables": num_tables,
            "num_bits": num_bits,
            "seed": seed,
        }
        for (concept_id, temporal_unit, table_index, signature), count in counter.items()
    ]
    frame = pd.DataFrame.from_records(records)
    for column in ["concept_id", "signature"]:
        frame[column] = frame[column].astype(str).astype(object)

    connection.execute(
        "DELETE FROM sketches WHERE num_tables = ? AND num_bits = ? AND seed = ?",
        [num_tables, num_bits, seed],
    )
    connection.register("_tracecc_sketches", frame)
    try:
        connection.execute(
            """
            INSERT INTO sketches (
                concept_id,
                temporal_unit,
                table_index,
                signature,
                count,
                num_tables,
                num_bits,
                seed
            )
            SELECT
                concept_id,
                temporal_unit,
                table_index,
                signature,
                count,
                num_tables,
                num_bits,
                seed
            FROM _tracecc_sketches
            """
        )
    finally:
        connection.unregister("_tracecc_sketches")
    return len(frame)


DRIFT_COLUMNS = [
    "concept_id",
    "window_start",
    "window_end",
    "comparison_start",
    "comparison_end",
    "score",
    "left_count",
    "right_count",
    "method",
]


def cosine_distance(left: Mapping[str, int], right: Mapping[str, int]) -> float:
    """Compute cosine distance between sparse count vectors."""
    if not left or not right:
        return 0.0
    keys = set(left).union(right)
    dot = sum(float(left.get(key, 0)) * float(right.get(key, 0)) for key in keys)
    left_norm = np.sqrt(sum(float(value) ** 2 for value in left.values()))
    right_norm = np.sqrt(sum(float(value) ** 2 for value in right.values()))
    if left_norm == 0.0 or right_norm == 0.0:
        return 0.0
    return float(1.0 - (dot / (left_norm * right_norm)))


def normalized_l1_distance(left: Mapping[str, int], right: Mapping[str, int]) -> float:
    """Compute total variation distance between sparse count distributions."""
    left_total = sum(left.values())
    right_total = sum(right.values())
    if left_total == 0 or right_total == 0:
        return 0.0
    keys = set(left).union(right)
    distance = sum(
        abs((left.get(key, 0) / left_total) - (right.get(key, 0) / right_total)) for key in keys
    )
    return float(0.5 * distance)


def normalized_l1_against_baseline(
    baseline: Mapping[str, int],
    current: Mapping[str, int],
) -> float:
    """Compute total variation distance by iterating only over current keys.

    This is exact when ``baseline`` is the full historical distribution and ``current`` is
    the active comparison window. Keys present in the baseline but absent from the current
    window contribute the remaining baseline probability mass.
    """
    baseline_total = sum(baseline.values())
    current_total = sum(current.values())
    if baseline_total == 0 or current_total == 0:
        return 0.0

    baseline_mass_on_current = 0
    current_terms = 0.0
    for key, current_count in current.items():
        baseline_count = baseline.get(key, 0)
        baseline_mass_on_current += baseline_count
        current_terms += abs((baseline_count / baseline_total) - (current_count / current_total))

    baseline_only_mass = 1.0 - (baseline_mass_on_current / baseline_total)
    return float(0.5 * (current_terms + baseline_only_mass))


def _aggregate(rows: pd.DataFrame) -> Counter[str]:
    counts: Counter[str] = Counter()
    for table_index, signature, count in rows[["table_index", "signature", "count"]].itertuples(
        index=False,
        name=None,
    ):
        counts[f"{table_index}:{signature}"] += int(count)
    return counts


def _daily_counters(rows: pd.DataFrame) -> dict[pd.Timestamp, Counter[str]]:
    daily: dict[pd.Timestamp, Counter[str]] = {}
    for temporal_unit, table_index, signature, count in rows[
        ["temporal_unit", "table_index", "signature", "count"]
    ].itertuples(index=False, name=None):
        date = cast(pd.Timestamp, pd.Timestamp(temporal_unit))
        counter = daily.setdefault(date, Counter())
        counter[f"{table_index}:{signature}"] += int(count)
    return daily


def _counter_total(counter: Mapping[str, int]) -> int:
    return sum(counter.values())


def _add_counter(target: Counter[str], source: Mapping[str, int]) -> None:
    for key, value in source.items():
        target[key] += value


def _subtract_counter(target: Counter[str], source: Mapping[str, int]) -> None:
    for key, value in source.items():
        next_value = target[key] - value
        if next_value > 0:
            target[key] = next_value
        else:
            target.pop(key, None)


def detect_drift(
    connection: duckdb.DuckDBPyConnection,
    *,
    window: str = "7D",
    num_tables: int = 16,
    num_bits: int = 64,
    seed: int = 13,
    out_dir: Path | None = None,
    baseline: str = "adjacent",
    show_progress: bool = False,
) -> pd.DataFrame:
    """Score rolling sketch windows and optionally export reports."""
    if baseline not in {"adjacent", "previous"}:
        raise ValueError("baseline must be 'adjacent' or 'previous'")

    sketches = connection.execute(
        """
        SELECT concept_id, temporal_unit, table_index, signature, count
        FROM sketches
        WHERE num_tables = ? AND num_bits = ? AND seed = ?
        ORDER BY concept_id, temporal_unit
        """,
        [num_tables, num_bits, seed],
    ).fetchdf()
    if sketches.empty:
        result = pd.DataFrame(columns=DRIFT_COLUMNS)
        _store_drift_scores(connection, result)
        return result

    sketches["temporal_unit"] = pd.to_datetime(sketches["temporal_unit"])
    window_delta = cast(pd.Timedelta, pd.Timedelta(window))
    records: list[dict[str, object]] = []
    concept_groups = list(sketches.groupby("concept_id"))
    for concept_id, concept_rows in progress_iter(
        concept_groups,
        enabled=show_progress,
        total=len(concept_groups),
        desc="Detecting concepts",
        unit="concepts",
    ):
        dates = sorted(pd.to_datetime(concept_rows["temporal_unit"].unique()))
        if len(dates) < 2:
            continue
        records.extend(
            _detect_concept_drift(
                str(concept_id),
                concept_rows,
                dates=dates,
                window_delta=window_delta,
                baseline=baseline,
                show_progress=show_progress,
            )
        )

    result = pd.DataFrame.from_records(records, columns=DRIFT_COLUMNS)
    if not result.empty:
        result = result.sort_values("score", ascending=False).reset_index(drop=True)
    _store_drift_scores(connection, result)
    if out_dir is not None:
        out_dir.mkdir(parents=True, exist_ok=True)
        result.to_csv(out_dir / "drift_scores.csv", index=False)
        result.to_parquet(out_dir / "drift_scores.parquet", index=False)
    return result


def _detect_concept_drift(
    concept_id: str,
    concept_rows: pd.DataFrame,
    *,
    dates: list[pd.Timestamp],
    window_delta: pd.Timedelta,
    baseline: str,
    show_progress: bool,
) -> list[dict[str, object]]:
    records: list[dict[str, object]] = []
    if baseline == "adjacent":
        for split in progress_iter(
            dates[1:],
            enabled=show_progress,
            total=len(dates) - 1,
            desc=f"{concept_id} adjacent windows",
            unit="windows",
        ):
            left_start = split - window_delta
            left_end = split
            right_start = split
            right_end = split + window_delta
            left_rows = _rows_between(concept_rows, left_start, left_end)
            right_rows = _rows_between(concept_rows, right_start, right_end)
            left_count = sum(int(value) for value in left_rows["count"].to_list())
            right_count = sum(int(value) for value in right_rows["count"].to_list())
            if left_count == 0 or right_count == 0:
                continue
            records.append(
                {
                    "concept_id": str(concept_id),
                    "window_start": left_start,
                    "window_end": left_end,
                    "comparison_start": right_start,
                    "comparison_end": right_end,
                    "score": cosine_distance(_aggregate(left_rows), _aggregate(right_rows)),
                    "left_count": left_count,
                    "right_count": right_count,
                    "method": "lsh_cosine",
                }
            )
        return records

    daily = _daily_counters(concept_rows)
    first_date = min(dates)
    previous_counts: Counter[str] = Counter()
    current_counts: Counter[str] = Counter()
    previous_index = 0
    current_start_index = 0
    current_end_index = 0

    for window_start in progress_iter(
        dates,
        enabled=show_progress,
        total=len(dates),
        desc=f"{concept_id} previous windows",
        unit="windows",
    ):
        window_end = window_start + window_delta

        while previous_index < len(dates) and dates[previous_index] < window_start:
            _add_counter(previous_counts, daily[dates[previous_index]])
            previous_index += 1

        while current_start_index < len(dates) and dates[current_start_index] < window_start:
            _subtract_counter(current_counts, daily[dates[current_start_index]])
            current_start_index += 1

        while current_end_index < len(dates) and dates[current_end_index] < window_end:
            _add_counter(current_counts, daily[dates[current_end_index]])
            current_end_index += 1

        previous_count = _counter_total(previous_counts)
        current_count = _counter_total(current_counts)
        if previous_count == 0 or current_count == 0:
            continue
        records.append(
            {
                "concept_id": concept_id,
                "window_start": window_start,
                "window_end": window_end,
                "comparison_start": first_date,
                "comparison_end": window_start,
                "score": normalized_l1_against_baseline(previous_counts, current_counts),
                "left_count": previous_count,
                "right_count": current_count,
                "method": "lsh_previous_normalized_l1",
            }
        )
    return records


def _rows_between(
    rows: pd.DataFrame,
    start: pd.Timestamp,
    end: pd.Timestamp,
) -> pd.DataFrame:
    return cast(
        pd.DataFrame,
        rows[(rows["temporal_unit"] >= start) & (rows["temporal_unit"] < end)],
    )


def _store_drift_scores(connection: duckdb.DuckDBPyConnection, scores: pd.DataFrame) -> None:
    connection.execute("DELETE FROM drift_scores")
    if scores.empty:
        return
    frame = scores.copy()
    frame["concept_id"] = frame["concept_id"].astype(str).astype(object)
    frame["method"] = frame["method"].astype(str).astype(object)
    connection.register("_tracecc_drift_scores", frame)
    try:
        connection.execute(
            """
            INSERT INTO drift_scores (
                concept_id,
                window_start,
                window_end,
                comparison_start,
                comparison_end,
                score,
                left_count,
                right_count,
                method
            )
            SELECT
                concept_id,
                window_start,
                window_end,
                comparison_start,
                comparison_end,
                score,
                left_count,
                right_count,
                method
            FROM _tracecc_drift_scores
            """
        )
    finally:
        connection.unregister("_tracecc_drift_scores")
