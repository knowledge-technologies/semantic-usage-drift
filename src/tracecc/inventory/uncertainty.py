"""Bootstrap resampling of independent units, and the intervals drawn from it.

Occurrences of one unit (a document, or the metadata value named by the
report's ``resample_by``, such as an issue) often share a sense, so they are
not independent evidence. Every bootstrap resamples whole units with
replacement; an occurrence's weight is the number of times its unit is drawn.

A share interval is the wider of the bootstrap percentile interval and the
binomial Wilson interval on the sampled occurrences: the bootstrap captures
the dependence within units, and Wilson keeps a bin with a single unit,
where the bootstrap has no spread, from looking certain.
"""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd

from tracecc.inventory.model import BOOTSTRAP_RESAMPLES, INTERVAL_LEVEL


def observation_units(frame: pd.DataFrame) -> np.ndarray:
    """Each observation's resampling unit as an integer code."""
    units = frame["unit"] if "unit" in frame else frame["document_id"]
    return np.unique(units.astype(str).to_numpy(), return_inverse=True)[1]


def bootstrap_weights(
    units: np.ndarray, *, seed: int, resamples: int = BOOTSTRAP_RESAMPLES,
) -> np.ndarray:
    """``resamples`` x observations: how often each one's unit is drawn."""
    rng = np.random.default_rng(seed)
    count = int(units.max()) + 1 if len(units) else 0
    draws = np.stack([
        np.bincount(rng.integers(0, count, count), minlength=count)
        for _ in range(resamples)
    ]) if count else np.zeros((resamples, 0), dtype=np.int64)
    return draws[:, units].astype(np.float64)


def weighted_tables(
    rows: np.ndarray, columns: np.ndarray, weights: np.ndarray, shape: tuple[int, int]
) -> np.ndarray:
    """Resamples x rows x columns of weighted counts."""
    tables = np.zeros((len(weights), *shape))
    flat = rows * shape[1] + columns
    for index, weight in enumerate(weights):
        tables[index] = np.bincount(flat, weights=weight, minlength=shape[0] * shape[1]).reshape(
            shape
        )
    return tables


def wilson(successes: np.ndarray, totals: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Two-sided Wilson interval at ``INTERVAL_LEVEL``; [0, 1] where a total is zero."""
    z = 1.959963984540054
    successes = np.asarray(successes, dtype=float)
    totals = np.asarray(totals, dtype=float)
    safe = np.where(totals > 0, totals, 1.0)
    share = successes / safe
    scale = 1.0 + z * z / safe
    center = (share + z * z / (2.0 * safe)) / scale
    half = z * np.sqrt(share * (1.0 - share) / safe + z * z / (4.0 * safe * safe)) / scale
    low = np.where(totals > 0, np.clip(center - half, 0.0, 1.0), 0.0)
    high = np.where(totals > 0, np.clip(center + half, 0.0, 1.0), 1.0)
    return low, high


def share_intervals(counts: np.ndarray, tables: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Intervals of each row's column shares: rows x columns low and high."""
    totals = counts.sum(axis=1, keepdims=True)
    low, high = wilson(counts, np.broadcast_to(totals, counts.shape))
    resampled_totals = tables.sum(axis=2, keepdims=True)
    with np.errstate(divide="ignore", invalid="ignore"):
        shares = np.where(resampled_totals > 0, tables / resampled_totals, np.nan)
    tail = (1.0 - INTERVAL_LEVEL) / 2.0
    with warnings.catch_warnings():
        # A bin that no resample reaches has no bootstrap interval.
        warnings.simplefilter("ignore", RuntimeWarning)
        boot_low = np.nanquantile(shares, tail, axis=0)
        boot_high = np.nanquantile(shares, 1.0 - tail, axis=0)
    boot_low = np.where(np.isnan(boot_low), 1.0, boot_low)
    boot_high = np.where(np.isnan(boot_high), 0.0, boot_high)
    return np.minimum(low, boot_low), np.maximum(high, boot_high)
