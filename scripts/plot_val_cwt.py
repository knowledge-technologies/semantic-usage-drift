"""Plot existing drift curves for ``val`` and their CWT scalograms."""

from __future__ import annotations

import argparse
import os
from pathlib import Path

import numpy as np
import pandas as pd


DEFAULT_INPUT = Path(
    "reports/social_services_prototype32_window30D,6M,2Y_support10/drift/drift_scores.csv"
)
DEFAULT_OUTPUT_DIR = Path("reports/social_services_prototype32_window30D,6M,2Y_support10/cwt")
DEFAULT_SCALES = ("30D", "6M", "2Y")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Render drift timelines and CWT scalograms for the word 'val'.",
    )
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT, help="Path to drift_scores.csv.")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help="Directory where the PNG files will be written.",
    )
    parser.add_argument("--concept", default="val", help="Concept ID to plot.")
    parser.add_argument(
        "--score-column",
        default="score",
        choices=("score", "weighted_score"),
        help="Which drift curve to use for the timeline and CWT.",
    )
    return parser.parse_args()


def configure_matplotlib() -> None:
    os.environ["MPLCONFIGDIR"] = "/tmp"
    os.environ["MPLBACKEND"] = "Agg"
    import matplotlib

    matplotlib.use("Agg", force=True)


def load_series(input_path: Path, *, concept: str, scale: str, score_column: str) -> pd.DataFrame:
    frame = pd.read_csv(input_path)
    required = {"concept_id", "scale", "window_start", "window_end", score_column}
    missing = sorted(required.difference(frame.columns))
    if missing:
        raise ValueError(f"input is missing columns: {', '.join(missing)}")

    subset = frame.loc[frame["concept_id"].eq(concept) & frame["scale"].eq(scale)].copy()
    if subset.empty:
        raise ValueError(f"no rows found for concept={concept!r}, scale={scale!r}")

    subset["window_start"] = pd.to_datetime(subset["window_start"])
    subset["window_end"] = pd.to_datetime(subset["window_end"])
    subset["timeline_x"] = subset["window_start"] + (subset["window_end"] - subset["window_start"]) / 2

    aggregated = (
        subset.groupby("timeline_x", as_index=False)[score_column]
        .median()
        .sort_values("timeline_x")
        .reset_index(drop=True)
    )
    if len(aggregated) < 8:
        raise ValueError(f"not enough timeline points for scale={scale!r}: {len(aggregated)}")
    return aggregated


def morlet_cwt(values: np.ndarray, widths: np.ndarray, *, omega0: float = 6.0) -> np.ndarray:
    centered = values.astype(float) - float(np.mean(values))
    scale = float(np.std(centered))
    normalized = centered / scale if scale > 0.0 else centered

    coefficients: list[np.ndarray] = []
    for width in widths:
        radius = max(8, int(np.ceil(6.0 * float(width))))
        t = np.arange(-radius, radius + 1, dtype=float)
        wavelet = (
            (np.pi ** -0.25)
            * np.exp(1j * omega0 * t / width)
            * np.exp(-(t**2) / (2.0 * width**2))
            / np.sqrt(width)
        )
        convolved = np.convolve(normalized, np.conj(wavelet[::-1]), mode="same")
        if len(convolved) != len(normalized):
            start = max(0, (len(convolved) - len(normalized)) // 2)
            convolved = convolved[start : start + len(normalized)]
        coefficients.append(convolved)
    return np.abs(np.vstack(coefficients))


def choose_cwt_widths(n_points: int) -> np.ndarray:
    if n_points < 16:
        raise ValueError(f"not enough points for CWT: {n_points}")
    min_width = 2.0
    max_width = min(max(12.0, n_points / 12.0), 32.0)
    width_count = 24
    widths = np.unique(np.rint(np.geomspace(min_width, max_width, num=width_count)).astype(int))
    return widths.astype(float)


def smooth_series(values: np.ndarray) -> np.ndarray:
    if len(values) < 3:
        return values.astype(float)
    window = 7 if len(values) >= 21 else 5
    return (
        pd.Series(values, dtype=float)
        .rolling(window=window, center=True, min_periods=1)
        .mean()
        .to_numpy(dtype=float)
    )


def plot_scale(
    data: pd.DataFrame,
    *,
    concept: str,
    scale: str,
    score_column: str,
    output_path: Path,
    x_limits: tuple[pd.Timestamp, pd.Timestamp],
    cwt_vmax: float,
) -> None:
    import matplotlib.dates as mdates
    import matplotlib.pyplot as plt

    x = pd.to_datetime(data["timeline_x"])
    y_raw = data[score_column].to_numpy(dtype=float)
    y_smooth = smooth_series(y_raw)
    widths = choose_cwt_widths(len(y_smooth))
    power = morlet_cwt(y_smooth, widths)
    global_x_num = mdates.date2num([x_limits[0].to_pydatetime(), x_limits[1].to_pydatetime()])

    fig = plt.figure(figsize=(14, 8.6), constrained_layout=True)
    grid = fig.add_gridspec(3, 1, height_ratios=[1.0, 1.35, 0.10], hspace=0.15)
    timeline_ax = fig.add_subplot(grid[0])
    cwt_ax = fig.add_subplot(grid[1], sharex=timeline_ax)
    color_ax = fig.add_subplot(grid[2])

    timeline_ax.plot(x, y_raw, color="#93c5fd", linewidth=1.2, alpha=0.55)
    timeline_ax.plot(x, y_smooth, color="#1d4ed8", linewidth=2.3)
    timeline_ax.fill_between(x, y_smooth, np.min(y_smooth), color="#93c5fd", alpha=0.22)
    timeline_ax.set_ylabel(score_column.replace("_", " "))
    timeline_ax.set_title(f"{concept} | {scale} drift timeline and CWT")
    timeline_ax.grid(axis="y", color="#cbd5e1", linewidth=0.8, alpha=0.6)
    timeline_ax.set_xlim(x_limits)

    image = cwt_ax.imshow(
        power,
        aspect="auto",
        origin="lower",
        cmap="magma",
        extent=[global_x_num.min(), global_x_num.max(), widths.min(), widths.max()],
        vmin=0.0,
        vmax=cwt_vmax,
    )
    cwt_ax.set_ylabel("CWT scale")
    cwt_ax.set_xlabel("Window midpoint")
    cwt_ax.xaxis_date()
    cwt_ax.xaxis.set_major_locator(mdates.AutoDateLocator())
    cwt_ax.xaxis.set_major_formatter(mdates.ConciseDateFormatter(cwt_ax.xaxis.get_major_locator()))
    cwt_ax.set_xlim(x_limits)
    fig.colorbar(image, cax=color_ax, orientation="horizontal", label="|CWT coefficient|")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=180)
    plt.close(fig)


def main() -> None:
    args = parse_args()
    configure_matplotlib()
    series_by_scale = {
        scale: load_series(args.input, concept=args.concept, scale=scale, score_column=args.score_column)
        for scale in DEFAULT_SCALES
    }
    widths_by_scale = {
        scale: choose_cwt_widths(len(data))
        for scale, data in series_by_scale.items()
    }
    cwt_vmax = max(
        float(
            morlet_cwt(
                smooth_series(data[args.score_column].to_numpy(dtype=float)),
                widths_by_scale[scale],
            ).max()
        )
        for scale, data in series_by_scale.items()
    )
    global_start = min(pd.Timestamp(data["timeline_x"].min()) for data in series_by_scale.values())
    global_end = max(pd.Timestamp(data["timeline_x"].max()) for data in series_by_scale.values())
    x_limits = (global_start, global_end)

    for scale in DEFAULT_SCALES:
        data = series_by_scale[scale]
        output_path = args.output_dir / f"{args.concept}_{scale}_timeline_cwt.png"
        plot_scale(
            data,
            concept=args.concept,
            scale=scale,
            score_column=args.score_column,
            output_path=output_path,
            x_limits=x_limits,
            cwt_vmax=cwt_vmax,
        )
        print(output_path)


if __name__ == "__main__":
    main()
