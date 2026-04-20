"""Typed wrappers around tqdm progress bars."""

from collections.abc import Iterable, Iterator
from typing import Any, cast

from tqdm.auto import tqdm


def progress_iter[T](
    iterable: Iterable[T],
    *,
    enabled: bool,
    total: int | None = None,
    desc: str,
    unit: str,
) -> Iterator[T]:
    """Yield items from an iterable, optionally wrapped by tqdm."""
    if not enabled:
        yield from iterable
        return

    wrapped = cast(
        Iterable[T],
        tqdm(iterable, total=total, desc=desc, unit=unit),
    )
    yield from wrapped


def progress_message(message: str, *, enabled: bool) -> None:
    """Write a progress-safe status message."""
    if enabled:
        tqdm.write(message)


class StageProgress:
    """Small typed wrapper around tqdm for stage progress."""

    def __init__(self, *, enabled: bool, total: int, desc: str = "Pipeline") -> None:
        self.progress: Any | None = None
        if enabled:
            self.progress = tqdm(total=total, desc=desc, unit="stage")

    def update(self) -> None:
        if self.progress is not None:
            self.progress.update()

    def close(self) -> None:
        if self.progress is not None:
            self.progress.close()
