"""Choose displayed frames by support from distinct usages."""

from __future__ import annotations

import numpy as np

from tracecc.inventory.model import MAX_DISPLAY_SENSES


def displayed_frame_labels(labels: np.ndarray) -> tuple[int, ...]:
    """Largest frames, with numeric labels breaking ties; pass one label per group."""
    values, counts = np.unique(labels, return_counts=True)
    return tuple(
        int(value) for value, _count in sorted(
            zip(values, counts, strict=True), key=lambda item: (-int(item[1]), int(item[0]))
        )[:MAX_DISPLAY_SENSES]
    )
