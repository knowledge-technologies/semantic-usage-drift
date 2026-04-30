# Plan: Semantic similarity check during episode expansion

## Problem

The episode expansion in `_expand_episode_side` merges adjacent alarm segments
purely based on structural criteria (adjacency + threshold). This creates mega
episodes when two semantically distinct alarm segments happen to be structurally
adjacent. Example for val:

- seg 5 (2013-03-28 → 2013-08-31, alarm): one shift direction
- seg 6 (2013-08-31 → 2013-12-16, alarm): possibly a different shift direction
- seg 7 (2013-12-16 → 2014-10-21, non-alarm bridge): mildly elevated
- seg 8 (2014-10-21 → 2015-02-07, alarm): yet another shift

Currently all four get merged into one episode (segs 5-7), producing a 572-day
structural event. The post-hoc semantic merge in sketch.py cannot undo this.

## Solution

Pass prototype prefix data into `segment_drift_timeline` and down into the
episode expansion. When the expansion considers absorbing an adjacent alarm
segment, compute the cosine similarity between the prototype signatures of the
existing alarm and the candidate alarm. Only absorb if they're semantically
similar (same shift direction).

## Changes

### 1. `src/tracecc/segments.py` — `segment_drift_timeline`

Add an optional `prefix_map` parameter (a dict mapping concept_id → prefix data).
Pass it through to `_multiscale_episode_ranges`.

```python
def segment_drift_timeline(
    scores: pd.DataFrame,
    *,
    ...
    prefix_map: dict[str, _PrefixMap] | None = None,  # NEW
) -> tuple[pd.DataFrame, pd.DataFrame]:
```

In the concept loop, extract the per-concept prefix data and pass it to
`_event_rows_from_segments` (which passes it to `_multiscale_episode_ranges`).

### 2. `src/tracecc/segments.py` — `_multiscale_episode_ranges`

Accept `prefix_map` and `ordered` (the collapsed timeline) parameters.
Pass them through to `_expand_episode_side`.

When expanding, compute the prototype mean for each alarm segment's interval
using the prefix data. Compare adjacent alarms using cosine similarity before
absorbing.

New helper: `_segment_prototype_signature` that computes the right-side
prototype mean for a segment's interval (using the segment's row_start/row_end
to find the collapsed timeline rows, then their window_start/window_end for
the prefix query).

### 3. `src/tracecc/segments.py` — `_expand_episode_side`

Add a check: when `candidate_is_alarm` is True and the candidate IS adjacent
to an existing alarm, compute cosine similarity between:
- The prototype signature of the nearest existing alarm in the episode
- The prototype signature of the candidate alarm

Only absorb if cosine similarity >= threshold (e.g., 0.90).

The threshold should be lower than the post-hoc semantic merge threshold
(0.97/0.985) because we're comparing raw segment-level signatures, not
full event signatures.

### 4. `src/tracecc/segments.py` — Bridge-through-candidate check

When bridging through a non-alarm segment (the `bridge` path at line 698-722),
also check semantic similarity between the alarm on the near side and the
segment beyond the bridge. This prevents bridging through 309-day mildly
elevated segments to reach a semantically different alarm.

### 5. `src/tracecc/sketch.py` — `resolve_drift_events`

Load prefix data BEFORE calling `segment_drift_timeline`, then pass it in.

```python
prefix_rows = _load_event_prefix_rows(connection, ...)
prefix_map = _prototype_prefix_groups(prefix_rows, vector_dim=vector_dim)
segments, result = segment_drift_timeline(
    frame, ..., prefix_map=prefix_map,
)
```

### 6. New helper functions in `segments.py`

`_segment_prototype_mean`:
- Given a segment (with row_start, row_end) and the collapsed timeline, find
  the rows within the segment's interval
- Use the prefix data to compute the prototype mean for the segment's content
  interval
- Returns the mean vector or None

`_cosine_similarity` (in segments.py or shared utility):
- Simple cosine similarity between two numpy arrays

### 7. Constants

Add to segments.py:
```python
EPISODE_SEMANTIC_THRESHOLD = 0.90
```

### 8. Tests

- Test that adjacent alarms with similar prototypes get merged into one episode
- Test that adjacent alarms with dissimilar prototypes stay as separate episodes
- Test that bridging through a non-alarm segment respects semantic similarity

## Key design decisions

1. **Where to compute signatures**: Per-segment, using the prototype prefix sums.
   Each segment covers a time interval in the collapsed timeline. The prototype
   mean for that interval gives a 32-dim signature of the content during that
   segment.

2. **What to compare**: The right-side (current) prototype mean of the nearest
   alarm in the episode vs the candidate alarm's right-side prototype mean.
   This captures whether the shifted content is semantically the same.

3. **Threshold**: 0.90 (more permissive than the 0.97 post-hoc merge) because
   segment-level signatures are noisier than full event signatures. We want to
   avoid false splits (which are fixable by the semantic merge) while preventing
   the most egregious false merges.

4. **Graceful degradation**: If prefix_map is None (no database access, e.g.,
   in tests), skip the semantic check entirely. This preserves backward
   compatibility.
