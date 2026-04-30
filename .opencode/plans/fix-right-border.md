# Fix right border truncation of events

## Problem
Events are cut short on the right border. The shifted content extends through
`comparison_end` of the last anchor row, but `anchor_end` is set to
`segment_end` (the ruptures segment boundary), which is the transition
boundary. This cuts events short by roughly one window width (10-40 days).

## Changes

### 1. `src/tracecc/segments.py` — `_multiscale_event_rows_from_segments`

**Line 527:** Replace
```python
anchor_end = _timestamp_cell(cast(object, end_segment["segment_end"]))
```
With:
```python
anchor_end = _max_timestamp(event_rows, "comparison_end")
```

**Line 543:** Replace
```python
support_end = _max_timestamp(event_rows, "window_end")
```
With:
```python
support_end = _max_timestamp(event_rows, "comparison_end")
```

### 2. `src/tracecc/segments.py` — `_event_rows_from_segments` (non-multiscale path)

**Line 451:** Replace
```python
anchor_end = _timestamp_cell(cast(object, current["segment_end"]))
```
With:
```python
anchor_end = _max_timestamp(event_rows, "comparison_end")
```

**Line 462:** Replace
```python
support_end = _max_timestamp(event_rows, "window_end")
```
With:
```python
support_end = _max_timestamp(event_rows, "comparison_end")
```

### 3. `src/tracecc/segments.py` — `_event_evidence_interval`

**peak-row mode (lines 776-779):** Replace
```python
return _timestamp_cell(cast(object, peak["window_start"])), _timestamp_cell(
    cast(object, peak["window_end"])
)
```
With:
```python
return _timestamp_cell(cast(object, peak["window_start"])), _timestamp_cell(
    cast(object, peak["comparison_end"])
)
```

**peak-day mode (lines 781-783):** Replace
```python
peak_start = _timestamp_cell(cast(object, peak["window_start"]))
return peak_start, _next_anchor_end(rows, peak_start)
```
With:
```python
peak_start = _timestamp_cell(cast(object, peak["window_start"]))
return peak_start, _timestamp_cell(cast(object, peak["comparison_end"]))
```

**alarm-anchors mode (lines 789-790):** Replace
```python
start = _min_timestamp(alarm_rows, "window_start")
return start, _next_anchor_end(rows, _max_timestamp(alarm_rows, "window_start"))
```
With:
```python
start = _min_timestamp(alarm_rows, "window_start")
return start, _max_timestamp(alarm_rows, "comparison_end")
```

### 4. Tests in `tests/test_segments.py`

Add a test that verifies `anchor_end` extends to `comparison_end` when
constructing multiscale event rows. The test should set up scores where the
last row's `comparison_end` is well past the segment boundary, and assert
that the resulting event's `window_end` reaches that `comparison_end`.

### 5. Run tests
```bash
python -m pytest tests/ -q
```
