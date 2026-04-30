1. Keep PELT, tune it harder

  Use the current multiscale-ruptures path and keep improving the knobs around src/tracecc/segments.py:61: penalty schedule, smoothing by scale, custom cost weighting, min segment size, and
  post-merge rules.

  Pros:

  - Lowest implementation cost.
  - Preserves the current outputs and mental model.
  - Easy to benchmark because the pipeline already exists.
  - Useful if the failures are mostly a small number of recurring pathologies.

  Cons:

  - It still asks one mechanism to solve two jobs: segmentation and event comparison.
  - Penalty tuning will stay concept-sensitive and scale-sensitive.
  - You will keep getting edge cases where a statistically reasonable boundary is semantically wrong.
  - The fix surface tends to become patchy: more heuristics around a mismatched core.

  Best when:

  - You need incremental improvement quickly.
  - You want to avoid introducing a new resolver yet.

  2. Penalty sweep / stability selection around PELT

  Instead of one penalty, run PELT over a grid of penalties and keep boundaries or events that are stable across runs. This can be treated like consensus segmentation.

  How it works:

  - Run PELT at penalties from low to high.
  - Collect breakpoint frequency by time.
  - Collapse nearby recurrent breakpoints into “stable boundary zones.”
  - Build events only from zones that persist over enough penalties.

  Pros:

  - Much less brittle than a single penalty.
  - Gives you a confidence notion for boundaries.
  - Often separates real structure from one-off penalty artifacts.
  - Keeps the current PELT-based architecture mostly intact.

  Cons:

  - More compute.
  - Still boundary-first, so it does not fully solve the “meaningful comparison interval” problem.
  - Stable absence of a boundary can still hide a real event on short scales.
  - Needs decisions about penalty grid, tolerance radius, and stability threshold.

  Best when:

  - You like PELT’s behavior overall but do not trust any one penalty.
  - You want a diagnostic bridge before replacing the method.

  3. Episode detection from peaks and hysteresis

  Treat the score timeline like an anomaly signal. Seed events from strong local peaks or runs above threshold, then expand left/right until the score drops below a lower floor. This is the
  most direct fix for your observed problems.

  How it works:

  - Compute a robust local baseline for the score series, such as rolling median plus MAD.
  - Seed at peaks, local maxima, or high-area excursions.
  - Expand each seed while score stays above an expansion floor.
  - Allow short dips to be bridged when they are brief relative to scale.
  - Merge neighboring episodes when semantic signatures agree.

  Pros:

  - Matches the actual semantics of “event” better than segmentation.
  - Naturally handles spike-plus-tail shapes.
  - Does not require PELT to split long low regions before a short burst can be found.
  - Easy to make scale-aware.

  Cons:

  - Threshold choice matters.
  - Can over-fragment noisy scales if the seed rule is too sensitive.
  - Needs careful handling for overlapping seeds and nested episodes.
  - Less elegant statistically than a global change-point objective.

  Best when:

  - The main failures are missed bursts, brief dips splitting one event, and bad baselines.
  - You want event detection, not just regime partitioning.

  4. Decouple event detection from baseline selection

  This is the design change I would prioritize even if you keep PELT. Detect an event interval first, then choose the comparison baseline independently. The current code still derives event
  rows from adjacent segments in src/tracecc/segments.py:662, even with normalization patches.

  How it works:

  - Step 1: detect event candidate interval by any method.
  - Step 2: search backward for a baseline interval that satisfies:
      - sufficient support,
      - sufficient duration,
      - proximity to the event,
      - no overlap with prior event/alarm regions,
      - optionally semantic calmness.
  - Step 3: score event against that selected baseline.

  Pros:

  - Directly fixes decade-long baseline overreach.
  - Lets you guarantee enough baseline support on sparse scales.
  - Makes event scoring more meaningful and comparable across scales.
  - Compatible with PELT, peak-based, or graph-based event detection.

  Cons:

  - More moving parts.
  - Baseline policy becomes explicit and must be defended.
  - Different baseline choices can change rankings noticeably.
  - Requires stronger tests because this affects report semantics.

  Best when:

  - The quality problem is mostly “the event exists, but the comparison period is wrong.”
  - You want to keep the rest of the resolver mostly recognizable.

  5. Use PELT only as supporting evidence in a hybrid resolver

  This is the architecture I think is strongest. Keep PELT, but stop letting it define the report periods by itself.

  How it works:

  - Generate candidate events from peak/episode logic.
  - Use PELT boundaries as hints:
      - snap an event edge to a nearby stable breakpoint,
      - increase confidence if event onset aligns with a breakpoint,
      - refuse weak events with no supporting structure.
  - Select baseline independently afterward.

  Pros:

  - Keeps the useful part of PELT.
  - Avoids overcommitting to its failures.
  - More robust across scales than pure segmentation.
  - Easier to reason about than a fully change-point-driven report layer.

  Cons:

  - More engineering complexity than either pure PELT or pure peak detection.
  - You need a clear conflict policy when score episodes and PELT disagree.
  - More components means more tuning surface.

  Best when:

  - You want a production-quality middle ground.
  - You already invested in PELT features and want to retain them.

  6. Graph-based event extraction over overlapping windows

  This is the most out-of-the-box option and fits your multiscale setup well. Your raw objects are windows, not atomic time points. Represent windows as nodes and connect them when they are
  related in time, overlap, scale, and semantics.

  How it works:

  - Node = a high-drift window.
  - Edge weight combines overlap ratio, temporal gap, scale compatibility, score similarity, and semantic similarity.
  - Extract connected components or run community detection.
  - Convert each component into one event interval.
  - Choose a baseline independently.

  Pros:

  - Native fit for multiscale overlapping windows.
  - Does not force everything into a single 1D partition.
  - Can naturally merge a spike and its tail across a short dip.
  - Can preserve evidence from multiple scales instead of making one scale “win.”

  Cons:

  - More novel, so harder to debug and explain.
  - More hyperparameters in the edge function.
  - Event boundaries become induced by component geometry, which can be messy.
  - Likely more implementation and testing effort than the other options.

  Best when:

  - You want the resolver to use the fact that windows overlap heavily across scales.
  - You are willing to invest in a more original method for better structure.

  7. Prototype-space segmentation instead of score-space segmentation

  Segment directly on semantic prototype summaries rather than on derived drift scores. The repo already has a prototype-segment path in src/tracecc/sketch.py:632, which is conceptually
  closer to semantic regime changes.

  Pros:

  - Better aligned with semantic change than scalar score partitioning.
  - Less vulnerable to quirks in weighted score shape.
  - Can detect a semantic shift even when score amplitude is modest.

  Cons:

  - More sensitive to sampling sparsity and vector noise.
  - Boundaries may reflect subtle embedding drift that is not report-worthy.
  - Harder to explain than score peaks.
  - Still a segmentation-first method unless paired with independent baseline selection.

  Best when:

  - Your main concern is true semantic regime change, not just salience in the score curve.
  - You trust the prototype summaries.

  8. Alternative change-point methods: fused lasso, trend filtering, Bayesian blocks

  Replace PELT with another segmentation family.

  Pros:

  - Some methods are better for piecewise-linear drift or sparse abrupt changes.
  - Trend filtering can model slow drift more naturally than piecewise-constant PELT.
  - Bayesian blocks can adaptively place intervals under uneven signal density.

  Cons:

  - This is still mostly a segmentation framing.
  - You will pay migration cost without necessarily fixing the baseline problem.
  - Harder to compare with existing behavior.
  - More theoretical upside than guaranteed practical win here.

  Best when:

  - You have evidence that PELT’s objective is specifically the wrong segmentation objective.
  - You are prepared to re-evaluate the full resolver, not just patch it.

  My Ranking

  For this codebase and your failure cases, I would rank them:

  1. Decouple event detection from baseline selection
  2. Hybrid resolver: peak/episode detection + PELT as evidence
  3. Episode detection from peaks and hysteresis
  4. Penalty sweep / stability selection
  5. Graph-based event extraction
  6. Harder PELT tuning
  7. Prototype-space segmentation
  8. Alternative change-point families

  If you want the shortest path to materially better behavior, build a new multiscale-episodes resolver with:

  - peak seeding,
  - hysteresis expansion,
  - scale-aware dip bridging,
  - independent baseline selection,
  - optional PELT support score.

  That is the option most likely to fix all three concrete issues without turning segments.py into an endless penalty-tuning exercise.
