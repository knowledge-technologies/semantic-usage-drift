# Reports

[Semantic Usage Drift](../README.md)

Open the HTML file named by `report.out` in your browser. The charts work offline. Keep the adjacent Parquet file and database if you plan to [export occurrences](#exporting-occurrences).

## Filters

Concepts are detected from text rules only. Metadata such as newspaper,
publisher, or language can be selected at report time with filters, for
example `filters = ["$.media_name=Daily News,Weekly Review"]` or
`--filter '$.media_name=Daily News,Weekly Review'`. Several values within
one filter are OR-ed; separate filters are AND-ed. A native JSON array matches
when one element equals a requested value. Changing report filters never changes
the embedded representative or its vector.

## Comparisons

A comparison sets metadata values against each other on the same clusters, for
example `comparison = "$.periodical=Slovenec (1873),Slovenski narod"` or
`--comparison '$.periodical=Slovenec (1873),Slovenski narod'`. Each usage chart
then draws the usage's share within each listed value and within all other
documents ("All others"), and the usage mix can show one group at a time. A
near-duplicate group belongs to the value of its axis source. Unlike a filtered
report, which clusters only the filtered documents, a comparison keeps the
clusters, and so the usage labels, of the full report. Comparisons need a date
axis or corpus order; on a category axis, the categories already compare.

## Resampling

Occurrences of one document often share a usage, and in a corpus of paragraphs
so do the paragraphs of one issue. `resample_by` (`--resample-by`) names the
metadata field of the independent unit, for example `"$.issue_id"`; every
permutation test and bootstrap interval resamples whole units, so that
repeated evidence from one issue is not counted as independent. Without it the
unit is the document. Share intervals are the wider of the bootstrap interval
and a binomial (Wilson) interval, so that a bin with a single unit does not
look certain.

## Change points

On a date axis or in corpus order, each concept also gets change points:
periods within which its usage mix is stable, the breakpoints that start them,
episodes and event bins. An episode is a change that returns, as in the
"epidemic" change-point model (Levin and Kline 1985): a run of at least three
bins unlike the equally long stretches just before and after it, which are
closer to each other than to the run, and which no single bin of the run
carries alone; up to three per series, by the same tests as a breakpoint,
calibrated on the same search. An event bin is the one-bin case, against the
two bins on each side. Both are left out of the periods, so that breakpoints
mark lasting changes. A
breakpoint must pass a permutation test of the bins between units and shift
at least 15% of the usage at its lower bootstrap bound, since the observed
shift between small samples is inflated by noise; periods span at least three
bins; bootstrap resamples of units give each breakpoint its support and range. The
breakpoints are drawn as dashed lines, episodes as shaded bands and the event
bins as markers. Change
points work best on fine bins (`1Y` for sPeriodika), since they choose the
periods themselves. Each usage also gets its own change points, by the same
method on its share against the rest of the concept, so that a change in a small
usage is found even when little of the mix shifts: a usage's breakpoint must
change its share by Cohen's h of at least 0.2 at its lower bootstrap bound, and
all usages of a concept share one permutation threshold. Each usage's chart marks
its own change points.

## Frequency and word mix

Usages describe how a fixed set of words is used; two more charts above them show
what changes around it. The frequency chart gives the concept's observations per
million words of the documents in each bin, estimated from the sample, with a
bootstrap and Poisson interval. Its change points use the same method on
occurrences against the rest of the bin's words: a breakpoint must change the
rate by a factor of at least 1.5 at its lower bootstrap bound. Words are counted
in the scanned text, once per exact-duplicate document; near-duplicate documents
count separately, while a concept counts each near-duplicate group once, so
heavily reprinted text lowers the rate. The word mix labels each occurrence with
the allow rule that admits its form (`bed{a,e,i,o,ah,ami,am}`, `revščin*`) and
charts the rules like usages, with change points for the mix and each word, so
that one word replacing another within a concept shows even where the usages
stay put. A concept admitted by one rule has no word mix.

## Context drift

Usages are discrete; a meaning can also drift within them. The context-drift
section finds, from the data alone, the directions along which a concept's
contexts change: the occurrences' vectors, with each word and spelling rule centered, are
averaged over eight spans of about equal counts, and the principal axes of the
variation between those averages are kept while their variance and spread
pass a permutation test that moves whole units between spans (at most two).
Each axis has a Blue (-) and an
Orange (+) side, oriented so that later spans lie toward Orange (the names stay
the same whatever the axis's shape over time). It is charted as stacked
bars, each bin's occurrences on the orange and the blue side of the median,
with change points, and described
by the context words most typical of each end (log-odds z-scores; at most
eight, each with up to three words often right next to it, as in "glas
(svobode/naroda)", since a few short phrases say more than a long list of single
words) and by six passages from different documents. For a concept of several
words, each end lists its concept words with their shares there and overall,
each followed by the context words it carries two thirds of the contexts of;
the rest come last, as coming with several concept words. Both come from the occurrences farthest toward an end relative to
their own bin, so that spelling, OCR and the periodicals of a period do not
describe the axis. A chart below the usage mix follows the span averages of
all occurrences and of each usage on the axes (Axis 1 across and Axis 2 up, or
the spans across with one axis): usages moving together mean the whole concept
drifts, one moving alone a change within that usage, and the grey path moving
while the usages stay put a change in their mix. The axes hardly depend on the
number of spans: Axis 1 found with 4, 8 or 16 spans, or from a cubic in the
year, agrees with the one from 8 (cosine 0.97 or more for the sPeriodika
poverty concepts, 0.88 for the smallest). The overview's "Context drift" column gives the first axis's
spread (span averages in standard deviations) with its noise level, comparable
across concepts. A drift common to all concepts can be a change of the corpus
rather than of the concept.

## Exporting occurrences

Each report writes `<page>.assignments.parquet` next to its page: every sampled
occurrence's concept, usage, concept word and position on each drift axis,
which the database cannot reconstruct, with the report's settings, rule-file hashes and a digest of the
occurrences' spans in its metadata. Exports join it with the database, so bins,
metadata and passages come out as the report had them; an export refuses rules
or a database that changed since the report.

```bash
tracecc serve reports/speriodika/poverty.html   # then open the printed address
tracecc export selection.json --out charity.csv
```

In a report, the "Export occurrences" button above each usage mix opens a dialog
with everything selected: that concept, or all concepts, over all bins. A drag
across the mix opens it on that range of bins. The dialog narrows the sampled
occurrences to a range of bins, usages and concept words (for one concept) and
values of the shown metadata fields, and picks CSV,
JSON (with the selection and the report's settings), JSON Lines or Parquet.
Served by `tracecc serve` (on 127.0.0.1 only), the page downloads the export
directly; opened as a file, it saves the selection for `tracecc export`:

```json
{"assignments": "poverty.assignments.parquet", "concepts": ["charity"],
 "bins": ["1900", "1910"], "usages": ["U1", "U3"], "words": ["revež"],
 "fields": {"$.periodical": ["Slovenec (1873)"]}, "columns": ["$.periodical"],
 "context_words": 30, "format": "csv"}
```

Every key but `assignments` is optional; `exclude_words` leaves words out
instead. Rows hold the concept, usage, word, bin, axis value, the position on each
drift axis (`drift_axis_1`, `drift_axis_2`: standard deviations from the
concept's mean, "+" towards the later contexts, empty where the concept has no
such axis), document and occurrence IDs, the `columns` fields, and the passage as `left`, `match` and
`right`. Only sampled occurrences have a usage, so an export is of the sample.
