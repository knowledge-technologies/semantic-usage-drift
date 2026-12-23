# TRACE contextual-sense analysis

TRACE is a research pipeline for examining how the contextual senses of selected
terms vary over time. The maintained workflow is multilingual and occurrence
oriented:

1. clean source documents;
2. ingest documents with their raw metadata into DuckDB;
3. resolve ordered target rules into exact source-text occurrences;
4. embed each target span in context;
5. optionally suppress near-duplicate occurrence embeddings; and
6. cluster occurrences and render an HTML sense report over a date or corpus-order axis.

The older social-services, PELT segmentation, prototype-sketch, AUC, and heatmap
workflow has been removed.

## Python architecture

The maintained Python code is organized around this data flow:

```text
CSV/Parquet documents
  -> OCR and Unicode cleanup
  -> DuckDB document storage
  -> target-rule occurrence indexing
  -> OCR-aware occurrence deduplication
  -> contextual target-span embeddings of canonical occurrences
  -> Leiden sense clustering and temporal-change reports
```

The core package lives under `src/tracecc`:

- `clean.py` and `text.py` normalize scraped text and remove likely OCR artifacts
  while preserving the source offsets needed to locate target spans.
- `db.py` and `ingest.py` manage the DuckDB schema and CSV, Parquet and JSON
  ingestion. The database stores document titles and bodies separately, concept-free
  occurrence spans with body-relative offsets, context-deny matches, occurrence
  embeddings, pipeline state and a record of each import. Concepts are not stored;
  they are resolved from rules when needed. Every source column except the ID and
  text is kept as JSON metadata under its original name (CSV values as written, Parquet
  and JSON values with their types) unless `--metadata-cols` selects columns.
  Re-ingesting a changed body or title drops that document's spans and vectors so
  it is rescanned; metadata changes, dates included, keep everything.
- Ingestion runs in DuckDB. Corpus adapters are generators of staged batches;
  `ingest_batches` validates and upserts each batch and advances the import's
  checkpoint in one transaction. An interrupted import resumes from its last
  committed batch when rerun with files of the same content (paths may change) and
  settings, and is refused for other inputs until restarted; a restart discards
  the unfinished import record but keeps the documents it wrote. Replaying a
  complete import of byte-identical files does nothing. Source
  document IDs are required and must be unique across an import; later imports
  may update them. Indexing, embedding and reports warn while the latest import
  is incomplete.
- `rules.py` parses target rules. `occurrences.py` indexes every span that any
  allow pattern matches, once and without a concept, plus the matches of context
  denies; it tracks changes per pattern. `resolution.py` resolves concepts from
  rules at report time. `matcher.py` resolves a single document directly with the
  same rule semantics. `indexing.py` is the shared indexing workflow and
  `target_rules.py` re-exports the public API for existing callers. `lexical.py`
  provides optional language lemmatization. Only article bodies create
  occurrences. Nothing is deleted: documents with the same title and body form
  an exact-duplicate group (`documents.exact_duplicate_id`, the earliest member
  by position), only its representative is scanned, and resolution expands its
  occurrences to every member, whose metadata decides categories and dates.
- `embeddings.py` tokenizes each complete article body once, then derives
  overlapping windows of at most 128 model tokens with an approximately 64-token
  stride adjusted to whitespace-word boundaries. Windows without a target are
  discarded. Each occurrence uses the retained window that puts its target closest
  to the model-input center, and every selected window is encoded only once even
  when it contains several targets. To give boundary targets useful
  context, up to 32 title tokens are prepended to the opening boundary window
  and appended to the final partial body window; titles remain context only. The
  final-layer subtokens overlapping each target are averaged and L2-normalized.
- `occurrence_pipeline.py` coordinates embedding batches, including multi-GPU
  workers and staging-table validation before atomically publishing vectors. It
  embeds only concept representatives that do not have a vector yet.
  Occurrence indexing orchestration lives in `indexing.py`.
- `dedup.py` groups occurrences whose surrounding text is a near duplicate,
  whatever word they match, using a temporary MinHash sidecar verified with
  RapidFuzz. A group is identified by its oldest member.
- Reports call the clusters usages: ways a concept is used, found from the
  contexts of all its words with each word's and each spelling rule's average removed, so they are
  not dictionary senses of single words. The code still calls them senses.
- The `inventory` package builds sense inventories over the report's bins: `loading`
  queries vectors and contexts, `clustering`, `communities`, `scoring`,
  `mix`, `frequency` and `drift` hold the steps below, `rendering` writes the HTML, `model` holds the
  shared data classes and constants, and `binned` assembles a concept's
  inventory. Leiden is igraph's CPM implementation. Each report is one
  self-contained HTML file with an overview tab (settings, the ranked concepts
  and the rules for all concepts) and one tab per concept, linked as
  `report.html#concept`. The overview also explains how each chart and list is
  found ("How to read this report", `report_methods`); the concept tabs keep a
  one-line caption per chart with a "How?" link there. A concept's tab opens with its rules as written in the
  rules file, each with the comment above it and, for allow rules, the sampled
  occurrences it admits (`report_rules`); rules stored at indexing time have no
  comments. A row of usage checkboxes per concept shows or hides
  a usage in the charts, passages and usage list. The report embeds the chart
  data and draws every chart in the browser with d3 (vendored in
  `src/tracecc/report_assets` with `report.js`, ISC licence, inlined so reports
  work offline); the usage-mix chart rescales the shares to the usages shown.
  It prepares framing vectors by removing each concept word's average and then
  each rule's within its word (in part for small groups) and applying partial
  PCA whitening, constructs an unweighted reciprocal nearest-neighbor graph, and
  runs Leiden with a CPM resolution of 0.4 times the graph's edge density
  (`report.resolution`), so that the resolution means the same for every sample
  size and k. `scripts/cluster_sensitivity.py --relative` measures how the
  usages, their reproducibility across seeds and the change points respond to
  it; 0.4 is the highest value at which every concept of the poverty and
  global-warming runs kept at least 82% of its occurrences in usages that recur
  across seeds. It stabilizes Leiden with edge consensus:
  edges are reweighted by the squared fraction of initial runs that place their
  endpoints together, followed by a multi-run medoid partition. Independent,
  fully converged Leiden seeds run in parallel worker processes. It then computes
  Leiden microcommunity centroids and merges them by exact cosine average-linkage,
  stopping before a merge would combine two
  supported Leiden cores. Remaining fragments attach to the closest supported
  group by average centroid distance, and
  deterministic ordering makes the result independent of Leiden's numeric labels.
  It then selects representative contexts and measures how strongly the resulting
  usage distribution depends on the report's bins (calendar or corpus-order). Ranking
  uses a reliability-gated, permutation-corrected normalized mutual-information
  score, with additional emergence and early-versus-late diagnostics. Change-type
  labels require a diagnostic at least two null standard deviations above its
  mean. If null variance is zero (including `--null-permutations 0`), they instead
  require an excess greater than 0.01 and describe effect size rather than
  statistical significance.
- `axis.py` interprets corpus metadata for a report: it parses the axis
  and filters, resolves the axis field's metadata dtype (date or category), and
  gives every document passing the filters its axis value and bin (calendar
  bins of whole months or years, one bin per category, or equal-width position
  bins in corpus order when there is no axis).
- `report_data.py` holds every query reports read occurrences through. It
  prepares one observation per concept and near-duplicate group (the
  vector-bearing representative plus the member that supplies the group's bin),
  exposes all members in `report_group_members`, and stops when a
  representative has no vector instead of silently leaving it out.
- `inventory/manual.py` implements balanced baseline/current period comparisons,
  used by the Slovene demo.
- `pipeline_state.py` records stable hashes of input and model configuration so a
  run can report whether an indexing or embedding stage is current.
- `cli.py` provides the installed `tracecc` commands, the only pipeline entry
  points: `ingest`, `index`, `embed`, `sense-report` and `run`. Each command
  body is a plain function (`ingest_files`, `index_database`, `embed_database`,
  `write_sense_report`) that `run` shares. The core assumes only a
  document ID and text, plus an optional title; every other field (dates,
  categories, displayed metadata) is named by the caller.
- `runfile.py` reads and validates TOML run files and runs their steps for
  `tracecc run`.

Supporting Python programs under `scripts/` prepare datasets
(`prepare_kwmatch.py`, the high-throughput DuckDB keyword-match cleaner, and
`prepare_speriodika.py`) and provide cleaning audits and output comparisons. The
`slovene-demo/trace_word_usage_report.py` program fuzzy-matches inflected forms in
the 1997/2018 Slovene word-usage dataset, runs the same occurrence pipeline, and
writes an HTML comparison report.

## Setup

TRACE requires Python 3.12 or newer. Install the project and its dependencies with
your preferred Python environment manager. For example, in a dedicated virtual
environment:

```bash
python -m pip install -e .
```

The checked-in model directory contains configuration and tokenizer files only.
Model weights (`*.safetensors`) are intentionally excluded from Git. Place the
weights for the configured model under
`model/focus-v3-pyramid-06-08-s16-nopsl/`, or pass another local model path to
the runner.

## Run files

An analysis is described by one TOML run file under `runs/`, and one command runs
it:

```bash
tracecc run runs/kwmatch.toml --devices 0
tracecc run runs/speriodika-poverty.toml --machine machines/single-gpu.toml
```

The repository layout separates what is tracked from what is not:

- `rules/`: target rule files (tracked), such as `rules/kwmatch.txt` and
  `rules/poverty_sl.txt`;
- `runs/`: run files (tracked), one per analysis;
- `machines/`: machine files (tracked) with per-machine speed settings, such as
  `machines/single-gpu.toml`;
- `data/`: corpora, prepared files and DuckDB databases (not synced, mostly
  untracked);
- `scripts/`: dataset preparation scripts, such as `scripts/prepare_kwmatch.py`
  and `scripts/prepare_speriodika.py`.

A run file:

```toml
database = "data/speriodika.duckdb"

[dataset]
prepare  = ["python", "scripts/prepare_speriodika.py",
            "--input", "data/speriodika-fixed.xml", "--output", "{file}"]
file     = "data/speriodika.parquet"
id_col   = "id"
text_col = "text"

[index]
rules = "rules/poverty_sl.txt"

[embed]
model = "model/focus-v3-pyramid-06-08-s16-nopsl"
dtype = "bfloat16"
context_radius = 64

[report]
out   = "reports/speriodika/poverty.html"
axis  = "$.date:date"
bins  = "1Y"
show_fields = ["$.periodical"]
filters     = []
comparison  = "$.periodical=Slovenec (1873),Slovenski narod"
resample_by = "$.issue_id"
title = "sPeriodika poverty"
```

| Key | Default | Meaning |
| --- | --- | --- |
| `database` | required | DuckDB database |
| `dataset.file` | required | the ingested file (Parquet, CSV or JSON lines) |
| `dataset.prepare` | none | command (argv list, no shell) that writes `file`; `{file}` is replaced with `dataset.file` |
| `dataset.id_col`, `text_col`, `title_col` | `document_id`, `text`, none | as `tracecc ingest --id-col/--text-col/--title-col` |
| `index.rules` | required | target rule file |
| `embed.model`, `dtype`, `context_radius` | CLI defaults | as `tracecc embed --model/--embedding-dtype/--context-radius` |
| `report.out` | required | report HTML path |
| `report.axis`, `bins`, `comparison`, `resample_by`, `concept`, `title`, `seed` | CLI defaults | as the `tracecc sense-report` options |
| `report.show_fields`, `filters`, `categories` | empty | lists; one `--show-field`/`--filter` per element, categories in display order |
| `report.max_sample`, `context_words`, `null_permutations` | 50000, 10, 100 | as the `tracecc sense-report` options |
| `report.change_permutations`, `bootstrap_resamples` | 1000, 500 | permutations of each change-point and drift test, and bootstrap resamples of the intervals and support, as `--change-permutations/--bootstrap-resamples`; fewer run faster, but verdicts near the threshold then depend on the seed |
| `report.seeds` | 1 | runs with different seeds (`seed`, `seed + 100`, ...), as `--seeds`; with more than one, each usage and change says in how many runs it recurs (robust in all, likely in at least 80%, borderline in two or more), and changes most runs find but the first does not are listed |
| `report.agreement` | all four | what the runs with other seeds compare, as `--agreement`: any of `"usages"`, `"words"`, `"frequency"`, `"drift"`; the other runs compute only these, and without usages they skip the clustering, the slowest part. A drift axis recurs where another run has one within an absolute cosine of 0.8 |
| `report.resolution` | 0.4 | Leiden CPM resolution as a multiple of the kNN graph's edge density, as `--resolution`; higher splits concepts into more usages |

The file is validated before anything runs: unknown keys (typos) and values of the
wrong type are errors naming the key. Relative paths are relative to the current
working directory (the repository root), not to the run file.

`tracecc run` runs five steps and stops with a non-zero status at the first
failure:

1. **prepare**: only when `dataset.prepare` is given and neither `dataset.file`
   nor `database` exists; the command must then write `dataset.file`;
2. **ingest** `dataset.file`, a no-op when it is unchanged. When the file is
   missing but the database exists, ingest is skipped: this is the case of a
   database copied to the GPU server without the raw data. When both are missing
   and there is no `prepare`, the run stops;
3. **index** with `index.rules`, scanning only new documents or patterns;
4. **embed**, encoding only missing vectors;
5. **report**, always written, resolving concepts with this run's rules.

Settings that change only speed, never results, belong to the machine, not the
run file. Put them in a machine file and pass it with `--machine`, for example
`machines/single-gpu.toml` for the GPU server:

```toml
devices = "0"         # embedding devices, as tracecc embed --embedding-devices
batch_size = 2048     # embedding batch size (default 16; GPUs want much more)
index_workers = 8     # indexing workers (default 1)
duckdb_threads = 32   # DuckDB threads while embedding (default: DuckDB's own)
```

Unknown keys and wrong types are errors, as in run files. The flags
`--devices`, `--index-workers` and `--batch-size` override the machine file (or
the defaults without one), and `--progress/--no-progress` toggles progress bars.

Indexing defaults to one worker and runs in the main process. This avoids sending
every document body to a process pool. If indexing is still a bottleneck, compare
two to four workers on your corpus before increasing `--index-workers` further.

The keyword-match preparation (`scripts/prepare_kwmatch.py`) reads the
`data/ml-kw-match-*.csv` shards, drops rows whose published and created dates are
more than six months apart and adds `canonical_date` (published, else created),
which `runs/kwmatch.toml` uses as its axis.

Concepts are detected from text rules only. Metadata such as newspaper,
publisher, or language can be selected at report time with filters, for
example `filters = ["$.media_name=Daily News,Weekly Review"]` or
`--filter '$.media_name=Daily News,Weekly Review'`. Several values within
one filter are OR-ed; separate filters are AND-ed. A native JSON array matches
when one element equals a requested value. Changing report filters never changes
the embedded representative or its vector.

Occurrences of one document often share a usage, and in a corpus of paragraphs
so do the paragraphs of one issue. `resample_by` (`--resample-by`) names the
metadata field of the independent unit, for example `"$.issue_id"`; every
permutation test and bootstrap interval resamples whole units, so that
repeated evidence from one issue is not counted as independent. Without it the
unit is the document. Share intervals are the wider of the bootstrap interval
and a binomial (Wilson) interval, so that a bin with a single unit does not
look certain.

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

A comparison sets metadata values against each other on the same clusters, for
example `comparison = "$.periodical=Slovenec (1873),Slovenski narod"` or
`--comparison '$.periodical=Slovenec (1873),Slovenski narod'`. Each usage chart
then draws the usage's share within each listed value and within all other
documents ("All others"), and the usage mix can show one group at a time. A
near-duplicate group belongs to the value of its axis source. Unlike a filtered
report, which clusters only the filtered documents, a comparison keeps the
clusters, and so the usage labels, of the full report. Comparisons need a date
axis or corpus order; on a category axis, the categories already compare.

`tracecc run` calls the same code as the individual commands, which can also be
run directly:

```bash
tracecc ingest data/kwmatch.parquet --db data/kwmatch.duckdb \
  --id-col uuid --title-col title --text-col body
tracecc index --db data/kwmatch.duckdb --targets rules/kwmatch.txt
tracecc embed --db data/kwmatch.duckdb --model model/focus-v3-pyramid-06-08-s16-nopsl \
  --embedding-devices 0,1
tracecc sense-report --db data/kwmatch.duckdb --out report.html \
  --targets rules/kwmatch.txt --axis '$.canonical_date:date' \
  --show-field '$.media_name' --show-field '$.language'
```

Ordinary runs preserve the database and reconcile changes. An import is
resumable; after an interruption, rerun with the same inputs to continue, or pass
`--restart` to `tracecc ingest` to discard it and import other inputs. Delete the
database file only when you explicitly want to reconstruct it completely.
Embedding runs reuse existing vectors when the model and context-window settings
are unchanged, and encode only missing or incompatible canonical occurrences.
Changing the GPU list or switching between one and multiple GPUs preserves cached
vectors, including caches written before device selection was excluded.
Changing the embedding settings rebuilds all vectors. Use `--rebuild-embeddings` to
refresh everything explicitly, for example after replacing model weights at the
same path. Updates are prepared and
validated in a staging table before they are published atomically. The first run
with the new matcher/cache state performs a rebuild to establish those states.

## Target rules

Rules are evaluated in order; the last matching rule wins. A file commonly starts
with `-*` to deny everything and then opts selected forms in:

```text
-*
+USA:concept=united_states,case=sensitive
+United States:concept=united_states
+val:concept=wave,match=lemma
-New Wave:concept=wave
-Nikola Tesla:concept=tesla,scope=document
```

Each rule has the form
`<+|-><target>[:concept=<id>,match=<surface|lemma>,case=<insensitive|sensitive>,scope=<span|document>]`.
Rules can include files of plain targets, as in `+@stopwords.txt:match=lemma`;
see the comments and multilingual examples in `rules/kwmatch.txt`. A line
`@other_rules.txt` includes a whole rules file in place, so a file can extend
another: `rules/poverty_emma.txt` adds modern concepts to `rules/poverty_sl.txt`.

Ending lists in braces list several forms of a word on one line. They expand
when the file is loaded into one literal rule per form, in place and with the
line's options:

```text
+tesl{a,e,i,o,u,om}:concept=tesla
+SAD{,-u,-a,-om}:concept=zda,case=sensitive
```

An empty option stands for the bare stem, so `SAD{,-u}` expands to `SAD` and
`SAD-u`. Several lists on one line expand to every combination; a line that
expands to more than 100 targets warns, and more than 10,000 is an error.
Converting explicit forms to ending lists does not change rule hashes, so it does
not trigger re-indexing or re-embedding.

Wildcards match within words: `*` matches zero or more letters or digits and `?`
exactly one. Neither crosses a space or a hyphen, and they may appear in any word
of a phrase:

```text
+tesl*:concept=tesla                          # Tesla, Tesle, Teslom, teslametri, ...
-teslin*:concept=tesla                        # but not the possessive adjective
+nikol? tesl?:concept=nikola_tesla            # Nikola Tesla, Nikole Tesle, ...
```

A word consisting only of `*` matches at least one character, so `+*:concept=x`
matches every whole word that is not joined to another by a hyphen, like any
single-word rule. Wildcard rules keep
the last-matching-rule-wins order, so forms can be layered as above. A target that
starts with a wildcard (`*esla`) works but warns: it cannot skip ahead to candidate
letters, and in a benchmark one such rule added about 70% to matching time.
Character classes `[...]` are not supported and are rejected instead of being
matched as literal text. Prefix `\` to match `\ { } , ? [ ] *` literally, for
example `+what\?`. In open-vocabulary rules such as `+*:match=lemma`, and in
concept-less denies, wildcards are matched against whole tokens.

A rule can require a nearby word with `context=`: it then applies only to
matches with one of its context words within `window` words (default 5) on
either side, outside the match itself and in the same sentence:

```text
+socialn*:concept=social_assistance,context=denar*|pomoč*,window=3
-bed{o,e}:concept=poverty_condition,context=da|ko|če,window=1
```

Alternatives are separated by `|`; each is a single word with the same
wildcards, case and match mode as the rule. Allows and denies both take a
context, and the rule keeps its place in the last-matching-rule-wins order:
where its context is absent, the earlier rules decide. A context needs
`concept=` and is not supported with `scope=document`. The window stops at a
line break or a clear sentence end: `.`, `!` or `?` followed by whitespace and
an uppercase letter, except a dot after a digit or a lowercase word of at most
three letters ("5. maja", "dr. Novak"). Commas, semicolons and colons do not
stop it.

`word=` names the word an allow rule counts as in the report's word mix; by
default each rule counts as its own target as written. Rules with the same
`word=` count together, so spelling variants do not look like one word replacing
another:

```text
+revščin*:concept=poverty_condition,word=revščina
+revšin*:concept=poverty_condition,word=revščina
```

It changes only the report's labels: the matches and the stored rules stay the
same, so changing it needs no reindexing.

Nested variants of the same concept count as one occurrence: `United States of
America` takes precedence over `United States` inside that phrase. Standalone
shorter variants and overlapping matches for different concepts are retained.

### How rules are applied

Indexing does not know about concepts. It stores every span that any allow
pattern matches, including spans a deny rule currently excludes, and the spans
matched by context denies. Concepts are resolved later, from the rules:

- Word-form rules are single words, wildcards, multi-word allows and denies
  without a concept. They are applied top to bottom to each distinct matched
  form, and the last matching rule wins.
- Context rules are concept-scoped multi-word denies such as
  `-NOVI SAD:concept=zda` and document denies such as
  `-Nikola Tesla:concept=tesla,scope=document`. They always exclude, wherever they
  appear in the file.
- Word-form rules with `context=` are evaluated in order with the others, but per
  occurrence: only for the forms they match, and only where their context word
  is near. Indexing stores the context words' matches like those of context rules.

Each concept counts a group of near-duplicate occurrences once. Its
representative is the earliest member the concept includes, so a concept whose
rules exclude a reprint's oldest copy is represented by the next copy it does
include. Only representatives are embedded.

What a change costs:

| Change | Rescanning | Embedding |
|---|---|---|
| Rename, merge or re-layer concepts, edit denies | none | new representatives only, usually none |
| Change a rule's `window` | none | new representatives only |
| Add or change a rule's `word` | none | none |
| Add a target or context pattern | that pattern only | new representatives only |
| New or changed documents | those documents | their representatives |
| Edit comments or reorder unrelated lines | none | none |
| Change the language | full rebuild | everything |

Vectors are kept when a span stops being a representative and are deleted only
with their document, or when the embedding settings change.

For the standard document-deduplication and indexing workflow, use the shared
entry point used by both multilingual pipelines:

```python
from tracecc.indexing import run_occurrence_indexing_pipeline

result = run_occurrence_indexing_pipeline(connection, rule_set)
print(result.indexed_occurrences)
```

It indexes the exact-duplicate representatives and stores the text rules.
Reports and embedding resolve concepts from text only, with the stored rules
unless given others. Metadata never qualifies a passage for a concept; use
report filters such as `--filter '$.newspaper=Daily News,Weekly Review'` to
select sources. Values within a filter are OR-ed; separate filters are AND-ed.
Old stored rules with a category restriction are rejected: rerun `tracecc index`
with the same targets, then `tracecc embed` to fill newly required vectors while
reusing compatible existing ones. The steps commit independently.
`tracecc.occurrences.index_occurrences` indexes without storing
the rules. The convenience helpers `index_word_occurrences` and
`index_mwe_occurrences`, and the Slovene demo, use the shared workflow. Importing
`tracecc.indexing` does not load the embedding models or their Torch/Transformers
dependencies.

To resolve concepts yourself:

```python
from tracecc.resolution import resolve_concepts

resolve_concepts(connection, rule_set)
connection.execute("SELECT * FROM concept_occurrences WHERE representative")
```

If the rules need a pattern that was never indexed, resolution stops and asks for
an indexing run instead of silently missing matches.

## CLI and database schema

The general CLI supports corpus preparation, schema management, report generation,
and report generation:

```bash
tracecc init-db --db trace.duckdb
tracecc clean-corpus raw.parquet cleaned.parquet --text-col body
tracecc ingest corpus.parquet --db trace.duckdb \
  --id-col document_id --text-col text
tracecc ingest part-1.csv part-2.csv --db trace.duckdb --restart
tracecc index --db trace.duckdb --targets targets.txt
tracecc embed --db trace.duckdb --model /path/to/model
tracecc sense-report --db trace.duckdb --out reports/sense_report.html \
  --axis '$.published:date'
tracecc run runs/kwmatch.toml --devices 0
```

`--title-col` names an optional title column, which is model input like the text.
Every other column is kept as metadata under its original name; dates are not
parsed at ingestion. Each new document ID gets the next ingestion position, kept
when the ID is updated. The axis is a report setting: `sense-report --axis
PATH[:dtype]` names a metadata field by its JSON path, such as `'$.published'`.
Without `--axis`, reports use corpus order (ingestion position). The field's
metadata dtype is `date` when more than half of its non-empty values parse as
dates (date-times, dates, `1923-05` or `1923`) and `category` otherwise;
`:date` or `:category` forces it. Category axes compare metadata values such as
outlets or publishers. Dates are read wall-clock, ignoring offsets. Omit
`--axis` for corpus order.

For a category axis, omit `--bins`: each distinct value is a bin. Scalar values
are compared as text; JSON arrays contribute each distinct nonempty scalar
value. Strings such as `"['zda']"` stay literal strings; prepare real JSON arrays
if you want list membership. Missing values and values with no usable scalar
category are excluded and counted. Categories follow first appearance by
position (and array order within a document). `--categories 'A,B,C'` sets the
complete display order and must list every category passing the filters exactly
once. Use `--filter` to restrict membership.

```bash
tracecc sense-report --db trace.duckdb --out reports/by_outlet.html \
  --concept poverty --axis '$.newspaper:category' \
  --filter '$.language=sl' --show-field '$.newspaper'
```

Each concept/duplicate group contributes once per category represented by its
members passing all filters. Its vector is reused across categories. Sampling
and clustering use unique groups; category totals count memberships and can
exceed the number of groups. The displayed top 10 frames are chosen by unique
groups and shared by scores, plots, and cards. Frame-card sizes, shares, and
general examples also use unique groups; reprinting does not increase frame
support. Category plots use bars; a category axis has no context drift. The association score uses NMI with permutations of
labels between whole groups, preserving overlap between categories; reliability
counts unique groups. Ranking requires at least two populated categories;
other reliability gates still apply. Manual period comparisons require a date
axis or corpus order.

`--bins` sets the analysis bins: for dates a size such as `1M`, `3M` (the
default), `6M`, `1Y` or `2Y`, counted from a fixed calendar epoch so bins never
shift with the data (`3M` are quarters, `2Y` are 2018-2019, 2020-2021, ...);
for corpus order (no `--axis`) a count of equal-width bins over the positions of
the documents passing the filters (default 20). A group falls in the earliest bin among its members, ties broken
by position. Missing or unparseable dates, and year-only dates in bins finer
than a year, are left out and listed in the report settings. Scores and plots
(sampled occurrences per bin) use these bins; reports without an
axis are labelled as corpus order and warn when that order mixes source files.
`--filter 'PATH=V1,V2'` (repeatable, equality only) keeps groups with a member
passing every filter; the embedded passage never changes.
Every ingested document is processed; drop unwanted rows when preparing the
corpus. A document whose text or title changes loses its spans, scan state and
vectors and is rescanned as new input.
Report examples show only metadata named with `--show-field` JSON paths.

`sense-report` resolves concepts with the rules stored at indexing time; pass
`--targets other_rules.txt` to try different rules without re-indexing, as long as
they need no new patterns. Other rules can make a different near-duplicate the
representative of a concept; if any representative has no vector yet, the report
stops and lists the affected concepts instead of silently leaving them out.

Near-duplicate grouping runs lazily, before concepts are resolved for embedding
or a report; indexing only scans. While scanning, each span stores its grouping
signatures: the left and right contexts (ten whitespace tokens each, target
excluded) are normalized for OCR noise (Unicode NFKC, soft-hyphen removal,
line-break dehyphenation, casefolding, and Unicode letter/number filtering), and
each side gets six 16-bit token-bigram plus six 16-bit character-fivegram
MinHashes (xxHash64 features, SplitMix64-derived rankings), stored as six 32-bit
band words, together with a hash of the normalized sides and window. Grouping
then runs three stages in the database: candidate pairs from a DuckDB self-join
on the band words (spans with identical normalized contexts are collapsed first
and linked directly; a pair is shortlisted when a two-hash band matches on both
sides, or on one side with a matching three-hash band), a RapidFuzz check of
every candidate pair at 80% similarity over the normalized context window with
the matched word included (batched and multithreaded, reading text only for
candidate spans), and connected components (SciPy) over the verified pairs. A
group is everything linked directly or through other spans, so membership does
not depend on ingestion order; its `near_duplicate_id` is its earliest span by
position, offsets and occurrence ID. Grouping ignores the matched word for
candidates, so OCR or inflection variants of a reprinted passage share a group.
Only pairs involving ungrouped spans are generated, with existing groups acting
as single nodes, so new spans join or merge groups without a full regroup; when
spans are forgotten, the remaining members of their groups are recomputed. The
largest group sizes are reported, with a warning above 10,000 spans. The recipe
is versioned: when it changes, signatures are recomputed and spans regrouped
without rescanning documents or deleting vectors. A read-only connection that
would need to group stops with a message instead of using stale groups.

The project is pre-release and does not maintain schema compatibility. Rebuild an
older database when the schema changes; unrelated durable tables are not dropped.

### Exporting occurrences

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

## Slovene 1997/2018 demo

The tracked demo uses RapidFuzz to resolve inflected forms, then runs the same
occurrence embedding and sense-comparison path. Each sentence is dated only by
its year (`source_year`), so the comparison orders by `$.source_year:date` with
`1Y` bins:

```bash
python slovene-demo/trace_word_usage_report.py --local-files-only
```

Use `--prepare-only` to generate the resolved corpus, target rules, and matching
audit without loading a model.

## Containers and remote runs

### Docker Compose on one NVIDIA GPU

Run these commands from the TRACE repository root **on the GPU server**.
The server needs Docker with Compose, the NVIDIA Container Toolkit configured
for Docker, and a driver compatible with the CUDA 13.0 runtime in `uv.lock`.
TRACE runs one analysis per container and exits when the report is ready.

1. Put the model weights in the directory described under [Setup](#setup).
   Put the corpus, prepared file or existing DuckDB database in `data/` as
   specified by the run file. For the social services example below, use
   `data/social-services.parquet` or `data/social-services.duckdb`. Its raw
   EMMA source directory is outside the project and isn't mounted.
2. Create the output directories and check the configuration. For a standard
   rootful Docker daemon, set `TRACE_USER` to keep outputs owned by your account.
   With rootless Docker, omit the `export` line and use the default `0:0`.

   ```bash
   mkdir -p data reports
   export TRACE_USER="$(id -u):$(id -g)"
   docker compose config --quiet
   ```

3. When ready, build the image and check GPU access before running the analysis.

   ```bash
   docker compose build tracecc
   docker compose run --rm --entrypoint python tracecc -c \
     'import torch; print(torch.cuda.get_device_name(0))'
   docker compose run --rm tracecc run runs/social-services-poverty.toml --devices 0
   ```

Compose exposes host GPU 0 by default. To choose another, set `TRACE_GPU`
in the shell before running Compose. The single visible GPU is still device 0
inside the container. To use the GPU server's throughput settings, replace
`--devices 0` with `--machine machines/single-gpu.toml` if they suit your hardware.

For a long job that should survive an SSH disconnect, start it detached and
follow the logs. Choose a unique container name for each job and run only one
writer per database.

```bash
docker compose run -d --name trace-poverty tracecc run runs/speriodika-poverty.toml --devices 0
docker logs -f trace-poverty
docker wait trace-poverty  # prints the exit code
```

The database and reports persist in `data/` and `reports/`. Open the HTML
directly or use `docker compose run --rm tracecc export` with a selection
file and an explicit `--out` under `reports/`. The mounts preserve absolute
paths so the host and container can use the same report assignments.

The image contains Python and the locked dependencies. Compose mounts the
server's `src/` read-only and starts `python -m tracecc` from that checkout.
The model, rules, run files, machine settings and preparation scripts are also
mounted read-only. Update the checkout between jobs and start a fresh run to
use new code. Rebuild only when the Dockerfile, `pyproject.toml` or `uv.lock`
changes.

### Apptainer and remote runs

`container.def` defines the Apptainer image for every step. It holds the
dependencies at the versions pinned in `uv.lock`; the code comes from the
project directory mounted at `/work`, so synced code changes need no rebuild
(Make rebuilds the image when `pyproject.toml` or `uv.lock` changes). Upgrade
dependencies deliberately with `uv lock --upgrade`, run the tests, then commit
the lock. Run any command inside it:

```bash
apptainer build out/trace.sif container.def
apptainer run --nv --bind /path/to/TRACE:/work out/trace.sif tracecc run runs/kwmatch.toml --devices 0
```

Make has no dataset-specific rules; it only moves run files to the GPU server and
starts them there:

```bash
make remote-run RUN=runs/speriodika-poverty.toml
```

- `make remote-sync` sends the code, `rules/` and `runs/` to
  `REMOTE_HOST:REMOTE_DIR`, never `data/`, databases, corpora, models, reports or
  local state. Copy the data, database and model to the server separately; a
  copied database without its raw data file is enough for `tracecc run`.
- `make remote-run RUN=runs/x.toml` (local) syncs, then runs `make tmux-run` on
  the server over ssh.
- `make tmux-run RUN=runs/x.toml` (server) builds the container if needed and
  starts `tracecc run $(RUN) --machine $(MACHINE)` inside it, in a tmux session
  named after the run file stem (`x`), logging to `out/x.log`. It refuses to
  start when that session already exists.

Variables: `REMOTE_HOST`, `REMOTE_DIR`, `REMOTE_CUDA_VISIBLE_DEVICES` (the GPUs
visible in the container, default `0`) and `MACHINE` (the machine file, default
`machines/single-gpu.toml`; its `devices` count the GPUs left visible). `make help`
lists them.
Persistent local overrides belong in the untracked `.config.mk` file.

## Development checks

```bash
ruff check .
pytest
pyrefly check
```

Pyrefly currently covers the clean core modules listed under `[tool.pyrefly]` in
`pyproject.toml`. Expand that list module by module as the remaining DuckDB,
pandas, and Torch boundary types are tightened.

The project deliberately favors focused integrity tests over production-scale
operational machinery. In particular, tests cover re-ingestion invalidation,
target-rule reconciliation, embedding deduplication, and atomic embedding rebuild
failure.
