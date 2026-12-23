# Target rules

[Semantic Usage Drift](../README.md)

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

## Word forms and wildcards

Braces let you list several forms of a word on one line. They expand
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

## Context and word labels

A rule can require a nearby word with `context=`. It then applies only to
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

## How rules are applied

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

## What changes require reindexing?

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

## Python API

Use the shared indexing function to deduplicate documents and store the rules.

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
`index_mwe_occurrences` use the shared workflow. Importing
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
