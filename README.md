# Two-Phase System for Large-Scale Diachronic Concept Change Analysis

## Phase 1 MVP Usage

This repository now contains a first-phase implementation scaffold in `src/tracecc`.
It supports a batch MVP pipeline:

1. ingest a CSV or Parquet corpus into DuckDB
2. load exact target terms
3. materialize target occurrences
4. embed target spans with `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2`
   through Hugging Face `AutoTokenizer`/`AutoModel`
5. build prototype sketches from the first 32 embedding dimensions
6. compare temporal windows with prototype distance and export drift reports

Corpus files must provide logical `document_id`, `text`, and `timestamp` columns.
Different column names can be passed with CLI flags. Target files must contain
`concept_id` and `term` columns.

Example:

```bash
tracecc run corpus.csv targets.csv \
  --db trace.duckdb \
  --id-col document_id \
  --text-col text \
  --timestamp-col timestamp \
  --metadata-cols source,genre \
  --method prototype \
  --vector-dim 32 \
  --precision float16 \
  --window 7D \
  --out reports
```

Individual pipeline steps are also available:

```bash
tracecc ingest corpus.csv --db trace.duckdb
tracecc targets targets.csv --db trace.duckdb
tracecc embed --db trace.duckdb
tracecc sketch --db trace.duckdb --method prototype --vector-dim 32 --precision float16
tracecc detect --db trace.duckdb --method prototype --vector-dim 32 --precision float16 --out reports
tracecc detect --db trace.duckdb --method prototype --vector-dim 32 --precision float16 \
  --window 30D --min-support 10 --window-step 10D --max-window 365D \
  --baseline expanding-previous --out reports_support10
tracecc events reports_support10/drift_scores.csv --db trace.duckdb --method prototype \
  --vector-dim 32 --precision float16 --out reports_support10/events
tracecc snippets --db trace.duckdb --periods reports_support10/events/event_scores.csv \
  --method prototype --vector-dim 32 --precision float16 --out reports_support10/snippets
tracecc heatmap reports/drift_scores.csv --output reports/drift_heatmap.png
tracecc timeline reports/drift_scores.csv socialno_delo --output reports/socialno_delo_timeline.png
```

Prototype32 sketches are the default sketch format. They store additive sums of
L2-normalized 32-D embedding prefixes, quantized before summing according to
`--precision`. DuckDB stores these sums as `FLOAT[32]`; `float16` and `bfloat16`
control the quantization applied before aggregation, not the DuckDB column type.

Dense SRP/RACE sketches remain available for comparison with `--method race`
and the RACE-specific `--rows`, `--bits`, `--mom-groups`, and `--seed` options.
Existing DuckDB files created with the older sparse `sketches` table should be
rebuilt by rerunning `sketch` and `detect`, or by rerunning the full pipeline.

Development checks:

```bash
python -m pytest
python -m ruff check .
python -m pyrefly check
```

Current phase-one simplifications:

- target matching is exact after Unicode normalization and casefolding
- target-span vectors are averaged final-layer subtokens from the selected MiniLM model
- default sketching uses L2-normalized 32-D embedding prefixes, additive prototype
  prefix sums, and cosine-distance-style comparison between period means
- document graphs, semantic borrowing, interpretive Phase 2 tools, and robustness controls
  are intentionally deferred

## 1. Overview

This system is a **two-phase framework for large-scale diachronic concept change analysis in text corpora**. Its purpose is to detect and characterize changes in how concepts are realized in discourse over time.

The system is designed around a strict division of labor:

- **Phase 1:** scalable change detection
- **Phase 2:** targeted interpretive analysis

This design reflects a practical constraint: large corpora require a fast first-pass mechanism that can screen many concepts across many time points, while richer interpretation can be deferred to a second phase applied only to flagged cases.

At a high level, the system does not treat concept change as simple lexical replacement or word-sense change alone. Instead, it models each occurrence of a target term as a **document-conditioned concept instance**: a representation of a lexical item enriched by its local discourse environment and by semantically related lexical realizations within the same document. Diachronic change is then modeled as **distributional change in these concept-instance representations across time**.

---

## 2. Scientific Objective

The scientific objective of the system is:

> to identify when a concept undergoes a significant shift in its distribution of discourse-conditioned realizations, and then to characterize the nature of that shift using more expressive downstream analysis.

This formulation is intentionally broader than standard lexical semantic change detection. It is designed to capture:

- lexical-semantic shifts
- changes in thematic context
- changes in discursive neighborhood
- changes in concept framing or conceptual alignment

Phase 1 is designed to be **high-recall, scalable, and topic-general**. Phase 2 is designed to be **lower-throughput, more interpretive, and more structurally sensitive**.

---

## 3. Temporal Units and Comparison Strategy

The corpus is treated as a sequence of temporally indexed documents or document groups. The key design choice is that **time slices do not need to be large or pre-aggregated**.

Instead, the system can operate with very fine-grained temporal units, including:

- a **single document** as a temporal unit
- a **single day** as a temporal unit
- any other narrow interval supported by the corpus density

This is appropriate because the Phase 1 comparison layer is based on **RACE sketches**, which support efficient comparison between distributions associated with different periods. Since the sketching layer is designed for fast approximate comparison, there is no strong methodological reason to force large predefined periods such as years or decades at the representation stage.

A more precise way to think about the temporal setup is:

- each document contributes concept-instance evidence at its own timestamp
- concept-instance distributions can be accumulated over arbitrary temporal windows
- comparisons can be made between:
  - document vs document
  - day vs day
  - rolling multi-day windows
  - arbitrary before/after periods
  - adaptively discovered candidate intervals

This makes the temporal layer highly flexible. Time windows can remain fine-grained in storage and only be aggregated when needed during change detection.

### Implications

This design supports:
- high temporal resolution
- adaptive period comparison
- narrow change localization
- streaming or online updates

It also avoids an unnecessary commitment to coarse temporal bins. Larger temporal windows can still be constructed later, but they are not required as the primary organizational unit.

---

## 4. High-Level Architecture

The system consists of the following major components:

1. **Diachronic corpus manager**
2. **Sense-aware lexical representation engine**
3. **Local document graph builder**
4. **Semantic graph enrichment layer**
5. **Document-conditioned concept-instance constructor**
6. **Sketch-based distribution tracking layer**
7. **Temporal change detector**
8. **Targeted interpretive analysis module**
9. **Evaluation and robustness layer**

These components are distributed across the two phases.

---

## 5. Phase 1: Scalable Concept-Change Detection

### 5.1 Goal

The goal of Phase 1 is:

> to efficiently detect whether the distribution of discourse-conditioned realizations of a concept changes across time, and to localize candidate change windows.

Phase 1 is not responsible for explaining the nature of the change. It is a **screening and localization phase**.

### 5.2 Technical Characterization

Phase 1 is a **streaming or batch-approximate distributional change detection system** operating on **graph-enriched, sense-aware concept-instance embeddings**.

Its main properties are:

- scalable across large corpora
- general across topics and domains
- compatible with approximate sketching
- weakly supervised or unsupervised
- focused on temporal localization rather than semantic explanation

The key representational object is the **document-conditioned concept instance**.

For a target lexical item in a document, the system derives a vector representation that combines:

- the target’s own sense-aware representation
- local co-occurrence structure in the document
- optionally, contextual evidence borrowed from semantically similar lexical items present in the same document

These vectors are streamed into sketch-based summaries and compared across time.

---

## 6. Phase 1 Pipeline

### 6.1 Corpus Preparation and Temporal Indexing

Each document in the corpus is associated with:

- a timestamp
- optional metadata such as source, genre, publication type, region, or author

The corpus is not required to be pre-binned into large periods. Instead, the system stores concept evidence at the finest available temporal granularity and constructs comparison periods dynamically.

Possible operational units include:

- document-level units
- daily units
- rolling windows
- arbitrary temporal partitions generated at query time

### Implementation points

- normalize timestamps
- preserve raw document-level temporal identity
- retain metadata for robustness checks
- optionally filter corrupted OCR or low-quality documents
- support streaming ingestion if needed

The purpose of this component is to preserve temporal precision while allowing flexible comparison between periods.

---

### 6.2 Sense-Aware Lexical Representation Layer

Each word occurrence is encoded using a sense-aware contextual representation derived from a retrained XL-LEXEME-like model.

In this design, a word occurrence representation is computed from the final-layer subtoken span:

- obtain final-layer token embeddings
- identify the subtoken span corresponding to the word
- average across those subtoken embeddings

This yields a **token-conditioned word vector**.

If a document-level representation for a word is needed, multiple occurrences of the same word in the document can be pooled by:

- mean pooling
- attention-weighted pooling
- occurrence subsampling plus pooling

### Implementation points

- batch inference over local text blocks
- mixed precision where appropriate
- cache per-document word representations
- maintain efficient lookup structures for repeated use during graph construction

The purpose of this component is to provide a semantically informative base representation that is more polysemy-aware than a static embedding.

---

### 6.3 Local Co-Occurrence Graph Construction

For each document, the system constructs a weighted lexical graph.

#### Nodes

Nodes correspond most naturally to **distinct words within the document**, each associated with a document-specific vector representation. This matches the design in which a word has a single representation per document, obtained by pooling across occurrences.

#### Edges

Edges are induced from **local proximity windows**, for example `±5` tokens. This avoids reliance on sentence segmentation while preserving local contextual structure at low computational cost.

An edge between words `u` and `v` is weighted using some combination of:

- co-occurrence count within local windows
- inverse token distance
- optional IDF-like distinctiveness
- optional PMI-like association strength

This yields a **document-specific proximity graph**.

### Implementation points

- use a sliding window over tokenized text
- maintain sparse adjacency structures
- remove or heavily downweight stopwords
- optionally filter to content words
- optionally cap edge counts to control document length effects

The purpose of this graph is to encode local discourse structure cheaply and at scale.

---

### 6.4 Semantic Graph Enrichment

The document graph is enriched with semantic edges connecting lexically similar words that occur in the same document.

For a target word `w`, define a sparse semantic neighborhood:

- top-`k` semantically similar words in the lexical space
- similarity above a threshold
- optionally constrained by part of speech

At runtime, only semantic neighbors that actually occur in the document are activated.

This yields a second relation layer:

- **proximity edges** encode local discourse co-occurrence
- **semantic edges** encode concept-expanding lexical affinity

### Implementation points

- precompute sparse semantic neighbor lists at vocabulary level
- retrieve neighbors by lookup, not by full pairwise similarity during inference
- keep semantic connectivity sparse
- normalize similarity scores before propagation
- optionally restrict semantic borrowing to same-POS neighbors

The purpose of this component is to move beyond purely word-local context and allow multiple lexical realizations of a concept to contribute to the representation.

---

### 6.5 Document-Conditioned Concept-Instance Construction

This is the central representational step of Phase 1.

For a target word `w` in document `d`, the system builds a **document-conditioned concept-instance embedding** by combining:

- the target’s own base vector
- its local co-occurrence context
- borrowed local contexts of semantically similar words present in the same document

A simple additive formulation is:

\[
z(w,d)=x(w,d)+\lambda_1 c(w,d)+\lambda_2 \sum_{u \in S_k(w,d)} \rho(w,u)c(u,d)
\]

where:

- `x(w,d)` is the target base vector
- `c(w,d)` is the pooled local co-occurrence context of `w` in `d`
- `S_k(w,d)` is the set of semantically similar words to `w` that also occur in `d`
- `ρ(w,u)` is a normalized semantic similarity weight
- `λ1` and `λ2` control self-context and borrowed-context contributions

A more general formulation uses **truncated personalized graph diffusion** or **Personalized PageRank** over the heterogeneous document graph.

In that view:

- the target defines a restart distribution
- mass propagates through proximity and semantic edges
- the resulting personalized diffusion weights are used to aggregate node embeddings

This produces a concept-instance vector as a diffusion-weighted embedding mixture.

### Implementation points

- start with a simple additive or truncated-diffusion baseline
- keep the target vector dominant
- normalize context vectors by occurrence counts
- cap the number of neighbors to prevent topic washout
- L2-normalize final concept-instance vectors
- treat semantic borrowing as weaker than direct local context

The purpose of this component is to transform a bare lexical occurrence or document-level lexical representation into a richer representation of how the concept is realized in that document.

---

### 6.6 Sketch-Based Distribution Tracking

Once concept-instance vectors are constructed, the system tracks their distribution over time.

For each target concept, the system:

- collects its concept-instance vectors
- maps them into a sketchable representation
- maintains approximate summaries over chosen temporal windows

In this design, concept-instance vectors are mapped to a **RACE sketch**, which allows efficient approximate comparison between periods. A KDE-like view can then be used over the sketch representation to estimate and compare distributions.

A key point is that because RACE enables fast comparison, temporal units can remain fine-grained:

- single documents
- days
- narrow rolling windows

and only be aggregated when needed for comparison.

### Implementation points

- maintain per-target sketch updates at document or day level
- support merges across arbitrary temporal windows
- tune sketch parameters to vector dimensionality and expected counts
- store auxiliary counts needed for normalization
- support online updates for streaming corpora

The purpose of this layer is scalable tracking of concept-instance distributions without requiring explicit storage of all vectors.

---

### 6.7 Change Detection and Localization

Phase 1 compares concept distributions across time and flags likely change points.

Since temporal evidence is available at fine granularity, comparisons can be made between:

- adjacent documents
- adjacent days
- rolling windows
- arbitrary before/after ranges
- adaptively selected candidate periods

Change can be quantified through:

- sketch divergence
- distance between approximate KDEs
- rolling distribution differences
- sequential change-point statistics over sketch distances

Outputs of Phase 1 include:

- a ranked list of target concepts with evidence of change
- candidate time windows where changes likely occur
- salience or confidence scores for each change
- optional diagnostic summaries such as top shifted neighbors or representative documents

### Implementation points

- compare adjacent fine-grained units and smoothed rolling windows
- support multi-scale detection to avoid hypersensitivity
- smooth noisy drift curves
- retain example documents or high-contribution contexts for Phase 2

The purpose of this step is temporal localization, not semantic explanation.

---

## 7. Phase 1 Outputs

For each target concept, Phase 1 should return:

- whether a significant shift is detected
- when the shift likely occurred
- the estimated magnitude of the shift
- which documents or short periods are implicated
- which time windows should be passed to Phase 2
- optional diagnostics for initial interpretation

These outputs define the entry points for richer downstream analysis.

---

## 8. Phase 2: Targeted Interpretive Analysis

### 8.1 Goal

The goal of Phase 2 is:

> to characterize the substantive nature of a detected change in concept realization.

Once Phase 1 identifies that something changed and narrows the relevant window, Phase 2 asks what kind of change occurred.

### 8.2 Technical Characterization

Phase 2 is a **higher-cost, interpretation-oriented analysis layer** applied selectively to concepts and intervals flagged by Phase 1.

It may use:

- pattern mining
- syntactic analysis
- semantic role approximations
- frame induction
- comparison of salient contextual clusters
- supervised or weakly supervised downstream models
- human-in-the-loop interpretation

Unlike Phase 1, Phase 2 can be slower, more concept-specific, and structurally richer.

Its role is to distinguish between possibilities such as:

- lexical replacement
- thematic recontextualization
- source or genre shift
- framing change
- causal attribution change
- evaluative or narrative change

---

## 9. Phase 2 Subcomponents

### 9.1 Window-Focused Corpus Extraction

Given a target concept and a flagged interval:

- extract documents from before, during, and after the change
- optionally construct matched comparison sets
- build targeted subsets for deeper analysis

This creates the corpus slice for interpretation.

---

### 9.2 Local Explanation of Concept Drift

The system identifies what changed in the concept neighborhood.

Possible analyses include:

- changed nearest neighbors
- changed salient phrases
- changed graph substructures
- changed semantic clusters
- changed diffusion neighborhoods

This provides a first interpretable account of the detected shift.

---

### 9.3 Pattern- or Relation-Sensitive Analysis

This component examines relational and framing-like signals using more expressive tools.

Possible methods include:

- surface pattern extraction
- lightweight dependency patterns
- argument templates
- comparison of verbal and adjectival environments
- targeted constructions such as:
  - `X caused by Y`
  - `combat X`
  - `X among Y`
  - `X as a social problem`

This is the layer where a shift can be interpreted as:

- structural vs individual attribution
- technical vs moral framing
- neutral vs alarmist discourse
- scientific vs politicized usage

---

### 9.4 Frame or Discourse Cluster Induction

Contexts associated with the target concept can be clustered into discourse modes.

Examples might include:

- policy discourse
- humanitarian discourse
- economic discourse
- moralized discourse
- scientific discourse

Comparing the prevalence of these clusters across the flagged interval can reveal what changed substantively.

---

### 9.5 Human-in-the-Loop Validation

Since framing and conceptual interpretation are partly theory-driven, Phase 2 should support human inspection.

Useful outputs include:

- representative documents
- salient terms
- salient phrases
- pattern summaries
- cluster summaries
- pre/post comparisons

This allows a researcher to validate whether the detected shift corresponds to a meaningful conceptual or discursive change.

---

## 10. Phase 2 Outputs

Phase 2 returns an interpretation of the detected shift, for example:

- the concept became more strongly associated with structural-economic discourse
- a previously neutral scientific term became politicized
- the concept shifted from broad environmental meaning to climate-change-specific meaning
- the discourse around medicine shifted from practice-centered to institutional-system-centered

Thus Phase 2 converts a distributional change signal into a substantive research finding.

---

## 11. Relationship Between the Two Phases

The two phases form a discovery pipeline.

### Phase 1 asks:
- Did the concept change?
- When did it change?

### Phase 2 asks:
- What changed?
- How should the shift be interpreted?

This architecture makes the system both scalable and useful for social science research.

Phase 1 can run across many concepts and long corpora. Phase 2 can be reserved for concepts and time windows where the change signal is strongest.

---

## 12. Core Components of the System

Across both phases, the system contains the following major components.

### 12.1 Diachronic Corpus Manager

Handles:

- document ingestion
- timestamp normalization
- metadata indexing
- fine-grained temporal organization
- flexible period construction at comparison time

---

### 12.2 Sense-Aware Representation Engine

Produces:

- occurrence-level word vectors
- document-level pooled word vectors
- vocabulary-level semantic neighbor lists

---

### 12.3 Heterogeneous Document Graph Builder

Constructs:

- local proximity edges
- semantic similarity edges
- sparse document graphs

---

### 12.4 Concept-Instance Composer

Computes:

- document-conditioned concept-instance embeddings
- additive context mixtures or truncated graph diffusion

---

### 12.5 Distribution Sketching Layer

Maintains:

- per-target fine-grained sketch updates
- mergeable temporal summaries
- approximate density representations

---

### 12.6 Temporal Change Detector

Computes:

- inter-period distances
- drift trajectories
- candidate change points
- ranked concept-time pairs

---

### 12.7 Interpretive Analysis Module

Provides:

- neighborhood comparison
- pattern extraction
- discourse clustering
- framing-sensitive diagnostics

---

### 12.8 Evaluation and Robustness Module

Checks:

- whether detected change is stable
- whether it survives metadata controls
- whether it may be explained by corpus-composition effects

---

## 13. Implementation Roadmap

A practical implementation path would be:

### Step 1: Base representation layer

Implement the retrained XL-LEXEME-style representation model and generate document-level word representations from pooled final-layer subtoken spans.

### Step 2: Local co-occurrence graph

Build sparse document graphs from `±5` token windows.

### Step 3: Additive concept-instance baseline

Implement a baseline concept-instance representation:
- target vector
- plus weighted local context

### Step 4: Semantic enrichment

Add sparse semantic-neighbor borrowing only for similar words present in the same document.

### Step 5: Sketching layer

Map concept-instance vectors into RACE sketches and maintain fine-grained temporal updates.

### Step 6: Temporal comparison and change ranking

Support comparison between arbitrary temporal windows:
- document vs document
- day vs day
- rolling windows
- before/after comparisons

### Step 7: Targeted Phase 2 tools

Implement higher-cost interpretive modules for flagged shifts only.

### Step 8: Robustness controls

Evaluate the effects of:
- source imbalance
- genre variation
- document length
- OCR quality
- event bursts
- topic shocks

This order gets to a working Phase 1 system quickly while leaving room for later interpretive expansion.

---

## 14. Design Principles

Several principles define the system.

### 14.1 Target-conditioned, not corpus-global

Representations are centered on a target concept realization in a document.

### 14.2 Graph-enriched, not purely lexical

Document context is encoded structurally through sparse co-occurrence graphs.

### 14.3 Concept-expanding, not synonym-only

Semantic borrowing allows multiple lexical realizations of a concept to contribute.

### 14.4 Fine-grained in time, flexible in comparison

Documents or days can function as basic temporal units. Larger periods are assembled only when needed for comparison.

### 14.5 Scalable first, interpret later

Phase 1 prioritizes fast detection; Phase 2 handles explanation.

### 14.6 Topic-general

Phase 1 is designed to work across concepts such as poverty, climate, medicine, and others without concept-specific engineering.

---

## 15. Methodological Contribution

The system’s main methodological contribution can be stated as:

> a two-stage framework for diachronic concept analysis in which concept change is detected as a shift in the distribution of graph-enriched, sense-aware document-conditioned concept instances, and subsequently interpreted through targeted discourse-sensitive analysis.

This formulation is broad enough for interdisciplinary use while remaining technically precise.

---

## 16. Concise Summary

The system models each target term in a document as a **document-conditioned concept instance** derived from a sense-aware word representation enriched by local co-occurrence structure and semantically related lexical realizations present in the same document. In Phase 1, distributions of these concept instances are tracked over time using approximate sketches such as RACE, allowing efficient comparison between fine-grained temporal units, including individual documents or days. This phase detects and localizes candidate concept changes at scale. In Phase 2, flagged concept-time intervals are analyzed with richer, slower methods to determine the substantive nature of the shift, such as lexical-semantic drift, thematic recontextualization, or framing change.
