SHELL := bash
.ONESHELL:
.SHELLFLAGS := --noprofile --norc -eu -o pipefail -c
.DELETE_ON_ERROR:
MAKEFLAGS += --warn-undefined-variables
MAKEFLAGS += --no-builtin-rules

ifeq ($(origin .RECIPEPREFIX), undefined)
  $(error This Make does not support .RECIPEPREFIX. Please use GNU Make 4.0 or later)
endif
.RECIPEPREFIX = >

-include .config.mk

PYTHON ?= python
TRACECC ?= PYTHONPATH=src $(PYTHON) -m tracecc.cli
APPTAINER ?= apptainer
TMUX ?= tmux
RSYNC ?= rsync -4
SSH ?= ssh -4
RSYNC_REMOTE_FLAGS ?= -avzP --update
TRACECC_SOURCES := $(wildcard src/tracecc/*.py)
PREPROCESS_SOURCES := $(TRACECC_SOURCES) $(wildcard scripts/*.py)
ML_INDEX_SOURCES := \
	scripts/run_multilingual_keyword_prefix.py \
	src/tracecc/db.py \
	src/tracecc/multilingual_keyword_prefix.py \
	src/tracecc/pipeline_state.py \
	src/tracecc/target_rules.py \
	src/tracecc/text.py
ML_EMBED_SOURCES := \
	scripts/run_multilingual_keyword_prefix.py \
	src/tracecc/embeddings.py \
	src/tracecc/prefix_pipeline.py \
	src/tracecc/pipeline_state.py \
	src/tracecc/text.py

CONTAINER_DEF ?= container.def
CONTAINER_SIF ?= out/container.sif
PREPROCESS_CONTAINER_DEF ?= preprocess.container.def
PREPROCESS_CONTAINER_SIF ?= out/trace-preprocess.sif
APPTAINER_BUILD_FLAGS ?= --force --fakeroot
GPU_FLAGS ?= --nv

DB_PATH ?= data/social_services.duckdb
CORPUS_CSV ?= data/social_services-2.0.cleaned.csv
TARGETS_CSV ?= data/targets.csv
MODEL_DIR ?= model/focus-v3-pyramid-06-08-s16-nopsl

ID_COL ?= uuid
TEXT_COL ?= body
TIMESTAMP_COL ?= published
CONTEXT_TOKENS ?= 64
BATCH_SIZE ?= 16
MAX_LENGTH ?= 128
LOCAL_FILES_ONLY ?= 0

VECTOR_DIM ?= 32
PRECISION ?= float16
SEED ?= 13

WINDOW ?= 30D,6M,2Y
WINDOW_STEP ?= 1D
MAX_WINDOW ?=
MIN_SUPPORT ?= 10
comma := ,
EVENT_SOURCE_MIN_SUPPORT ?= $(firstword $(subst $(comma), ,$(MIN_SUPPORT)))
BASELINE ?= adjacent
DETECT_IMPL_VERSION ?= 2

EVENT_WINDOW ?= 7D
EVENT_WINDOW_STEP ?= 1D
EVENT_MAX_WINDOW ?=
EVENT_MIN_SUPPORT ?= 10

SNIPPET_TOP ?= 5
CONTEXT_WORDS ?= 3
REPORT_CONCEPT ?= 
TOP_PERIODS ?= 20
PERIOD_SELECTION ?= auto
TOP_SNIPPETS ?= 5
REPORT_TITLE ?= High-Drift Representative Snippets
HEATMAP_TOP ?= 40
HEATMAP_MIN_SUPPORT ?= 0
TIMELINE_CONCEPT ?= $(REPORT_CONCEPT)

REPORT_ROOT ?= reports/social_services_prototype$(VECTOR_DIM)_window$(WINDOW)_support$(MIN_SUPPORT)
DRIFT_DIR ?= $(REPORT_ROOT)/drift
EVENT_DIR ?= $(REPORT_ROOT)/events
SNIPPET_DIR ?= $(REPORT_ROOT)/snippets
REPORT_HTML ?= $(REPORT_ROOT)/snippet_report.html
HEATMAP_PNG ?= $(REPORT_ROOT)/drift_heatmap.png
TIMELINE_PNG ?= $(REPORT_ROOT)/$(TIMELINE_CONCEPT)_timeline.png

STATE_DIR ?= .make
INGEST_STAMP := $(STATE_DIR)/ingest.stamp
TARGETS_STAMP := $(STATE_DIR)/targets.stamp
EMBED_STAMP := $(STATE_DIR)/embed.stamp
SKETCH_STAMP := $(STATE_DIR)/sketch.stamp
DETECT_STAMP := $(STATE_DIR)/detect.stamp
EVENTS_STAMP := $(STATE_DIR)/events.stamp
SNIPPETS_STAMP := $(STATE_DIR)/snippets.stamp
REPORT_STAMP := $(STATE_DIR)/snippet-report.stamp
HEATMAP_STAMP := $(STATE_DIR)/heatmap.stamp
TIMELINE_STAMP := $(STATE_DIR)/timeline.stamp

DIR := $(notdir $(CURDIR))
REMOTE_HOST ?= gpu-server.invalid
REMOTE_DIR ?= $(DIR)
REMOTE_SESSION ?= trace-ml-keywords
REMOTE_LOG ?= out/trace-ml-keywords.log
REMOTE_CUDA_VISIBLE_DEVICES ?= 0
ML_INPUTS := $(wildcard data/ml-kw-match-*.csv)
ML_CLEANED ?= data/ml-kw-match.duckdb-fast.cleaned.parquet
ML_DB ?= data/ml_keyword_prefix.duckdb
ML_TARGETS ?= data/ml_kw_targets.txt
ML_MODEL ?= model/focus-v3-pyramid-06-08-s16-nopsl
ML_EMBEDDING_RUN_ID ?= xlmr-large-ml-keywords-v1
ML_BATCH_SIZE ?= 2048
ML_CONTEXT_RADIUS ?= 64
ML_CLEAN_THREADS ?= 32
ML_INDEX_WORKERS ?= 32
ML_EMBEDDING_DTYPE ?= bfloat16
ML_EMBEDDING_DEVICES ?= 0
ML_REPORT_DIR ?= reports/ml_keyword_prefix
ML_SNIPPET_REPORT_DIR ?= $(ML_REPORT_DIR)/snippet_report
ML_WINDOWS ?= 3M,1Y,5Y
ML_INDEX_STAMP := $(STATE_DIR)/ml-index.stamp
ML_EMBED_STAMP := $(STATE_DIR)/ml-embed.stamp
ML_REPORT_STAMP := $(STATE_DIR)/ml-report.stamp

RSYNC_EXCLUDES := \
	--exclude=.git \
	--exclude=.venv \
	--exclude=__pycache__/ \
	--exclude=.pytest_cache/ \
	--exclude=.ruff_cache/ \
	--exclude=.pyrefly/ \
	--exclude=dist/ \
	--exclude=build/ \
	--exclude=*.egg-info/ \
	--exclude=*.duckdb \
	--exclude=*.duckdb.wal \
	--exclude=reports/ \
	--exclude=out/ \
	--exclude=tests/ \
	--exclude=slovene-demo/ \
	--exclude=scripts/

ML_RSYNC_EXCLUDES := \
	--exclude=.git \
	--exclude=.venv \
	--exclude=__pycache__/ \
	--exclude=.pytest_cache/ \
	--exclude=.ruff_cache/ \
	--exclude=.pyrefly/ \
	--exclude=dist/ \
	--exclude=build/ \
	--exclude=*.egg-info/ \
	--exclude=*.duckdb \
	--exclude=*.duckdb.wal \
	--exclude=*.csv \
	--exclude=*.parquet \
	--exclude=*.log \
	--exclude=reports/ \
	--exclude=out/ \
	--exclude=model/ \
	--include=data/ \
	--include=data/ml_kw_targets.txt \
	--exclude=data/** \
	--exclude=slovene-demo/

MAX_WINDOW_ARG := $(if $(MAX_WINDOW),--max-window $(MAX_WINDOW),)
EVENT_MAX_WINDOW_ARG := $(if $(EVENT_MAX_WINDOW),--max-window $(EVENT_MAX_WINDOW),)
LOCAL_FILES_ONLY_ARG := $(if $(filter 1 true yes,$(LOCAL_FILES_ONLY)),--local-files-only,)
REPORT_CONCEPT_ARG := $(if $(REPORT_CONCEPT),--concept-id $(REPORT_CONCEPT),)
PROTOTYPE_ARGS := --precision $(PRECISION)

ifeq ($(strip $(TIMELINE_CONCEPT)),)
TIMELINE_TARGET :=
else
TIMELINE_TARGET := timeline
endif

default: report-only
.PHONY: default

help:
> @printf '%s\n' \
>   'Main targets:' \
>   '  make                regenerate the last Make-created tracecc HTML report' \
>   '  make report-only    same as default; uses .make/snippet-report.params only' \
>   '  make run-remote-preprocess' \
>   '                      sync code to remote, build preprocessing container, start tmux run' \
>   '  make remote-preprocess' \
>   '                      remote-side target: build container and start tmux' \
>   '  make ml-cleaned     clean multilingual shards into one Parquet file' \
>   '  make ml-index       ingest and index existing cleaned Parquet into DuckDB' \
>   '  make ml-embed       embed existing indexed DuckDB occurrences' \
>   '  make ml-run         ingest, index, embed, rank, heatmap, report from cleaned Parquet' \
>   '  make ml-report-only regenerate report from existing DuckDB without prefix/embedding' \
>   '  make ml-snippet-report-only' \
>   '                      render multilingual peak/snippet HTML from existing prefix outputs' \
>   '  make pipeline       ingest, targets, embed, sketch, detect' \
>   '  make reports        full pipeline plus events, snippets, val HTML report, heatmap' \
>   '  make timeline TIMELINE_CONCEPT=val' \
>   '  make embed-remote   run ingest, targets, embed remotely, then sync DB back' \
>   '  make run-remote     sync, run reports remotely, sync DB/reports back' \
>   '' \
>   'Common parameters:' \
>   '  REPORT_CONCEPT=val TOP_PERIODS=20 PERIOD_SELECTION=auto TOP_SNIPPETS=5' \
>   '  WINDOW=30D,6M,2Y WINDOW_STEP=1D MIN_SUPPORT=10 BASELINE=adjacent' \
>   '  EVENT_WINDOW=7D EVENT_WINDOW_STEP=1D EVENT_MIN_SUPPORT=1' \
>   '  VECTOR_DIM=32 PRECISION=float16' \
>   '' \
>   'Put persistent local overrides in .config.mk.'
.PHONY: help

$(STATE_DIR):
> mkdir -p $@

define write_param_file
mkdir -p $(STATE_DIR)
tmp="$@.tmp"
cat > "$$tmp" <<'EOF'
$(1)
EOF
if test -f "$@" && cmp -s "$$tmp" "$@"; then rm "$$tmp"; else mv "$$tmp" "$@"; fi
endef

$(STATE_DIR)/ingest.params: Makefile | $(STATE_DIR)
> $(call write_param_file,DB_PATH=$(DB_PATH)
> CORPUS_CSV=$(CORPUS_CSV)
> ID_COL=$(ID_COL)
> TEXT_COL=$(TEXT_COL)
> TIMESTAMP_COL=$(TIMESTAMP_COL))

$(STATE_DIR)/targets.params: Makefile | $(STATE_DIR)
> $(call write_param_file,DB_PATH=$(DB_PATH)
> TARGETS_CSV=$(TARGETS_CSV)
> CONTEXT_TOKENS=$(CONTEXT_TOKENS))

$(STATE_DIR)/embed.params: Makefile | $(STATE_DIR)
> $(call write_param_file,DB_PATH=$(DB_PATH)
> MODEL_DIR=$(MODEL_DIR)
> CONTEXT_TOKENS=$(CONTEXT_TOKENS)
> BATCH_SIZE=$(BATCH_SIZE)
> MAX_LENGTH=$(MAX_LENGTH)
> LOCAL_FILES_ONLY=$(LOCAL_FILES_ONLY))

$(STATE_DIR)/sketch.params: Makefile | $(STATE_DIR)
> $(call write_param_file,DB_PATH=$(DB_PATH)
> VECTOR_DIM=$(VECTOR_DIM)
> PROTOTYPE_ARGS=$(PROTOTYPE_ARGS))

$(STATE_DIR)/detect.params: Makefile | $(STATE_DIR)
> $(call write_param_file,DB_PATH=$(DB_PATH)
> DRIFT_DIR=$(DRIFT_DIR)
> VECTOR_DIM=$(VECTOR_DIM)
> PROTOTYPE_ARGS=$(PROTOTYPE_ARGS)
> WINDOW=$(WINDOW)
> WINDOW_STEP=$(WINDOW_STEP)
> MAX_WINDOW=$(MAX_WINDOW)
> MIN_SUPPORT=$(MIN_SUPPORT)
> BASELINE=$(BASELINE)
> DETECT_IMPL_VERSION=$(DETECT_IMPL_VERSION))

$(STATE_DIR)/events.params: Makefile | $(STATE_DIR)
> $(call write_param_file,DB_PATH=$(DB_PATH)
> DRIFT_DIR=$(DRIFT_DIR)
> EVENT_DIR=$(EVENT_DIR)
> VECTOR_DIM=$(VECTOR_DIM)
> PROTOTYPE_ARGS=$(PROTOTYPE_ARGS)
> EVENT_WINDOW=$(EVENT_WINDOW)
> EVENT_WINDOW_STEP=$(EVENT_WINDOW_STEP)
> EVENT_MAX_WINDOW=$(EVENT_MAX_WINDOW)
> MIN_SUPPORT=$(MIN_SUPPORT)
> EVENT_SOURCE_MIN_SUPPORT=$(EVENT_SOURCE_MIN_SUPPORT)
> EVENT_MIN_SUPPORT=$(EVENT_MIN_SUPPORT)
> )

$(STATE_DIR)/snippets.params: Makefile | $(STATE_DIR)
> $(call write_param_file,DB_PATH=$(DB_PATH)
> EVENT_DIR=$(EVENT_DIR)
> SNIPPET_DIR=$(SNIPPET_DIR)
> VECTOR_DIM=$(VECTOR_DIM)
> PROTOTYPE_ARGS=$(PROTOTYPE_ARGS)
> SNIPPET_TOP=$(SNIPPET_TOP)
> CONTEXT_WORDS=$(CONTEXT_WORDS))

$(STATE_DIR)/snippet-report.params: Makefile | $(STATE_DIR)
> $(call write_param_file,SNIPPET_DIR=$(SNIPPET_DIR)
> REPORT_HTML=$(REPORT_HTML)
> DB_PATH=$(DB_PATH)
> REPORT_CONCEPT=$(REPORT_CONCEPT)
> TOP_PERIODS=$(TOP_PERIODS)
> PERIOD_SELECTION=$(PERIOD_SELECTION)
> TOP_SNIPPETS=$(TOP_SNIPPETS)
> REPORT_TITLE=$(REPORT_TITLE)
> DRIFT_DIR=$(DRIFT_DIR))

$(STATE_DIR)/heatmap.params: Makefile | $(STATE_DIR)
> $(call write_param_file,DRIFT_DIR=$(DRIFT_DIR)
> HEATMAP_PNG=$(HEATMAP_PNG)
> HEATMAP_TOP=$(HEATMAP_TOP)
> HEATMAP_MIN_SUPPORT=$(HEATMAP_MIN_SUPPORT))

$(STATE_DIR)/timeline.params: Makefile | $(STATE_DIR)
> $(call write_param_file,DRIFT_DIR=$(DRIFT_DIR)
> TIMELINE_CONCEPT=$(TIMELINE_CONCEPT)
> TIMELINE_PNG=$(TIMELINE_PNG))

$(STATE_DIR)/ml-index.params: Makefile | $(STATE_DIR)
> $(call write_param_file,ML_CLEANED=$(ML_CLEANED)
> ML_DB=$(ML_DB)
> ML_TARGETS=$(ML_TARGETS)
> ML_INDEX_WORKERS=$(ML_INDEX_WORKERS)
> ML_CONTEXT_RADIUS=$(ML_CONTEXT_RADIUS))

$(STATE_DIR)/ml-embed.params: Makefile | $(STATE_DIR)
> $(call write_param_file,ML_DB=$(ML_DB)
> ML_MODEL=$(ML_MODEL)
> ML_EMBEDDING_RUN_ID=$(ML_EMBEDDING_RUN_ID)
> ML_BATCH_SIZE=$(ML_BATCH_SIZE)
> ML_CONTEXT_RADIUS=$(ML_CONTEXT_RADIUS)
> ML_EMBEDDING_DTYPE=$(ML_EMBEDDING_DTYPE)
> ML_EMBEDDING_DEVICES=$(ML_EMBEDDING_DEVICES))

$(CONTAINER_SIF): $(CONTAINER_DEF) pyproject.toml README.md | out
> $(APPTAINER) build $(APPTAINER_BUILD_FLAGS) $(CONTAINER_SIF) $(CONTAINER_DEF)

$(PREPROCESS_CONTAINER_SIF): $(PREPROCESS_CONTAINER_DEF) pyproject.toml README.md | out
> $(APPTAINER) build $(APPTAINER_BUILD_FLAGS) $(PREPROCESS_CONTAINER_SIF) $(PREPROCESS_CONTAINER_DEF)

out:
> mkdir -p $@

container: $(CONTAINER_SIF)
.PHONY: container

$(INGEST_STAMP): $(CORPUS_CSV) $(STATE_DIR)/ingest.params | $(STATE_DIR)
> $(TRACECC) ingest $(CORPUS_CSV) --db $(DB_PATH) --id-col $(ID_COL) --text-col $(TEXT_COL) --timestamp-col $(TIMESTAMP_COL)
> touch $@

$(TARGETS_STAMP): $(TARGETS_CSV) $(INGEST_STAMP) $(STATE_DIR)/targets.params | $(STATE_DIR)
> $(TRACECC) targets $(TARGETS_CSV) --db $(DB_PATH) --context-tokens $(CONTEXT_TOKENS) --progress
> touch $@

$(EMBED_STAMP): $(TARGETS_STAMP) $(STATE_DIR)/embed.params | $(STATE_DIR)
> $(TRACECC) embed --db $(DB_PATH) --model $(MODEL_DIR) --max-length $(MAX_LENGTH) --context-tokens $(CONTEXT_TOKENS) --batch-size $(BATCH_SIZE) $(LOCAL_FILES_ONLY_ARG) --progress
> touch $@

$(SKETCH_STAMP): $(EMBED_STAMP) $(STATE_DIR)/sketch.params | $(STATE_DIR)
> $(TRACECC) sketch --db $(DB_PATH) --vector-dim $(VECTOR_DIM) $(PROTOTYPE_ARGS) --progress
> touch $@

$(DRIFT_DIR)/drift_scores.csv $(DRIFT_DIR)/drift_scores.parquet $(DETECT_STAMP): $(SKETCH_STAMP) $(STATE_DIR)/detect.params | $(STATE_DIR)
> $(TRACECC) detect --db $(DB_PATH) --vector-dim $(VECTOR_DIM) $(PROTOTYPE_ARGS) --window $(WINDOW) --window-step $(WINDOW_STEP) $(MAX_WINDOW_ARG) --min-support $(MIN_SUPPORT) --baseline $(BASELINE) --out $(DRIFT_DIR) --progress
> touch $(DETECT_STAMP)

$(EVENT_DIR)/event_scores.csv $(EVENT_DIR)/event_scores.parquet $(EVENTS_STAMP): $(DRIFT_DIR)/drift_scores.csv $(STATE_DIR)/events.params $(TRACECC_SOURCES) | $(STATE_DIR)
> $(TRACECC) events $(DRIFT_DIR)/drift_scores.csv --db $(DB_PATH) --vector-dim $(VECTOR_DIM) $(PROTOTYPE_ARGS) --window $(EVENT_WINDOW) --window-step $(EVENT_WINDOW_STEP) $(EVENT_MAX_WINDOW_ARG) --min-support $(EVENT_SOURCE_MIN_SUPPORT) --event-min-support $(EVENT_MIN_SUPPORT) --out $(EVENT_DIR) --progress
> touch $(EVENTS_STAMP)

$(SNIPPET_DIR)/snippets.csv $(SNIPPET_DIR)/snippets.parquet $(SNIPPETS_STAMP): $(EVENT_DIR)/event_scores.csv $(STATE_DIR)/snippets.params $(TRACECC_SOURCES) | $(STATE_DIR)
> $(TRACECC) snippets --db $(DB_PATH) --periods $(EVENT_DIR)/event_scores.csv --vector-dim $(VECTOR_DIM) $(PROTOTYPE_ARGS) --top $(SNIPPET_TOP) --context-words $(CONTEXT_WORDS) --out $(SNIPPET_DIR) --progress
> touch $(SNIPPETS_STAMP)

$(REPORT_HTML) $(REPORT_STAMP): $(SNIPPET_DIR)/snippets.csv $(DRIFT_DIR)/drift_scores.csv $(STATE_DIR)/snippet-report.params $(TRACECC_SOURCES) | $(STATE_DIR)
> $(TRACECC) snippet-report $(SNIPPET_DIR)/snippets.csv --db $(DB_PATH) --output $(REPORT_HTML) $(REPORT_CONCEPT_ARG) --top-periods $(TOP_PERIODS) --period-selection $(PERIOD_SELECTION) --top-snippets $(TOP_SNIPPETS) --title "$(REPORT_TITLE)" --timeline-scores $(DRIFT_DIR)/drift_scores.csv
> touch $(REPORT_STAMP)

$(HEATMAP_PNG) $(HEATMAP_STAMP): $(DRIFT_DIR)/drift_scores.csv $(STATE_DIR)/heatmap.params | $(STATE_DIR)
> mkdir -p $(dir $(HEATMAP_PNG))
> $(TRACECC) heatmap $(DRIFT_DIR)/drift_scores.csv --output $(HEATMAP_PNG) --top $(HEATMAP_TOP) --min-support $(HEATMAP_MIN_SUPPORT)
> touch $(HEATMAP_STAMP)

$(TIMELINE_PNG) $(TIMELINE_STAMP): $(DRIFT_DIR)/drift_scores.csv $(STATE_DIR)/timeline.params | $(STATE_DIR)
> mkdir -p $(dir $(TIMELINE_PNG))
> $(TRACECC) timeline $(DRIFT_DIR)/drift_scores.csv $(TIMELINE_CONCEPT) --output $(TIMELINE_PNG)
> touch $(TIMELINE_STAMP)

ingest: $(INGEST_STAMP)
targets: $(TARGETS_STAMP)
embed: $(EMBED_STAMP)
sketch: $(SKETCH_STAMP)
detect: $(DRIFT_DIR)/drift_scores.csv
events: $(EVENT_DIR)/event_scores.csv
snippets: $(SNIPPET_DIR)/snippets.csv
snippet-report: $(REPORT_HTML)
report: $(SNIPPET_DIR)/snippets.csv $(DRIFT_DIR)/drift_scores.csv $(STATE_DIR)/snippet-report.params | $(STATE_DIR)
> $(TRACECC) snippet-report $(SNIPPET_DIR)/snippets.csv --db $(DB_PATH) --output $(REPORT_HTML) $(REPORT_CONCEPT_ARG) --top-periods $(TOP_PERIODS) --period-selection $(PERIOD_SELECTION) --top-snippets $(TOP_SNIPPETS) --title "$(REPORT_TITLE)" --timeline-scores $(DRIFT_DIR)/drift_scores.csv
> touch $(REPORT_STAMP)
report-only: | $(STATE_DIR)
> test -e $(STATE_DIR)/snippet-report.params || { echo "Missing $(STATE_DIR)/snippet-report.params; run 'make report' with the intended REPORT_ROOT/SNIPPET_DIR once to create report params."; exit 1; }
> param_value() { sed -n "s/^$$1=//p" $(STATE_DIR)/snippet-report.params | head -n 1; }
> SNIPPET_DIR="$$(param_value SNIPPET_DIR)"
> DRIFT_DIR="$$(param_value DRIFT_DIR)"
> REPORT_HTML="$$(param_value REPORT_HTML)"
> DB_PATH="$$(param_value DB_PATH)"
> REPORT_CONCEPT="$$(param_value REPORT_CONCEPT)"
> TOP_PERIODS="$$(param_value TOP_PERIODS)"
> PERIOD_SELECTION="$$(param_value PERIOD_SELECTION)"
> TOP_SNIPPETS="$$(param_value TOP_SNIPPETS)"
> REPORT_TITLE="$$(param_value REPORT_TITLE)"
> : "$${SNIPPET_DIR:?Missing SNIPPET_DIR in $(STATE_DIR)/snippet-report.params}"
> : "$${DRIFT_DIR:?Missing DRIFT_DIR in $(STATE_DIR)/snippet-report.params}"
> : "$${REPORT_HTML:?Missing REPORT_HTML in $(STATE_DIR)/snippet-report.params}"
> : "$${TOP_PERIODS:?Missing TOP_PERIODS in $(STATE_DIR)/snippet-report.params}"
> : "$${PERIOD_SELECTION:?Missing PERIOD_SELECTION in $(STATE_DIR)/snippet-report.params}"
> : "$${TOP_SNIPPETS:?Missing TOP_SNIPPETS in $(STATE_DIR)/snippet-report.params}"
> : "$${REPORT_TITLE:?Missing REPORT_TITLE in $(STATE_DIR)/snippet-report.params}"
> DB_PATH="$${DB_PATH:-$(DB_PATH)}"
> REPORT_CONCEPT_ARG="$${REPORT_CONCEPT:+--concept-id $$REPORT_CONCEPT}"
> test -e "$$SNIPPET_DIR/snippets.csv" || { echo "Missing $$SNIPPET_DIR/snippets.csv; run 'make snippets' or 'make reports' only if you intend to rebuild upstream outputs."; exit 1; }
> test -e "$$DRIFT_DIR/drift_scores.csv" || { echo "Missing $$DRIFT_DIR/drift_scores.csv; run 'make detect' or 'make reports' only if you intend to rebuild upstream outputs."; exit 1; }
> test -e "$$DB_PATH" || { echo "Missing $$DB_PATH; cannot render the sense inventory without the existing tracecc database."; exit 1; }
> $(TRACECC) snippet-report "$$SNIPPET_DIR/snippets.csv" --db "$$DB_PATH" --output "$$REPORT_HTML" $$REPORT_CONCEPT_ARG --top-periods "$$TOP_PERIODS" --period-selection "$$PERIOD_SELECTION" --top-snippets "$$TOP_SNIPPETS" --title "$$REPORT_TITLE" --timeline-scores "$$DRIFT_DIR/drift_scores.csv"
> touch $(REPORT_STAMP)
heatmap: $(HEATMAP_PNG)
timeline: $(TIMELINE_PNG)
pipeline: detect
reports: snippet-report heatmap $(TIMELINE_TARGET)
.PHONY: ingest targets embed sketch detect events snippets snippet-report report report-only heatmap timeline pipeline reports

sync-to-remote:
> $(RSYNC) $(RSYNC_REMOTE_FLAGS) $(RSYNC_EXCLUDES) ./ $(REMOTE_HOST):$(REMOTE_DIR)/
.PHONY: sync-to-remote

prepare-remote-dir:
> $(SSH) $(REMOTE_HOST) "mkdir -p $(REMOTE_DIR)"
.PHONY: prepare-remote-dir

sync-preprocess-to-remote: prepare-remote-dir
> $(RSYNC) $(RSYNC_REMOTE_FLAGS) $(ML_RSYNC_EXCLUDES) ./ $(REMOTE_HOST):$(REMOTE_DIR)/
.PHONY: sync-preprocess-to-remote

sync-back-db:
> mkdir -p $(dir $(DB_PATH)) reports
> $(RSYNC) $(RSYNC_REMOTE_FLAGS) $(REMOTE_HOST):$(REMOTE_DIR)/$(DB_PATH) ./$(DB_PATH)
.PHONY: sync-back-db

sync-back-reports:
> mkdir -p reports
> $(RSYNC) $(RSYNC_REMOTE_FLAGS) $(REMOTE_HOST):$(REMOTE_DIR)/reports/ ./reports/
.PHONY: sync-back-reports

sync-back: sync-back-db sync-back-reports
.PHONY: sync-back

remote-embed: $(CONTAINER_SIF)
> CUDA_VISIBLE_DEVICES=$(REMOTE_CUDA_VISIBLE_DEVICES) $(APPTAINER) exec $(GPU_FLAGS) $(CONTAINER_SIF) make embed TRACECC='PYTHONPATH=/opt/tracecc/src python -m tracecc.cli'
.PHONY: remote-embed

remote-reports: $(CONTAINER_SIF)
> CUDA_VISIBLE_DEVICES=$(REMOTE_CUDA_VISIBLE_DEVICES) $(APPTAINER) exec $(GPU_FLAGS) $(CONTAINER_SIF) make reports TRACECC='PYTHONPATH=/opt/tracecc/src python -m tracecc.cli'
.PHONY: remote-reports

embed-remote: sync-to-remote
> $(SSH) $(REMOTE_HOST) "cd $(REMOTE_DIR) && make remote-embed REMOTE_CUDA_VISIBLE_DEVICES=$(REMOTE_CUDA_VISIBLE_DEVICES)"
> $(MAKE) sync-back-db
.PHONY: embed-remote

run-remote: sync-to-remote
> $(SSH) $(REMOTE_HOST) "cd $(REMOTE_DIR) && make remote-reports REMOTE_CUDA_VISIBLE_DEVICES=$(REMOTE_CUDA_VISIBLE_DEVICES)"
> $(MAKE) sync-back
.PHONY: run-remote

remote-preprocess: $(PREPROCESS_CONTAINER_SIF)
> mkdir -p out reports
> test -e data/ml-kw-match-00.csv || { echo "Missing remote data/ml-kw-match-00.csv"; exit 1; }
> test -e data/ml-kw-match-75.csv || { echo "Missing remote data/ml-kw-match-75.csv"; exit 1; }
> test -d $(ML_MODEL) || { echo "Missing remote $(ML_MODEL)"; exit 1; }
> if $(TMUX) has-session -t $(REMOTE_SESSION) 2>/dev/null; then \
>   echo "tmux session already exists: $(REMOTE_SESSION)"; \
>   echo "Attach with: $(TMUX) attach -t $(REMOTE_SESSION)"; \
>   echo "Log: $(REMOTE_LOG)"; \
>   exit 1; \
> fi
> $(TMUX) new-session -d -s $(REMOTE_SESSION) "cd '$(CURDIR)' && CUDA_VISIBLE_DEVICES=$(REMOTE_CUDA_VISIBLE_DEVICES) $(APPTAINER) exec $(GPU_FLAGS) --bind '$(CURDIR)':/work $(PREPROCESS_CONTAINER_SIF) make ml-run > '$(REMOTE_LOG)' 2>&1"
> echo "Started tmux session: $(REMOTE_SESSION)"
> echo "Attach with: $(TMUX) attach -t $(REMOTE_SESSION)"
> echo "Log: $(REMOTE_LOG)"
.PHONY: remote-preprocess

$(ML_CLEANED): $(ML_INPUTS) scripts/clean_ml_duckdb_fast.py | data
> test -n "$(ML_INPUTS)" || { echo "No data/ml-kw-match-*.csv inputs found"; exit 1; }
> python scripts/clean_ml_duckdb_fast.py \
>   --input $(ML_INPUTS) \
>   --output $(ML_CLEANED) \
>   --threads $(ML_CLEAN_THREADS)

data:
> mkdir -p $@

ml-cleaned: $(ML_CLEANED)
.PHONY: ml-cleaned

$(ML_INDEX_STAMP): $(ML_CLEANED) $(ML_TARGETS) $(STATE_DIR)/ml-index.params | $(STATE_DIR)
> python scripts/run_multilingual_keyword_prefix.py \
>   --input $(ML_CLEANED) \
>   --cleaned-output $(ML_CLEANED) \
>   --keep-cleaned \
>   --db $(ML_DB) \
>   --targets $(ML_TARGETS) \
>   --model $(ML_MODEL) \
>   --embedding-run-id $(ML_EMBEDDING_RUN_ID) \
>   --batch-size $(ML_BATCH_SIZE) \
>   --index-workers $(ML_INDEX_WORKERS) \
>   --embedding-dtype $(ML_EMBEDDING_DTYPE) \
>   --no-embedding \
>   --context-radius $(ML_CONTEXT_RADIUS)
> touch $@

ml-index: $(ML_INDEX_STAMP)
.PHONY: ml-index

$(ML_EMBED_STAMP): $(ML_INDEX_STAMP) $(ML_DB) $(ML_EMBED_SOURCES) $(STATE_DIR)/ml-embed.params | $(STATE_DIR)
> python scripts/run_multilingual_keyword_prefix.py \
>   --input $(ML_CLEANED) \
>   --cleaned-output $(ML_CLEANED) \
>   --keep-cleaned \
>   --db $(ML_DB) \
>   --targets $(ML_TARGETS) \
>   --model $(ML_MODEL) \
>   --embedding-run-id $(ML_EMBEDDING_RUN_ID) \
>   --batch-size $(ML_BATCH_SIZE) \
>   --embedding-devices $(ML_EMBEDDING_DEVICES) \
>   --embedding-dtype $(ML_EMBEDDING_DTYPE) \
>   --embedding-only \
>   --context-radius $(ML_CONTEXT_RADIUS)
> touch $@

ml-embed: $(ML_EMBED_STAMP)
.PHONY: ml-embed

ml-prefix: $(ML_EMBED_STAMP)
.PHONY: ml-prefix

$(ML_REPORT_STAMP): $(ML_EMBED_STAMP) $(ML_DB) | $(STATE_DIR)
> python -m tracecc.cli prefix-report \
>   --db $(ML_DB) \
>   --out $(ML_REPORT_DIR) \
>   --windows $(ML_WINDOWS) \
>   --min-support 1 \
>   --heatmap-min-support 1
> touch $@

ml-report: $(ML_REPORT_STAMP)
.PHONY: ml-report

ml-report-only:
> python -m tracecc.cli prefix-report \
>   --db $(ML_DB) \
>   --out $(ML_REPORT_DIR) \
>   --windows $(ML_WINDOWS) \
>   --min-support 1 \
>   --heatmap-min-support 1
.PHONY: ml-report-only

ml-snippet-report-only: $(PREPROCESS_CONTAINER_SIF)
> $(APPTAINER) exec --bind '$(CURDIR)':/work --pwd /work $(PREPROCESS_CONTAINER_SIF) make ml-snippet-report-only-host
.PHONY: ml-snippet-report-only

ml-snippet-report-only-host:
> python -m tracecc.cli prefix-event-report \
>   --db $(ML_DB) \
>   --scores-dir $(ML_REPORT_DIR) \
>   --out $(ML_SNIPPET_REPORT_DIR) \
>   --top-periods $(TOP_PERIODS) \
>   --period-selection $(PERIOD_SELECTION) \
>   --top-snippets $(TOP_SNIPPETS) \
>   --context-words $(CONTEXT_WORDS)
.PHONY: ml-snippet-report-only-host

ml-run: ml-report
.PHONY: ml-run

run-remote-preprocess: sync-preprocess-to-remote
> $(SSH) $(REMOTE_HOST) "cd $(REMOTE_DIR) && make remote-preprocess REMOTE_CUDA_VISIBLE_DEVICES=$(REMOTE_CUDA_VISIBLE_DEVICES)"
.PHONY: run-remote-preprocess

shell: $(CONTAINER_SIF)
> $(APPTAINER) shell $(GPU_FLAGS) $(CONTAINER_SIF)
.PHONY: shell

clean-reports:
> rm -rf $(REPORT_ROOT) $(STATE_DIR)/detect.* $(STATE_DIR)/events.* $(STATE_DIR)/snippets.* $(STATE_DIR)/snippet-report.* $(STATE_DIR)/heatmap.* $(STATE_DIR)/timeline.*
.PHONY: clean-reports

clean:
> rm -rf out
.PHONY: clean
