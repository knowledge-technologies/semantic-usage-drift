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
RSYNC ?= rsync -4
SSH ?= ssh -4
RSYNC_REMOTE_FLAGS ?= -avzP --update

CONTAINER_DEF ?= container.def
CONTAINER_SIF ?= out/container.sif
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

SKETCH_METHOD ?= prototype
VECTOR_DIM ?= 32
PRECISION ?= float16
RACE_ROWS ?= 128
RACE_BITS ?= 4
MOM_GROUPS ?= 8
SEED ?= 13

WINDOW ?= 7D
WINDOW_STEP ?= 1D
MAX_WINDOW ?=
MIN_SUPPORT ?= 10,20,30,40
comma := ,
EVENT_SOURCE_MIN_SUPPORT ?= $(firstword $(subst $(comma), ,$(MIN_SUPPORT)))
BASELINE ?= adjacent
DETECT_IMPL_VERSION ?= 2

EVENT_RESOLVER ?= multiscale-ruptures
EVENT_IMPL_VERSION ?= 3
MERGE_DAYS ?= 90D
EVENT_SEARCH_STEP ?= 1D
EVENT_WINDOW ?= 7D
EVENT_WINDOW_STEP ?= 1D
EVENT_MAX_WINDOW ?=
BOUNDARY_MIN_SUPPORT ?= 1
EVENT_MIN_SUPPORT ?= 1
BOUNDARY_MAD_MULTIPLIER ?= 3.0
BOUNDARY_LOOKBACK ?=
BOUNDARY_LOOKAHEAD ?=
OPEN_ENDED ?= 1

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

REPORT_ROOT ?= reports/social_services_$(SKETCH_METHOD)$(VECTOR_DIM)_support$(MIN_SUPPORT)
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
REMOTE_CUDA_VISIBLE_DEVICES ?= 3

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

MAX_WINDOW_ARG := $(if $(MAX_WINDOW),--max-window $(MAX_WINDOW),)
EVENT_MAX_WINDOW_ARG := $(if $(EVENT_MAX_WINDOW),--max-window $(EVENT_MAX_WINDOW),)
BOUNDARY_LOOKBACK_ARG := $(if $(BOUNDARY_LOOKBACK),--boundary-lookback $(BOUNDARY_LOOKBACK),)
BOUNDARY_LOOKAHEAD_ARG := $(if $(BOUNDARY_LOOKAHEAD),--boundary-lookahead $(BOUNDARY_LOOKAHEAD),)
LOCAL_FILES_ONLY_ARG := $(if $(filter 1 true yes,$(LOCAL_FILES_ONLY)),--local-files-only,)
REPORT_CONCEPT_ARG := $(if $(REPORT_CONCEPT),--concept-id $(REPORT_CONCEPT),)
OPEN_ENDED_ARG := $(if $(filter 1 true yes,$(OPEN_ENDED)),--open-ended,--no-open-ended)
PROTOTYPE_ARGS := $(if $(filter prototype,$(SKETCH_METHOD)),--precision $(PRECISION),)
RACE_SKETCH_ARGS := $(if $(filter race,$(SKETCH_METHOD)),--rows $(RACE_ROWS) --bits $(RACE_BITS) --seed $(SEED),)
RACE_SCORE_ARGS := $(if $(filter race,$(SKETCH_METHOD)),--rows $(RACE_ROWS) --bits $(RACE_BITS) --mom-groups $(MOM_GROUPS) --seed $(SEED),)

ifeq ($(strip $(TIMELINE_CONCEPT)),)
TIMELINE_TARGET :=
else
TIMELINE_TARGET := timeline
endif

default: reports
.PHONY: default

help:
> @printf '%s\n' \
>   'Main targets:' \
>   '  make pipeline       ingest, targets, embed, sketch, detect' \
>   '  make reports        full pipeline plus events, snippets, HTML report, heatmap' \
>   '  make timeline TIMELINE_CONCEPT=val' \
>   '  make embed-remote   run ingest, targets, embed remotely, then sync DB back' \
>   '  make run-remote     sync, run reports remotely, sync DB/reports back' \
>   '' \
>   'Common parameters:' \
>   '  REPORT_CONCEPT=val TOP_PERIODS=20 PERIOD_SELECTION=auto TOP_SNIPPETS=5' \
>   '  WINDOW=7D WINDOW_STEP=1D MIN_SUPPORT=10 BASELINE=expanding-previous' \
>   '  SKETCH_METHOD=prototype VECTOR_DIM=32 PRECISION=float16' \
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
> SKETCH_METHOD=$(SKETCH_METHOD)
> VECTOR_DIM=$(VECTOR_DIM)
> PROTOTYPE_ARGS=$(PROTOTYPE_ARGS)
> RACE_SKETCH_ARGS=$(RACE_SKETCH_ARGS))

$(STATE_DIR)/detect.params: Makefile | $(STATE_DIR)
> $(call write_param_file,DB_PATH=$(DB_PATH)
> DRIFT_DIR=$(DRIFT_DIR)
> SKETCH_METHOD=$(SKETCH_METHOD)
> VECTOR_DIM=$(VECTOR_DIM)
> PROTOTYPE_ARGS=$(PROTOTYPE_ARGS)
> RACE_SCORE_ARGS=$(RACE_SCORE_ARGS)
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
> SKETCH_METHOD=$(SKETCH_METHOD)
> VECTOR_DIM=$(VECTOR_DIM)
> PROTOTYPE_ARGS=$(PROTOTYPE_ARGS)
> RACE_SCORE_ARGS=$(RACE_SCORE_ARGS)
> EVENT_RESOLVER=$(EVENT_RESOLVER)
> EVENT_IMPL_VERSION=$(EVENT_IMPL_VERSION)
> MERGE_DAYS=$(MERGE_DAYS)
> EVENT_SEARCH_STEP=$(EVENT_SEARCH_STEP)
> EVENT_WINDOW=$(EVENT_WINDOW)
> EVENT_WINDOW_STEP=$(EVENT_WINDOW_STEP)
> EVENT_MAX_WINDOW=$(EVENT_MAX_WINDOW)
> MIN_SUPPORT=$(MIN_SUPPORT)
> EVENT_SOURCE_MIN_SUPPORT=$(EVENT_SOURCE_MIN_SUPPORT)
> BOUNDARY_MIN_SUPPORT=$(BOUNDARY_MIN_SUPPORT)
> EVENT_MIN_SUPPORT=$(EVENT_MIN_SUPPORT)
> BOUNDARY_MAD_MULTIPLIER=$(BOUNDARY_MAD_MULTIPLIER)
> BOUNDARY_LOOKBACK=$(BOUNDARY_LOOKBACK)
> BOUNDARY_LOOKAHEAD=$(BOUNDARY_LOOKAHEAD)
> OPEN_ENDED=$(OPEN_ENDED))

$(STATE_DIR)/snippets.params: Makefile | $(STATE_DIR)
> $(call write_param_file,DB_PATH=$(DB_PATH)
> EVENT_DIR=$(EVENT_DIR)
> SNIPPET_DIR=$(SNIPPET_DIR)
> SKETCH_METHOD=$(SKETCH_METHOD)
> VECTOR_DIM=$(VECTOR_DIM)
> PROTOTYPE_ARGS=$(PROTOTYPE_ARGS)
> RACE_SCORE_ARGS=$(RACE_SCORE_ARGS)
> SNIPPET_TOP=$(SNIPPET_TOP)
> CONTEXT_WORDS=$(CONTEXT_WORDS))

$(STATE_DIR)/snippet-report.params: Makefile | $(STATE_DIR)
> $(call write_param_file,SNIPPET_DIR=$(SNIPPET_DIR)
> REPORT_HTML=$(REPORT_HTML)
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

$(CONTAINER_SIF): $(CONTAINER_DEF) pyproject.toml README.md | out
> $(APPTAINER) build --force --fakeroot $(CONTAINER_SIF) $(CONTAINER_DEF)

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
> $(TRACECC) sketch --db $(DB_PATH) --method $(SKETCH_METHOD) --vector-dim $(VECTOR_DIM) $(PROTOTYPE_ARGS) $(RACE_SKETCH_ARGS) --progress
> touch $@

$(DRIFT_DIR)/drift_scores.csv $(DRIFT_DIR)/drift_scores.parquet $(DETECT_STAMP): $(SKETCH_STAMP) $(STATE_DIR)/detect.params | $(STATE_DIR)
> $(TRACECC) detect --db $(DB_PATH) --method $(SKETCH_METHOD) --vector-dim $(VECTOR_DIM) $(PROTOTYPE_ARGS) $(RACE_SCORE_ARGS) --window $(WINDOW) --window-step $(WINDOW_STEP) $(MAX_WINDOW_ARG) --min-support $(MIN_SUPPORT) --baseline $(BASELINE) --out $(DRIFT_DIR) --progress
> touch $(DETECT_STAMP)

$(EVENT_DIR)/event_scores.csv $(EVENT_DIR)/event_scores.parquet $(EVENTS_STAMP): $(DRIFT_DIR)/drift_scores.csv $(STATE_DIR)/events.params | $(STATE_DIR)
> $(TRACECC) events $(DRIFT_DIR)/drift_scores.csv --db $(DB_PATH) --method $(SKETCH_METHOD) --resolver $(EVENT_RESOLVER) --vector-dim $(VECTOR_DIM) $(PROTOTYPE_ARGS) $(RACE_SCORE_ARGS) --merge-days $(MERGE_DAYS) --search-step $(EVENT_SEARCH_STEP) --window $(EVENT_WINDOW) --window-step $(EVENT_WINDOW_STEP) $(EVENT_MAX_WINDOW_ARG) --min-support $(EVENT_SOURCE_MIN_SUPPORT) --boundary-min-support $(BOUNDARY_MIN_SUPPORT) --event-min-support $(EVENT_MIN_SUPPORT) --boundary-mad-multiplier $(BOUNDARY_MAD_MULTIPLIER) $(BOUNDARY_LOOKBACK_ARG) $(BOUNDARY_LOOKAHEAD_ARG) $(OPEN_ENDED_ARG) --out $(EVENT_DIR) --progress
> touch $(EVENTS_STAMP)

$(SNIPPET_DIR)/snippets.csv $(SNIPPET_DIR)/snippets.parquet $(SNIPPETS_STAMP): $(EVENT_DIR)/event_scores.csv $(STATE_DIR)/snippets.params | $(STATE_DIR)
> $(TRACECC) snippets --db $(DB_PATH) --periods $(EVENT_DIR)/event_scores.csv --method $(SKETCH_METHOD) --vector-dim $(VECTOR_DIM) $(PROTOTYPE_ARGS) $(RACE_SCORE_ARGS) --top $(SNIPPET_TOP) --context-words $(CONTEXT_WORDS) --out $(SNIPPET_DIR) --progress
> touch $(SNIPPETS_STAMP)

$(REPORT_HTML) $(REPORT_STAMP): $(SNIPPET_DIR)/snippets.csv $(DRIFT_DIR)/drift_scores.csv $(STATE_DIR)/snippet-report.params | $(STATE_DIR)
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
heatmap: $(HEATMAP_PNG)
timeline: $(TIMELINE_PNG)
pipeline: detect
reports: snippet-report heatmap $(TIMELINE_TARGET)
.PHONY: ingest targets embed sketch detect events snippets snippet-report report heatmap timeline pipeline reports

sync-to-remote:
> $(RSYNC) $(RSYNC_REMOTE_FLAGS) $(RSYNC_EXCLUDES) ./ $(REMOTE_HOST):$(REMOTE_DIR)/
.PHONY: sync-to-remote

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

shell: $(CONTAINER_SIF)
> $(APPTAINER) shell $(GPU_FLAGS) $(CONTAINER_SIF)
.PHONY: shell

clean-reports:
> rm -rf $(REPORT_ROOT) $(STATE_DIR)/detect.* $(STATE_DIR)/events.* $(STATE_DIR)/snippets.* $(STATE_DIR)/snippet-report.* $(STATE_DIR)/heatmap.* $(STATE_DIR)/timeline.*
.PHONY: clean-reports

clean:
> rm -rf out
.PHONY: clean
