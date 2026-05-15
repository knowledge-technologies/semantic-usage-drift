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
.DEFAULT_GOAL := default

-include .config.mk

include make/common.mk
include make/social_services.mk
include make/multilingual.mk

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
>   '  make ml-run         ingest, index, embed, sense report from cleaned Parquet' \
>   '  make ml-report-only regenerate sense report from existing DuckDB' \
>   '  make ml-snippet-report-only' \
>   '                      compatibility alias for the multilingual sense report' \
>   '  make pipeline       ingest, targets, embed, sketch, detect' \
>   '  make reports        full pipeline plus events, snippets, val HTML report, heatmap' \
>   '  make timeline TIMELINE_CONCEPT=val' \
>   '  make embed-remote   run ingest, targets, embed remotely, then sync DB back' \
>   '  make run-remote     sync, run reports remotely, sync DB/reports back' \
>   '' \
>   'Common parameters:' \
>   '  REPORT_CONCEPT=val TOP_PERIODS=20 PERIOD_SELECTION=auto TOP_SNIPPETS=5' \
>   '  WINDOW=30D,6M,2Y WINDOW_STEP=1D MIN_SUPPORT=10 BASELINE=adjacent' \
>   '  ML_SENSE_RANKING_BIN=quarter ML_SENSE_MAX_SAMPLE=30000' \
>   '  ML_SENSE_CONTEXT_WORDS=10 ML_SENSE_NULL_PERMUTATIONS=100' \
>   '  ML_EMBED_THREADS=32 ML_DEDUP_WORKERS=0 ML_DEDUP_MIN_OCCURRENCES=1000' \
>   '  EVENT_WINDOW=7D EVENT_WINDOW_STEP=1D EVENT_MIN_SUPPORT=1' \
>   '  VECTOR_DIM=32 PRECISION=float16' \
>   '' \
>   'Put persistent local overrides in .config.mk.'
.PHONY: help
