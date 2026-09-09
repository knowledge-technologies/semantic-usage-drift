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
include make/multilingual.mk

default: help
.PHONY: default

help:
> @printf '%s\n' \
>   'Main targets:' \
>   '  make                show this help' \
>   '  make run-remote-preprocess' \
>   '                      sync code to remote, build preprocessing container, start tmux run' \
>   '  make remote-preprocess' \
>   '                      remote-side target: build container and start tmux' \
>   '  make ml-cleaned     clean multilingual shards into one Parquet file' \
>   '  make ml-index       ingest and index existing cleaned Parquet into DuckDB' \
>   '  make ml-embed       embed existing indexed DuckDB occurrences' \
>   '  make ml-dedup       suppress near-duplicate occurrence embeddings' \
>   '  make ml-report      generate a sense report from deduplicated embeddings' \
>   '  make ml-run         clean, ingest, index, embed, deduplicate, and report' \
>   '  make ml-report-only regenerate sense report from existing DuckDB' \
>   '' \
>   'Common parameters:' \
>   '  ML_SENSE_RANKING_BIN=quarter ML_SENSE_MAX_SAMPLE=30000' \
>   '  ML_SENSE_CONTEXT_WORDS=10 ML_SENSE_NULL_PERMUTATIONS=100' \
>   '  ML_EMBED_THREADS=32 ML_EMBEDDING_DEVICES=0' \
>   '' \
>   'Put persistent local overrides in .config.mk.'
.PHONY: help
