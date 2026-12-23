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

default: help
.PHONY: default

help:
> @printf '%s\n' \
>   'Run an analysis locally with: tracecc run runs/NAME.toml [--devices 0]' \
>   '' \
>   'Main targets:' \
>   '  make                          show this help' \
>   '  make remote-run REMOTE_HOST=HOST RUN=runs/x.toml   sync and start a run in tmux' \
>   '  make remote-sync REMOTE_HOST=HOST   sync code, rules/ and runs/ to the GPU server' \
>   '  make tmux-run RUN=runs/x.toml     server side: build the container, run in tmux' \
>   '  make container                build the Apptainer image' \
>   '  make shell                    open a shell in the container' \
>   '  make clean                    remove out/' \
>   '' \
>   'Parameters:' \
>   '  REMOTE_HOST=$(REMOTE_HOST) REMOTE_DIR=$(REMOTE_DIR)' \
>   '  REMOTE_CUDA_VISIBLE_DEVICES=$(REMOTE_CUDA_VISIBLE_DEVICES) MACHINE=$(MACHINE)' \
>   '' \
>   'Put persistent local overrides in .config.mk.'
.PHONY: help
