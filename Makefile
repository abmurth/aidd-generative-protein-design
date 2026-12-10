# Targets are ordered the way you would run them.
PY := .venv/bin/python
CONFIG ?= configs/base.yaml

.PHONY: help venv install test smoke fetch build train bench sample ablations all clean

help:
	@grep -E '^[a-z-]+:.*?## .*$$' $(MAKEFILE_LIST) | awk 'BEGIN{FS=":.*?## "}{printf "  \033[36m%-12s\033[0m %s\n", $$1, $$2}'

venv: ## create the virtualenv (needs uv)
	uv venv --python 3.12

install: ## install the package and dev extras
	uv pip install -e ".[dev]"

test: ## run the test suite (no network, no downloaded data needed)
	$(PY) -m pytest tests/ -q

smoke: ## end-to-end run on a tiny config, to prove the pipeline works
	$(PY) -m pytest tests/test_pipeline.py -q

fetch: ## download antibody-antigen structures from the RCSB PDB (~1 GB)
	$(PY) -m aidd.cli fetch --limit 2400

build: ## parse, annotate, cluster and cache the dataset
	$(PY) -m aidd.cli build

train: ## train the structure model and sequence head
	$(PY) -m aidd.cli train --config $(CONFIG)

bench: ## score every method on the held-out test split
	$(PY) -m aidd.cli bench --config $(CONFIG)

sample: ## write a few designs as PDB files for visual inspection
	$(PY) -m aidd.cli sample --config $(CONFIG) --n-targets 3 --out runs/samples

ablations: ## train the two ablations and benchmark all three together
	$(PY) -m aidd.cli train --config configs/ablation_no_epitope.yaml
	$(PY) -m aidd.cli train --config configs/ablation_diffusion.yaml
	$(PY) -m aidd.cli bench --config $(CONFIG) \
		--compare no-epitope=runs/ablation_no_epitope/checkpoint.pt \
		          diffusion=runs/ablation_diffusion/checkpoint.pt

all: install test fetch build train bench ## the whole pipeline from scratch

clean: ## remove training outputs (keeps downloaded structures)
	rm -rf runs/ .pytest_cache/
