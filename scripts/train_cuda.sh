#!/usr/bin/env bash
# Train on a single GPU. Untested: this project was built and run on a laptop.
# The config it uses (configs/cuda.yaml) scales depth before width, on the
# reasoning that each IPA block is one round of geometric message passing, so
# a deeper trunk reasons over longer-range structure than a wider one.
set -euo pipefail

CONFIG=${CONFIG:-configs/cuda.yaml}
PY=${PY:-python}

nvidia-smi || { echo "no GPU visible; use 'make train' for the laptop config" >&2; exit 1; }

# Fetch and build are CPU- and network-bound, and are skipped if the cache
# already exists.
if [ ! -f data/processed/examples.pt ]; then
  $PY -m aidd.cli fetch --limit 2400
  $PY -m aidd.cli build
fi

$PY -m aidd.cli train --config "$CONFIG"
$PY -m aidd.cli bench --config "$CONFIG"

# Ablations, for the comparison table in REPORT.md.
$PY -m aidd.cli train --config configs/ablation_no_epitope.yaml --set train.device=cuda
$PY -m aidd.cli train --config configs/ablation_diffusion.yaml --set train.device=cuda
$PY -m aidd.cli bench --config "$CONFIG" \
  --compare no-epitope=runs/ablation_no_epitope/checkpoint.pt \
            diffusion=runs/ablation_diffusion/checkpoint.pt
