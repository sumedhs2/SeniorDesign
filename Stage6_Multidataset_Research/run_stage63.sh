#!/usr/bin/env bash
set -euo pipefail
mkdir -p results
for p in data/raw_windows_all.npz data/catsa_windows.npz; do
  if [[ ! -f "$p" ]]; then echo "Missing $p — build the Stage 6/CATSA windows first" >&2; exit 1; fi
done
python stage63_domain.py \
  --inputs data/raw_windows_all.npz data/catsa_windows.npz \
  --models logistic,extra_trees,hist_gb \
  --modes absolute,delta,hybrid \
  --seeds 42,123 \
  --out results/stage63_domain
