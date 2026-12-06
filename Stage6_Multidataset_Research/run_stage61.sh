#!/usr/bin/env bash
set -euo pipefail
# Run from the existing Stage6_Multidataset_Research directory.
if [[ ! -f train_raw_fusion.py || ! -f data/raw_windows_all.npz ]]; then
  echo 'Run inside Stage6_Multidataset_Research after building data/raw_windows_all.npz' >&2
  exit 1
fi
python -u stage61_sweep.py \
  --data data/raw_windows_all.npz \
  --out results/stage61_sweep \
  --architectures fusion,residual,multiscale \
  --losses weighted_bce,bce,focal \
  --seeds 42,123,2026,77,31415 \
  --epochs 60 \
  --patience 12 \
  --batch-size 16 \
  --threads 4 \
  --objective source_macro \
  --min-val-sensitivity 0.55 \
  --min-val-specificity 0.65 \
  --resume
