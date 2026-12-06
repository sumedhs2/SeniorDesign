#!/usr/bin/env bash
set -euo pipefail
mkdir -p results
python -u stage71_config.py --config dataset_paths.json
python -m unittest test_stage71 -v
python -u vitastress_inspect.py downloads/vitastress/VitaStress-v1.1.zip --out results/stage71/vitastress_probe.json
python -u stage71_ablation.py --config dataset_paths.json --holdout CATSA --seeds 42,123,2026 --ssl-epochs 25 --epochs 55 --batch 12 --threads 4 --out results/stage71_catsa --resume
