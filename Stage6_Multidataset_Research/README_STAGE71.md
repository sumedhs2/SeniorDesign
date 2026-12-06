# Stage 7.1 — Physiological Pretraining Ablation

This add-on runs from `~/SeniorDesign/Stage6_Multidataset_Research`. It **does not move, rename, or redownload any dataset**. Your existing `WESAD`, CATSA, PhysioNet, and UBFC-Phys files stay where they are.

## Contents

- `dataset_paths.json`: single editable map of existing data locations.
- `stage71_config.py`: path verification. **No file changes**.
- `stage71_ablation.py`: controlled participant-group split experiment across the original **ResNet**, a small temporal **Transformer**, and **ResNet–Transformer hybrid**.
- `stage7_pipeline.py`: the original Stage 7 model/pretraining source, included to prevent missing imports.
- `stage61_sweep.py` and `train_raw_fusion.py`: model dependencies packaged together to avoid the previous missing-module failure. Existing copies can remain; back up any locally modified source files before overwriting.
- `vitastress_inspect.py`: read-only archive inspection; **not a VitaStress loader**. No VitaStress windows enter training until its real labels/rates are validated.
- `run_stage71.sh`: default checks and experiment launch.
- `test_stage71.py`: four repeatable tests.

## Installation

Windows PowerShell, from the folder containing the downloaded ZIP:

```powershell
scp Stage7_1_Pretraining_Ablation.zip sumedhs@cpre587-f26-04.ece.iastate.edu:~/SeniorDesign/Stage6_Multidataset_Research/
```

SSH:

```bash
cd ~/SeniorDesign/Stage6_Multidataset_Research
unzip -o Stage7_1_Pretraining_Ablation.zip
python -u stage71_config.py --config dataset_paths.json
python -m unittest test_stage71 -v
```

If source modules were modified since Stage 7, make backups before unpacking. `dataset_paths.json` defaults to the exact paths established in our conversation; inspect it if you moved anything.

## Run

```bash
mkdir -p results
bash run_stage71.sh 2>&1 | tee results/stage71_run.log
```

Default: hold out CATSA; 3 seeds (42, 123, 2026); 5 configurations per seed = **15 experiments**: scratch ResNet; scratch and pretrained Transformer; scratch and pretrained hybrid. Uses 25 masked-reconstruction pretraining epochs and 55 maximum supervised epochs with early stopping.

**Important:** The original Stage 7 ResNet implementation does *not* implement a self-supervised reconstruction head. The ResNet is therefore a **scratch baseline only**, not an SSL ablation. Scratch-versus-pretrained comparisons are controlled within Transformer and within hybrid, with identical subject splits and loss. ResNet vs hybrid architecture comparison is useful but is *not* a controlled comparison of SSL alone.

Other examples:

```bash
# Smoke test: 1 seed, 1 supervised epoch, no SSL
python -u stage71_ablation.py --config dataset_paths.json --seeds 42 --ssl-epochs 0 --epochs 1 --architectures residual --out results/stage71_smoke

# Repeatable longer run
python -u stage71_ablation.py --config dataset_paths.json --holdout CATSA --seeds 42,123,2026,7,99 --ssl-epochs 30 --epochs 75 --batch 12 --out results/stage71_catsa_long --resume

# Explore a different held-out study without contaminating it with supervised labels
python -u stage71_ablation.py --config dataset_paths.json --holdout WESAD --seeds 42,123,2026 --out results/stage71_wesad --resume
```

## Data handling and evaluation

- Existing labeled windows: `data/raw_windows_all.npz` and `data/catsa_windows.npz`.
- UBFC: only complete BVP+EDA pairs; incomplete trials are skipped, never relabeled. No exercise or PTSD labels are invented.
- During SSL, only the **training portion** of the labeled windows plus the independent unlabeled UBFC sensor pairs are used. The held-out dataset is excluded from SSL and supervised fitting.
- Participant-level splits are disjoint among train/validation/holdout. Threshold and early stopping use only validation participants.
- One seed changes both model initialization and train/validation subject selection; report means **and spread**, not just the highest score.
- `--resume` skips trials with a completed `report.json`. Trial settings are not hashed: **use a different `--out` folder when changing hyperparameters**, otherwise resuming may mix configurations.
- We have already examined CATSA in previous stages. CATSA performance is therefore **exploratory**, not an untouched independent validation result. Experimental task labels are not confirmed physiological stress episodes and certainly not PTSD episodes.

## Outputs

Look at:

```bash
cat results/stage71_catsa/aggregate.json
column -s, -t results/stage71_catsa/leaderboard.csv | head -25
cat results/stage71/vitastress_probe.json | head -90
```

Each trial has `model.pt`, `report.json`, held-out probabilities/subject IDs (`holdout_predictions.npz`), and pretrained trials have `ssl_checkpoint.pt`.

## VitaStress and the next integration step

The included scanner opens your existing `downloads/vitastress/VitaStress-v1.1.zip` and records its folder structure, actual file headers, and label file names without guessing. Send `results/stage71/vitastress_probe.json` (or the relevant sensor/annotation portions) so we can implement and verify an actual VitaStress adapter with physical-activity labels before including it in a trained model. An archive file sitting on the server is not automatically usable training data.

## Resource notes

The A40-8Q provides 8 GB VRAM, 8 vCPUs; this run uses batch size 12 and four Torch CPU threads. Your home directory is mounted over NFS; raw sensor downloads are small, but avoid rerunning bulk extraction unnecessarily. If the run is longer than one SSH session, start inside `tmux`.
