# Stage 6.3 — Physiological Features and Leave-One-Study-Out Validation

This add-on operates inside the existing `Stage6_Multidataset_Research` folder. No re-download of WESAD or CATSA, no CUDA reinstall, and no change to Stage 6.1 checkpoints.

## Setup

Unzip the add-on in `~/SeniorDesign/Stage6_Multidataset_Research`. Files are added; existing scripts are not overwritten.

Run:

```bash
python -m pip install scipy
python -m unittest test_stage63 -v
bash run_stage63.sh 2>&1 | tee results/stage63.log
```

The shell runner requires `data/raw_windows_all.npz` and `data/catsa_windows.npz`. It never merges all windows from the same subject across train and test. It uses the previously generated Stage 6 and CATSA datasets; VitaStress requires a separate verified adapter and is **not** used in this add-on.

## What changes

* Per-window EDA statistics and dynamics, temperature level and trend, acceleration movement/jerk, and BVP spectral pulse-periodicity proxy; BVP spectral frequency is **not** validated heart rate or HRV.
* Reserves **one labeled baseline window per subject** for calibration. That window is excluded from training/evaluation; other windows may be scored. This is a **supervised per-user setup requirement**, not passive unsupervised adaptation. Samples in the NPZ may not be chronological, so calibration uses the first baseline in file order.
* Tests absolute features, baseline-relative differences, and the combination.
* Trains logistic regression, ExtraTrees, and histogram gradient boosting (feature models using CPU; the A40 is not needed for this part). 3 sources × 3 feature modes × 3 algorithms × 2 seeds = 54 training runs.
* Leave-one-study-out experiments: hold out all subjects in CATSA, induced, or WESAD; train and select on the other two study sources. The held-out dataset is evaluated exactly once per fold using validation-selected configuration and threshold.
* Saves `results/stage63_domain/leave_one_dataset_out.json`, `validation_leaderboard.csv`, `heldout_predictions.csv`, and `manifest.json`.

## IMPORTANT LIMITATIONS

1. CATSA task phases (Stroop, Sudoku, Logic) are task labels, **not** verification of experienced stress. None of these data label PTSD events.
2. All three datasets were previously explored, so even source-holdout results are **exploratory** rather than fully untouched evaluation.
3. A known neutral calibration segment is **required for each new wearer**. For event inference, the system cannot require task labels after calibration.
4. This version does not yet implement a real-time phone/vest pipeline, true HRV, exercise class, or VitaStress adapter.
5. `--inputs` NPZ must contain at least three distinct `source` values and non-overlapping subject identifiers. Participants without any baseline windows are excluded and reported in the manifest (two participants in the existing induced-stress source). The script never invents a calibration signal.
6. Some source folds have very few baseline windows left after calibration (especially induced-stress). Those fold balanced accuracies are statistically unstable; the runner emits a warning. Do not report them as robust generalization estimates.

## Faster smoke test

```bash
python stage63_domain.py --inputs data/raw_windows_all.npz data/catsa_windows.npz --models logistic --modes delta --seeds 42 --out results/stage63_smoke
```

## Scientific next step

If per-user calibration improves leave-one-study-out results, evaluate on the **unseen VitaStress cohort** with independent exercise labels, and collect labeled user episodes for any PTSD-specific interpretation. If the external score remains near 50%, stop architecture tuning and audit study labels, sensor units, baseline protocol and annotations.
