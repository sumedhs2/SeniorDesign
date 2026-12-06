# Stage 6 — Multi-dataset and GPU-ready physiological stress research

This package continues the **actual files** used in Stage 5, rather than pretending that another dataset or larger neural network automatically fixes generalization.

## SSH / A40-8Q: quickest safe workflow (updated)

Your NVIDIA-SMI output identifies an **A40-8Q virtual GPU with 8 GiB accessible memory**. The snapshot had ~5.9 GiB in use (including an existing Python process using ~5.6 GiB). You may have only ~2.3 GiB free until you stop **your own** unused notebook kernels. Use `nvidia-smi` immediately before training, and check process ownership before ending any process.

From the extracted Stage 6 folder on the remote SSH machine:

```bash
python -m pip install -r requirements.txt
python setup_stage6.py --search-root "$HOME" --build
# If your WESAD folder wasn't auto-detected:
python setup_stage6.py --wesad-dir /full/path/to/WESAD --build
# After checking that raw_windows_all.npz includes BOTH sources:
python train_raw_fusion.py --data data/raw_windows_all.npz \
  --epochs 40 --batch-size 8 --out results/raw_fusion_combined
```

The new `setup_stage6.py` will **reuse** the WESAD files already on your machine; only these 15 files are needed from it: `S2/S2.pkl`, `S3/S3.pkl`, ..., `S17/S17.pkl`, excluding `S12`. It **does not need** the huge `S*_respiban.txt`, raw E4 ZIP, questionnaires, or chest sensor files for this stage. The Stage 6 packaged feature benchmark and induced-only smoke test work even without raw WESAD.

The helper finds an already downloaded `wearable-device-dataset-1.0.1.zip` (under the search root up to six directory levels) or downloads the open-access **~70 MB ZIP** from the official PhysioNet URL. It never downloads the original **~2.5 GB WESAD** automatically unless you supply `--download-wesad` yourself. The optional WESAD mode downloads the original ZIP and extracts **only synchronized `.pkl` files**, skipping gigantic chest `.txt` files; ensure enough disk quota first (`df -h`, `quota -s` if enabled).

```bash
python setup_stage6.py --help
python download_public.py list
python download_public.py fetch vitastress
python download_public.py fetch catsa --max-mb 5000
```

**Important:** `download_public.py` downloads *additional research datasets*, but their readers are not yet wired into the Stage 6 CNN. `setup_stage6.py` handles the two datasets with verified Stage 6 loaders: WESAD and PhysioNet induced stress. If no WESAD is found, its output is induced-only and it will print a warning about that in the notebook.

### SSH training survives terminal disconnects

```bash
tmux new -s stress-train
python -u train_raw_fusion.py --data data/raw_windows_all.npz --epochs 40 --batch-size 8 --out results/raw_fusion_combined 2>&1 | tee train.log
# Detach with Ctrl+B, then D. Return with: tmux attach -t stress-train
```

Do not `kill -9` a GPU process unless it belongs to you and you have checked it is no longer needed. `nvidia-smi` lists the PIDs. `torch.cuda.is_available()` is the first CUDA health check inside the notebook. An 8 GiB allocation is sufficient for a small model when other GPU jobs are not consuming most of it.

## Status (verified in the supplied environment)

- Reused Stage 5's **434 WESAD 60-second labeled windows** and **139 induced-stress 60-second windows** (33 subjects).
- Converted WESAD Stage 2 accelerometer raw-count features to **g** (divide by 64) before pooling. The induced feature CSV is already in g.
- Reproduced the Stage 5 Random Forest group-CV score of **55.6% balanced accuracy** on held-out induced-stress subjects.
- Ran additional **CatBoost** and **HistGradientBoosting** feature models. Neither improved balanced accuracy.
- Built raw 60-second multisensor windows directly from the original induced-stress ZIP: **139 accepted, 0 rejected** (BVP 64Hz, EDA/TEMP 4Hz, ACC 32Hz).
- Executed a **4-branch 1D CNN** (PPG, EDA, TEMP, ACC), with group-separated train, validation, and test subjects, and a PyTorch CPU fallback. It is GPU-ready, but the 2-epoch smoke test only obtained **48.2% balanced accuracy** on its tiny, independently held-out induced-stress test subset. This is **NOT** a usable model or an estimate of a fully trained model's potential.
- No current dataset in the package has PTSD episode labels. All models classify experimental tasks.

These exploratory results cannot be promoted to a locked external-test result: Stage 5/6 research has already inspected and reused the same datasets. Reserve entirely new cohorts (e.g. VitaStress or CATSA) for forward validation *before* training on them.

## Install

```bash
python -m pip install -r requirements.txt
```

For PyTorch with the correct CUDA runtime, follow the official selector at https://pytorch.org/get-started/locally/. CPU works for a smoke test. `train_raw_fusion.py` automatically shows the visible GPU and accessible memory.

## Train immediately on the data we already have

```bash
python train_feature_benchmark.py --data data --out results
```

This trains RF, HistGradientBoosting, and (if installed) CatBoost, compares held-out participants using 5 GroupKFold folds for the induced cohort, and exports final **exploratory** research classifiers. The best held-subject score currently is only **55.6% balanced accuracy**—not the target 80% on external populations.

## Train a raw-signal 1D CNN

Use the public PhysioNet induced-stress ZIP already downloaded in Stage 5:

```bash
python build_raw_windows.py \
  --induced /path/to/wearable-device-dataset-1.0.1.zip \
  --out data/raw_windows.npz
python train_raw_fusion.py --data data/raw_windows.npz --epochs 40 --batch-size 16
```

**To add the WESAD participant raw files** once available:

```bash
python build_raw_windows.py \
  --wesad-dir /path/to/WESAD \
  --induced /path/to/wearable-device-dataset-1.0.1.zip \
  --out data/raw_windows_wesad_induced.npz
python train_raw_fusion.py --data data/raw_windows_wesad_induced.npz \
  --epochs 60 --batch-size 16
```

The WESAD tree must contain `S2/S2.pkl`, `S3/S3.pkl`, ..., `S17/S17.pkl` except S12. **Only load trusted original pickle archives**. We train from synchronized wrist streams and require each 60-second window to be wholly within baseline or experimental stress; condition 3 (amusement) is deliberately excluded from this **binary** iteration and should be separately evaluated later.

The raw model is a research baseline, NOT a production model or clinically validated PTSD detector. `build_raw_windows.py` uses Stage 5's verified induced-protocol label file; it does not guess boundaries from filename. If new datasets use different channels, rates, and annotations, their loaders must be audited before merging them. A 25Hz PPG stream does not magically acquire 64Hz information when upsampled.

## Download additional public datasets via Python

```bash
python download_public.py list
python download_public.py inspect vitastress
python download_public.py fetch vitastress
python download_public.py inspect catsa
python download_public.py fetch catsa --max-mb 5000
python download_public.py fetch qol
```

The metadata APIs are Zenodo / Figshare and the PhysioNet ZIP is the official link. Requires network access on your Jupyter machine (network downloads were **not** run in this sandbox). Downloads stream to `.part` before replacement; you still need to validate contents, protocol labels, checksums, subject overlap and licenses. The script intentionally does **not** auto-ingest the newly downloaded files until we can inspect their structures and map the labels accurately.

Other useful downloads:

- **VitaStress** (21 subjects, ~187.5MB) — https://zenodo.org/records/22206150 (physical activity separately labeled, CC BY-NC 4.0).
- **CATSA** (50 subjects) — https://doi.org/10.6084/m9.figshare.28690988.v1 (Empatica E4 wrist and cognitive tasks).
- **EmpaticaE4Stress** (29 subjects) — https://data.mendeley.com/datasets/kb42z77m2g/2 (E4 raw; check protocol alignment before labeling).
- **QoL_Stress** (66 subjects; small ~2.1MB ZIP) — https://physionet.org/content/qol-stress/1.0.0/ (HR, intermittent EDA/ECG, lab phase labels).
- **Mental Workload in Everyday Situations** (10 subjects, ~1.8GB) — https://zenodo.org/records/15681263 (controlled + office context; source code).
- **K-EmoCon** (32 subjects) — https://zenodo.org/records/3762962 (access permission required; emotion annotations).
- **UBFC-Phys** (56 subjects) — https://sites.google.com/view/ybenezeth/ubfc-phys (EEG-free BVP/EDA; avoid video; check access conditions).

## Main evaluation changes needed

1. **Stress vs exercise vs quiet baseline vs amusement:** don't silently label all non-stress states identically, and don't define high heart rate as PTSD.
2. **Cross-participant and cross-dataset evaluation:** group by participant; keep an entire unseen dataset to test deployment-level generalization.
3. **Sensor quality gate:** invalid PPG/EDA or device disconnection must yield an uncertain status, not a positive alert.
4. **Physiology:** add beat detection and heart-rate/IBI change features, EDA response peaks/tonic-phasic separation, accelerometry and personal baselines. Check PPG sampling rate limitations.
5. **Streaming:** 30/60s causal rings with a 5s update stride, then onset detection delay, false alerts/day and dog-vest cues. Offline classification latency is not onset detection latency.
6. **Clinical evidence:** PTSD-specific recognition needs consented, timestamped episodes reported/verified by the intended users and clinical review. A retrospective symptom score from E-DAIC is not a per-window event label.

## GPU note

The host A40 has 48GB physical VRAM, but an **A40-8Q virtual GPU allocation exposes 8 GiB**, as confirmed by the user's NVIDIA-SMI output. The training script checks visible GPU memory, not the host card's theoretical total. A tiny feature table does not benefit from deep GPU training; the raw 1D-CNN will benefit more once we have multiple labeled cohorts.

## Outputs and reproducibility

- `results/model_comparison.csv` — complete Stage 6 feature-model group-CV results.
- `results/held_subject_predictions.csv` — out-of-fold induced-cohort predictions.
- `results/*.joblib` — exploratory final refits, not clinical models.
- `results/raw_fusion_smoke/evaluation.json` — CPU software smoke-test result only.
- `data/raw_windows.npz` — raw 60-second windows from the user's uploaded PhysioNet archive, included only to make the notebook immediately runnable; for new datasets rerun builder.

Attribution: WESAD (Schmidt et al., 2018); Hongn et al., PhysioNet *Wearable Device Dataset from Induced Stress and Structured Exercise Sessions* v1.0.1 (2025), DOI 10.13026/he0v-tf17. Check original reuse conditions before release or use outside research.
