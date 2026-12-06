# Stage 7 — physiological ResNet / Transformer / hybrid (research prototype)

**Current capabilities:** End-to-end grouped validation, independent study holdout, masked-patch self-supervised pretraining, fine-tuning, checkpoint export, sensor-only partial UBFC loader, and comparison with the established Stage 6.1 ResidualFusion network. The code does **not** diagnose PTSD or identify PTSD episodes.

## A. Keep IEEE downloads safe (Windows PowerShell)

Replace your previous `ubfc_firefox_download.py` with the included `ubfc_firefox_download_stage7.py` on your Windows PC. You can run it from Downloads; the default destination is your existing mapped drive:

```powershell
py .\ubfc_firefox_download_stage7.py --all --max-new 30 --delay 3
```

Log into IEEE normally in the opened Firefox window. Existing valid files are skipped. HTTP 429, 401, or 403 **stops the run immediately**; if IEEE sends `Retry-After`, the tool reports it, but does not automatically retry around rate limits. Do not restart until IEEE permits further requests. `--max-new 30` caps new files in any one run; it is not permission to exceed provider rate limits. The manifest is `download_manifest_stage7.csv`. No `.avi` or `.zip` URLs are generated. This uses your authorized session only; never share browser cookies or password.

The new downloader does not require moving or modifying the 278 successfully downloaded files. The existing 278 are sufficient to start Stage 7 SSL experiments.

## B. Install to existing SSH project

From Windows PowerShell, where you saved `Stage7_Physio_Research_Addon.zip`:

```powershell
scp Stage7_Physio_Research_Addon.zip sumedhs@cpre587-f26-04.ece.iastate.edu:~/SeniorDesign/Stage6_Multidataset_Research/
```

SSH:

```bash
cd ~/SeniorDesign/Stage6_Multidataset_Research
unzip -o Stage7_Physio_Research_Addon.zip
python -m unittest test_stage7 -v
```

Requires your existing environment with `numpy`, `torch`, `scikit-learn`, `playwright` only for the Windows downloader, and the Stage 6 files `stage61_sweep.py` and `train_raw_fusion.py`. The Stage 7 Linux training program itself does **not** need Playwright.

## C. Verify input files

```bash
ls -lh data/raw_windows_all.npz data/catsa_windows.npz
find ~/SeniorDesign/datasets/raw/ubfc_phys -type f \( -iname 'bvp*.csv' -o -iname 'eda*.csv' \) | wc -l
```

Use the **existing Stage 6** `.npz` feature arrays, which contain `BVP, EDA, TEMP, ACC, target, subject, source`. The existing 573-window WESAD+induced archive and 395-window CATSA archive can be supplied together. The program refuses unexpected shapes and duplicated source/subject collisions in split membership.

## D. Three-way architecture benchmark, external CATSA

```bash
python -u stage7_pipeline.py \
  --labeled data/raw_windows_all.npz data/catsa_windows.npz \
  --ubfc ~/SeniorDesign/datasets/raw/ubfc_phys \
  --holdout CATSA \
  --models residual,transformer,hybrid \
  --pretrain-epochs 8 \
  --epochs 45 --batch-size 12 --patience 10 \
  --seed 42 --loss focal \
  --out results/stage7_catsa_holdout \
  2>&1 | tee results/stage7_training.log
```

Models:
- `residual`: same Stage 6.1 **ResidualFusion** network architecture, retrained on the new specified subject splits, **not** the original checkpoint. Uses focal loss by default.
- `transformer`: 60 one-second patches, 64-dimensional embeddings, 4 attention heads, two attention layers; the 60-second stream is preserved.
- `hybrid`: residual temporal 1D convolution blocks plus the same attention encoder.
- New Transformer/hybrid train masked-patch reconstruction on **only the supervised training subset plus whatever complete paired UBFC BVP/EDA task recordings are already downloaded**. UBFC gets `presence=[1,1,0,0]`: missing temperature and acceleration are *masked*, never fabricated. The supervised labels are **never** inferred from UBFC tasks.
- The selected holdout source is *never* used for pretraining, fitting, or threshold selection. A separate subject-held-out validation subset selects stopping and decision threshold. This is an exploratory domain holdout, not a new untouched evaluation because CATSA was examined previously.
- Pretraining checkpoint `hybrid_ssl.pt`, fine-tuned checkpoint `hybrid_supervised.pt`, JSON metrics, and split participant IDs are saved under the selected output folder.

If UBFC is incomplete, its loader uses only complete BVP+EDA file pairs, and prints skipped pairs. Run without `--ubfc` if needed; it will still do masked reconstruction on training split physiological data. Run `--skip-pretrain` to compare scratch-trained Transformer and hybrid models. No UBFC data is added to the supervised classifier directly.

To test a different study holdout **without changing labels**:

```bash
python -u stage7_pipeline.py \
  --labeled data/raw_windows_all.npz data/catsa_windows.npz \
  --ubfc ~/SeniorDesign/datasets/raw/ubfc_phys \
  --holdout WESAD --models residual,transformer,hybrid \
  --pretrain-epochs 8 --epochs 45 --batch-size 12 \
  --out results/stage7_wesad_holdout
```

## E. Other datasets

We do **not** silently merge the VitaStress ZIP or the old exam-stress, exercise, and E-DAIC interview datasets. Their signal layout/labels are different or incomplete. The included `probe_archives.py` reports the actual ZIP structure **without extracting anything**:

```bash
python probe_archives.py downloads/vitastress/VitaStress-v1.1.zip
```

We need that report before implementing a trustworthy VitaStress ingestion adapter. E-DAIC is **not** a wearable-physiology dataset; keep its interview/PTSD symptom scores separate from stress-task labels and the primary pretraining corpus.

## Interpreting metrics

The previous CATSA model classified ~50% balanced accuracy. New model scores must be evaluated at one *validation-chosen* threshold, with sensitivity, specificity and ROC AUC shown separately. Exercise and voluntary cognitive workload are not PTSD episodes. Watch for dataset-specific patterns and task-label mismatch. Do not turn retrospective window sensitivity into real-world false-alerts/day estimates.

For additional reliability, run multiple `--seed` values, but do not repeatedly optimize architecture based on the same holdout. Reserve a genuinely independent study for the final evaluation.

## F. E-DAIC manifest (separate research track)

The E-DAIC site currently lists participant `.tar.gz` interview archives under `/data`; these are large and not directly useful for the primary wearable classifier. Rather than clicking all of them, run:

```bash
python edaic_manifest.py --out datasets/manifests/edaic
python edaic_manifest.py --out datasets/manifests/edaic --download-small-files
```

This creates a URL manifest and optionally downloads only small CSV/TXT labels and metadata. **It never downloads participant `.tar.gz` archives**, and does not attempt to map interview PTSD questionnaire scores to wearable events. Some links may require access authorization; comply with the dataset's data-use conditions.
