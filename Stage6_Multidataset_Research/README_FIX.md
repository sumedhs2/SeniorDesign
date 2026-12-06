# Stage 6.2 CATSA named-header fix

**Patch over the existing `Stage6_Multidataset_Research` directory.** You don't need to redownload CATSA or rebuild WESAD. It contains the replacement `stage62_catsa.py`, expanded tests, and a one-command runner. It does not contain the original `stage62_evaluate.py` or your dataset ZIPs; keep those existing files.

## Problem

The original parser assumed an Empatica E4 export starts with epoch-seconds and sample-rate rows. The CATSA v2 archive downloaded from Figshare instead has *named headers*, one per channel: `BVP`, `EDA`, `TEMP`, and `ACC_X,ACC_Y,ACC_Z`. The previously observed `Sub1/Baseline` rows confirm that format. The experiment documentation specifies BVP=64Hz, EDA=4Hz, TEMP=4Hz, ACC=32Hz and a 3-minute recording per condition. **The CATSA header-only CSVs omit explicit timestamps.** This loader assumes the first samples of each task-specific stream are co-timed, and rejects mismatched channel durations (>3 seconds). That assumption cannot be independently verified from CSV headers alone.

## Run

On your Windows workstation, transfer this ZIP to `~/SeniorDesign/Stage6_Multidataset_Research/`. In SSH:

```bash
cd ~/SeniorDesign/Stage6_Multidataset_Research
unzip -o Stage6_2_CATSA_Header_Fix.zip
bash run_stage62_catsa_fixed.sh
```

The runner executes the parser tests, builds valid 60-second nonoverlapping windows with a 10-second task-transition margin, and evaluates your **frozen** Stage 6.1 model without retraining or changing its threshold. New CATSA data must stay untouched until that first external evaluation is complete.

Check these outputs:

```bash
cat data/catsa_windows.summary.json
cat results/stage62_catsa_external/external_report.json
```

**Only after completing external evaluation**, if you decide to train using CATSA:

```bash
python stage62_catsa.py merge \
  --inputs data/raw_windows_all.npz data/catsa_windows.npz \
  --out data/raw_windows_wesad_induced_catsa.npz
```

Then you can use the Stage6.1 sweep command from `README_STAGE62.md` with the merged NPZ. No new packages are needed.

## Changes

- Accept exact CATSA named CSV headers; retain support for the original Empatica timestamp/rate preamble and legacy numeric-only files.
- Apply published rates, validate channel lengths within 3s and skip malformed sessions.
- Convert Empatica accelerometer **counts / 64** to g when raw counts are detected.
- Validate *all* sensor arrays before appending any, preventing partial-row corruption.
- Five local unit tests, including exact named-header regression and mismatch rejection.

These tests use **synthetic signals with the real observed header structure**. We do not have the university's actual `CATSA.zip` mounted locally, so this is not yet an end-to-end test against the actual downloaded archive.

### Limitations

- All stress labels are cognitive-task proxies and not clinically labeled PTSD events.
- Comparing CATSA data with a WESAD/induced checkpoint is meaningful exploratory cross-study evaluation, not clinical validation.
- The original archive may include broken participant streams; those should be reported as skips rather than imputed or fabricated.
- Study protocol: https://pmc.ncbi.nlm.nih.gov/articles/PMC12686876/
