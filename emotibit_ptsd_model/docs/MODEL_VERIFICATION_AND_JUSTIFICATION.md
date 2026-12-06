# EmotiBit Multi-State Autonomic Hyperarousal Model — Verification, Validation & Engineering Justification

**Project:** `sdmay27-09` PTSD Detection Device (BAE Systems & American VetDogs)  
**Package:** `/home/sumedhs/SeniorDesign/emotibit_ptsd_model/`  
**Purpose:** Technical verification and validation dossier for external engineering evaluation (non-clinical prototype).

---

## 1. Engineering Scope, Regulatory Boundary & Proxy Justification

### 1.1 Why This Is an Engineering Prototype (Not a Medical Diagnostic)
Because the team does not hold Institutional Review Board (IRB) approval or FDA clearance for human-subject clinical PTSD trials, **no public dataset in this pipeline contains timestamped clinical PTSD episodes**, and **no clinical diagnostic claim is made**. Instead, this system is an **engineering prototype** designed for bench and controlled-partner evaluation (e.g., America's VetDogs / testing firm) that detects **motion-decoupled autonomic hyperarousal**—an observable physiological proxy for acute sympathetic activation—while rejecting normal rest and physical exertion.

### 1.2 Why a Naive "Stress-Only" Model Fails
The prior Stage 6/7 prototypes (`Stage6_Multidataset_Research`) trained binary `baseline vs. stress` classifiers on `60s` Empatica E4 windows (`64 Hz BVP / 32 Hz ACC`). That approach failed for three engineering reasons:
1. **Confounding Physical Exertion with Stress:** Elevated heart rate and movement occur during walking, cycling, or sprinting. Without an explicit `physical` activity state, an alert model fires continuously during everyday exertion.
2. **Device & Optical Gain Leakage:** Prior models used raw `std(PPG)/median(PPG)` or raw optical amplitude. Empatica E4 BVP is AC-coupled (`ac_dc_ratio = 1.000`), whereas raw optical green PPG (VitaStress `~0.031`, EmotiBit `~0.01–0.04`) has a large DC pedestal. Models trained on AC-coupled features misclassify across sensor hardware.
3. **Sample-Rate Mismatch & Excessive Latency:** Training at `64 Hz / 32 Hz` mismatches EmotiBit's native `25 Hz` BLE/Wi-Fi rate, and `60s` windows violate the `< 10s` onset responsiveness goal while forcing excessive radio/sensor runtime.

### 1.3 Multi-State Physiological Estimation Strategy
Using **178 participants (~63 hours of continuous recordings)** across five public cohorts resampled to EmotiBit-native rates (`25 Hz PPG/ACC`, `4 Hz EDA/TEMP`), the completed model estimates four operational states:

| Output State | Physiological Basis & Cohort Ground Truth | Dog Vest Action |
| :--- | :--- | :--- |
| **`INVALID_SIGNAL`** | `ppg_sqi < 0.45`, non-finite samples, flatline, or BLE/Wi-Fi packet gap `> 3.0 s` | **Suppress** (safety hold) |
| **`BASELINE`** | Resting, neutral, meditation, amusement, low-arousal control tasks | **Suppress** + slow causal baseline EMA update |
| **`PHYSICAL_ACTIVITY`** | Aerobic cycling, anaerobic sprints, structured movement (`P(physical)` dominant, or `acc_dyn >= 0.14 g` with `P(physical) >= 0.15`) | **Suppress** (exercise protection) |
| **`ELEVATED_AROUSAL`** | Elevated HR above personal resting baseline + suppressed vagal HRV (`RMSSD`/`SDNN`) + (Wi-Fi) phasic EDA SCR bursts/slope **not explained by physical motion** | **Trigger vest cue** after `k = 2` consecutive `5s` strides (`60s` cooldown) |

> **Engineering Estimation Bridge for Testing Firm:** Published wearable PTSD literature (e.g., Sadeghi et al., *PLOS ONE* 2022, cited in Design Doc §4.1.2) characterizes hyperarousal onset by sympathetic surges (elevated HR, suppressed HRV, electrodermal activation) occurring without commensurate physical exertion. Our cohorts supply exact ground-truth examples of **resting/amusement/meditation** (`WESAD`, `CATSA`, `INDUCED`, `VITASTRESS`, `UBFC-Phys`), **aerobic/anaerobic exertion** (`INDUCED` Aerobic + Anaerobic, `VITASTRESS` Physical), and **acute cognitive/socio-evaluative sympathetic stress** (`TSST`, `Stroop`, `TMCT`, `Logic`, `Sudoku`, `Public Speaking`). The model learns the separation boundary between exertion-driven cardiovascular elevation and sedentary autonomic arousal.

---

## 2. Architecture & Dual-Intake Design

Two synchronized intake pipelines share a common `W = 20 s` causal sliding ring buffer (`stride = 5 s`), signal-quality gate, causal personal resting-baseline calibrator (`30s` calm initialization + gated `EMA alpha = 0.02`), and hysteresis controller:

- **Intake A — EmotiBit BLE (`ble`):** `PPG_GREEN` (`25 Hz`) + `ACC_XYZ` (`25 Hz` in `g`). Extracts `17` device-invariant physiological & motion-decoupling features + `17` causal baseline-delta features (`34` total).
- **Intake B — EmotiBit Wi-Fi (`wifi`):** `PPG_GREEN` (`25 Hz`) + `ACC_XYZ` (`25 Hz`) + `EDA` (`15 Hz -> 4 Hz` anti-aliased) + `TEMP` (`7.5 Hz -> 4 Hz` anti-aliased). Adds `10` phasic/tonic EDA and skin-temperature trend features + `10` baseline deltas (`54` total).

For each intake mode, we trained and exported:
1. **`TinyPhysioMLP`** (`4,611` params BLE / `5,891` params Wi-Fi) — standardized physiological+delta MLP.
2. **`PhysioHGBT`** (HistGradientBoostingClassifier, 250 trees, max depth 5) — non-linear tabular classifier.
3. **`TinyPhysioTCN`** (`12,443` params BLE / `16,023` params Wi-Fi) — depthwise-separable 1D Temporal ConvNet on bandpass-normalized `25 Hz` waveforms (`PPG+ACC`, plus `4 Hz EDA+TEMP` in Wi-Fi) fused with physiological+delta features.
4. **`HybridBlend` (Recommended)** — `0.5 * P(PhysioHGBT) + 0.5 * P(TinyPhysioTCN)` with calibrated operating threshold.

---

## 3. Verification Results (Correctness & Safety Invariants)

Executed via `python3 -m emotibit_ptsd_model.verify_suite` (`Ran 5 tests in 0.756s — OK`):

| Test Case | Verified Invariant | Status |
| :--- | :--- | :--- |
| `test_feature_dimensions_and_finiteness` | Exact `17`-dim BLE / `27`-dim Wi-Fi base vectors, finite outputs, synthetic HR `69 bpm` recovered within `±3.5 bpm` at `25 Hz` | **PASS** |
| `test_quality_gate_rejects_flatline_nan_and_gap` | Flatline PPG, `NaN` corruption, and packet gaps `> 3.0 s` (`4.5 s` tested) return `INVALID_SIGNAL` with `trigger_vest=False` | **PASS** |
| `test_persistence_and_cooldown_safety` | Single-window spike does not trigger (`confirm=2`), calm resets counter, 2nd consecutive triggers once, 3rd blocked by `60s` cooldown, `PHYSICAL_ACTIVITY` suppresses alert | **PASS** |
| `test_ble_wire_packet_roundtrip` | Exact 20-byte `<BBHI3f` GATT notification encodes/decodes cleanly through `EmotiBit-BLE/decode.py` | **PASS** |
| `test_exported_artifacts_load_and_match` | All exported `.joblib` and TorchScript `.pt` artifacts load cleanly and return valid `(1, 3)` probabilities/logits | **PASS** |

---

## 4. Multi-Cohort Validation Results

### 4.1 Continuous Multi-Cohort Data Summary (`data_loader.py`)
All signals anti-alias resampled to EmotiBit rates (`25 Hz PPG/ACC`, `4 Hz EDA/TEMP`), `66 MB` compressed cache:

| Cohort | Subjects | Modalities Used | Baseline (min) | Physical (min) | Hyperarousal Proxy (min) |
| :--- | :---: | :--- | :---: | :---: | :---: |
| **WESAD** | 15 | PPG, ACC, EDA, TEMP | 573.2 *(base, amuse, med)* | — | 163.6 *(TSST)* |
| **PhysioNet Induced+Ex** | 36 | PPG, ACC, EDA, TEMP | 495.1 | 805.2 *(Aerobic + Anaerobic)* | 198.1 *(Stroop, TMCT, Opinion, Subtract)* |
| **CATSA** | 50 | PPG, ACC, EDA, TEMP | 138.8 | — | 419.3 *(Logic, Stroop, Sudoku)* |
| **VitaStress** | 21 | PPG, ACC, TEMP | 187.8 | 156.0 *(Physical)* | 187.1 *(Cognitive, Speaking)* |
| **UBFC-Phys** *(External)* | 56 | PPG, EDA | 328.7 *(T1 + Ctrl)* | — | 147.3 *(Test Speech + Math)* |

### 4.2 5-Fold Subject-Disjoint Cross-Validation (`W = 20 s`, `stride = 5 s`)

| Intake & Model | Subjects / Windows | 3-Class Balanced Acc | Hyperarousal ROC-AUC | Op Threshold | Hyper Recall @ Op | Hyper Precision @ Op | Base FPR @ Op | Physical FPR @ Op |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **BLE `TinyPhysioMLP`** | 118 / 36,027 | `0.7803` | `0.8467` | `0.72` | `0.4406` | `0.7229` | `0.0931` | `0.0292` |
| **BLE `PhysioHGBT`** | 118 / 36,027 | `0.7996` | `0.8640` | `0.74` | `0.4678` | `0.7022` | `0.1132` | `0.0287` |
| **BLE `TinyPhysioTCN`** | 118 / 36,027 | `0.7938` | `0.8680` | `0.78` | `0.5118` | `0.7247` | `0.1164` | `0.0203` |
| **BLE `HybridBlend`** | 118 / 36,027 | **`0.8206`** | **`0.8861`** | `0.67` | `0.5597` | `0.7326` | `0.1192` | **`0.0258`** |
| **Wi-Fi `TinyPhysioMLP`** | 99 / 30,457 | `0.8367` | `0.9017` | `0.69` | `0.6565` | `0.7640` | `0.1196` | `0.0129` |
| **Wi-Fi `PhysioHGBT`** | 99 / 30,457 | `0.8392` | `0.9191` | `0.80` | `0.6090` | `0.8001` | `0.0710` | `0.0372` |
| **Wi-Fi `TinyPhysioTCN`** | 99 / 30,457 | `0.8315` | `0.8933` | `0.70` | `0.6272` | `0.7567` | `0.1198` | `0.0116` |
| **Wi-Fi `HybridBlend`** | 99 / 30,457 | **`0.8481`** | **`0.9230`** | `0.58` | **`0.7120`** | **`0.7780`** | `0.1084` | `0.0296` |

### 4.3 Subtask & Activity Confusion Audit (`HybridBlend`)
- **Exercise rejection:**
  - `aerobic_cycling` (`8,666` windows): classified `PHYSICAL` **95.5%** (BLE) / **94.2%** (Wi-Fi); false operating alert **2.5%** (BLE) / **3.0%** (Wi-Fi).
  - `anaerobic_sprint` (`274` windows): classified `PHYSICAL` **99.3%** (BLE) / **96.7%** (Wi-Fi); false operating alert **0.4%** (BLE) / **1.8%** (Wi-Fi).
  - `VitaStress physical` (`1,610` windows): classified `PHYSICAL` **89.9%** (BLE); false operating alert **3.5%**.
- **Positive emotion / relaxation specificity (`WESAD`):**
  - `meditation`: false alert **4.9%** (BLE) / **2.3%** (Wi-Fi).
  - `amusement` (laughter/funny clips): false alert **12.6%** (BLE) / **4.5%** (Wi-Fi) — showing Wi-Fi EDA+TEMP helps distinguish joyful arousal from stress.
- **Post-stressor carryover note:** In `INDUCED`, `first_rest` and `second_rest` are 2-minute intervals immediately following Stroop/TMCT where autonomic recovery is incomplete (`op_alert_frac` 11.2% BLE / 17.8% Wi-Fi), driving most of the `10.7–12.6` false alerts/hr reported in the unsmoothed `2-of-2` session timeline audit (`episode_recall`: **69.5%** BLE / **71.0%** Wi-Fi, median confirm delay **10.0 s**).

### 4.4 Leave-One-Dataset-Out (LODO) & Zero-Shot External Cohort (`UBFC-Phys`)
- **LODO (`BLE`, 4 cohorts):**
  - Held-out `WESAD`: `bAcc = 0.7865`, `AUC = 0.5767`
  - Held-out `VITASTRESS`: `bAcc = 0.6744`, `AUC = 0.7372`
  - Held-out `INDUCED`: `bAcc = 0.6004`, `AUC = 0.6896` *(improved +0.325 AUC after removing device-specific optical DC ratio)*
  - Held-out `CATSA`: `bAcc = 0.6038`, `AUC = 0.6064`
- **LODO (`Wi-Fi`, 3 cohorts):**
  - Held-out `WESAD`: **`bAcc = 0.7688`, `AUC = 0.7391`**
  - Held-out `CATSA`: `bAcc = 0.5905`, `AUC = 0.6409`
  - Held-out `INDUCED`: `bAcc = 0.2328` *(expected structural limitation: `INDUCED` is the sole `Wi-Fi` cohort containing `physical`, leaving 0 training `physical` samples when held out).*
- **Zero-Shot External `UBFC-Phys` (`56` completely unseen subjects, `4,983` windows, `Wi-Fi HGBT` with stationary ACC proxy):**
  - Overall ROC-AUC: **`0.6807`**
  - Resting `rest_T1` (`1,512` windows): mean `P(hyperarousal) = 0.0230`, **`0.73%` false alert rate (`> 0.5`)**
  - Social speech stress `speech_stress_T2` (`805` windows): mean `P(hyperarousal) = 0.4659`, `47.8% > 0.5`

---

## 5. Known Limitations & Evaluation Protocol for Testing Firm

1. **No clinical PTSD ground truth:** Sensitivity and false-alarm rates on genuine PTSD flashbacks/nightmares/hypervigilance must be measured during authorized partner field trials or IRB-approved testing.
2. **Baseline calibration sensitivity:** The controller relies on a `20–30 s` initial calm baseline window (plus gated slow EMA updates). If worn initially during an active panic episode or vigorous exercise, personal baseline normalization will be skewed until calm rest is observed.
3. **Recommended Testing-Firm Bench & Controlled Protocol:**
   - Verify BLE GATT stream integrity (`EmotiBit-BLE/receive.py`) and disconnect timeout (`< 10 s`).
   - Run 4 controlled phases per tester: (a) 2 min seated rest calibration, (b) 3 min brisk walk/stairs (`PHYSICAL_ACTIVITY` check), (c) 2 min seated Stroop/mental arithmetic (`ELEVATED_AROUSAL` latency check), (d) sensor lift-off / gap (`INVALID_SIGNAL` check).
   - Recommended deployment threshold: `0.67` (BLE) and `0.68–0.75` (Wi-Fi) with `confirm_consecutive >= 2` and `cooldown >= 60 s`.
