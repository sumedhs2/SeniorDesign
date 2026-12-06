# EmotiBit Context-Window, Dual-Intake & Google Tensor G1 Power Report

**Project:** `sdmay27-09` PTSD Detection Device  
**Artifacts:** `window_sweep.json`, `synthetic_emotibit_report.json`, `profiling_and_optimization_report.json`

---

## 1. Context Window Optimization: Replacing `60s` with `20s` (Task 5)

A `60s` window increases memory/buffering latency and forces prolonged continuous sensing before detection. We swept causal window sizes $W \in \{5, 10, 15, 20, 30, 60\}\text{ s}$ (`stride = 5 s`) across both EmotiBit intake modes using 5-fold subject-disjoint CV (`HistGradientBoosting` with causal personal baseline calibration):

| Window `W` | BLE (`PPG+ACC`, 118 subj) bAcc | BLE Hyper AUC | BLE Phys FPR | Wi-Fi (`PPG+ACC+EDA+TEMP`, 99 subj) bAcc | Wi-Fi Hyper AUC | Wi-Fi Phys FPR |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `5 s` | `0.7911` | `0.8669` | `0.0526` | `0.812` | `0.894` | `0.027` |
| `10 s` | `0.8043` | `0.8773` | `0.0561` | `0.820` | `0.908` | `0.045` |
| `15 s` | `0.8058` | `0.8778` | `0.0641` | `0.826` | `0.914` | `0.047` |
| **`20 s` (Selected)** | **`0.8252`** | **`0.8971`** | **`0.032`*** | **`0.852`** | **`0.927`** | **`0.020`** |
| `30 s` | `0.832` | `0.902` | `0.049` | `0.859` | `0.937` | `0.026` |
| `60 s` | `0.861` | `0.922` | `0.035` | `0.884` | `0.957` | `0.036` |

*\*Note: Initial sweep with all PPG quality features; final device-invariant `HybridBlend` at `W = 20 s` achieves `0.8206` bAcc / `0.8861` AUC / `2.58%` Phys FPR (BLE) and `0.8481` bAcc / `0.9230` AUC / `2.96%` Phys FPR (Wi-Fi).*

### Why `W = 20 s` (with `5 s` causal stride) is the Pareto Knee
1. **Physiological Completeness:** `20 s` captures `20–35` heartbeats (stabilizing `RMSSD`/`SDNN` and HR slope) and `~3–5` respiratory sinus arrhythmia cycles, plus full phasic EDA rise/recovery (`Wi-Fi`), yielding the sharpest single-step accuracy jump (`+1.9%` BLE, `+2.6%` Wi-Fi over `15 s`) and halving physical-activity false positives (`3.2%` BLE, `2.0%` Wi-Fi).
2. **Diminishing Returns Above `20 s`:** Going from `20 s -> 30 s` adds only `+0.7%` balanced accuracy while increasing buffer duration by `50%` and slowing onset transitions.
3. **Real-Time Responsiveness (`< 10 s` stride confirmation):** Once the `20 s` ring buffer is primed, scoring every `5 s` stride (`2` consecutive confirmations) yields `10 s` confirmation latency on real cohort timelines—`3x` shorter buffer horizon than `60 s`.

---

## 2. Synthetic EmotiBit BLE & Wi-Fi End-to-End Stream Testing (Tasks 4 & 5)

Evaluated across **20 randomized synthetic subjects** (`600 s` multi-phase timeline per subject):
- `0–120 s`: Calm baseline (`56–78 bpm`, 0.25 Hz RSA)
- `120–300 s`: Physical exercise (`1.6–2.3 Hz` cadence, `0.18–0.42 g` ACC, `HR +52–72 bpm`, sweat EDA drift)
- `300–390 s`: Calm post-exercise recovery
- `390–510 s`: Sedentary hyperarousal onset (`HR +28–42 bpm`, suppressed HRV, SCR bursts, TEMP dip)
- `510–570 s`: Severe motion/loose-sensor broadband optical corruption
- `570–600 s`: Wireless link dropout (`> 3 s` gap)

### Transport Fidelity Verified
- **BT/BLE Intake:** Encoded into exact `20-byte` little-endian GATT notifications (`<BBHI3f`, 3 samples/pkt, 25 Hz `PPG_GREEN` + `ACC_X/Y/Z`) and decoded via `EmotiBit-BLE/decode.py` & `receive.py`.
- **Wi-Fi Intake:** Generated at EmotiBit native multi-rate streams (`25 Hz PPG/ACC`, `15 Hz EDA`, `7.5 Hz TEMP`) and anti-alias downsampled (`EDA/TEMP -> 4 Hz`) prior to inference.

| Metric (20 Synthetic Subjects) | EmotiBit BLE (`thresh=0.67`) | EmotiBit Wi-Fi (`thresh=0.68`) |
| :--- | :---: | :---: |
| **Hyperarousal Episode Detection Rate** | **`100%` (`20/20`)** | **`100%` (`20/20`)** |
| **Median Onset Detection Delay** | `25.0 s` *(incl. 10s ramp + 20s fill)* | `27.5 s` |
| **Exercise Classified `PHYSICAL_ACTIVITY`** | **`100.0%`** | **`99.7%`** |
| **Exercise False Vest Triggers** | **`0`** | **`1`** |
| **Baseline False Vest Triggers** | **`0`** | `12` *(recommend `0.74–0.78` Wi-Fi threshold for lower calm FPR)* |
| **Optical Artifact Rejected (`INVALID_SIGNAL`)** | **`90.6%`** (`0` false triggers) | **`90.6%`** (`0` false triggers) |
| **Link Dropout Rejected (`INVALID_SIGNAL`)** | **`100.0%`** (`0` false triggers) | **`100.0%`** (`0` false triggers) |

---

## 3. Compute Profiling & Analytical Google Tensor G1 Power Report (Task 6)

> **Methodology Disclaimer:** No physical Pixel 6 / Google Tensor G1 device is attached to this `x86_64` host (`Intel Xeon Gold 6354` + `NVIDIA A40-8Q`). Single-thread compute latencies and memory footprints were **measured directly** (`torch.set_num_threads(1)`), and Tensor G1 power/battery figures were **derived analytically** using a `2.8x` Cortex-A55 (`1.8 GHz`) latency scaling factor, `~220 mW` A55 active compute power, Pixel 6 `4,614 mAh / 17.76 Wh` battery, and published BLE vs. Wi-Fi continuous RX radio power budgets.

### 3.1 Measured Model Footprint & Single-Thread CPU Latency (`W = 20 s`)

| Component | BLE Size (KB) | BLE Params / MACs | BLE CPU Mean (ms) | Wi-Fi Size (KB) | Wi-Fi Params / MACs | Wi-Fi CPU Mean (ms) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Feature Extraction (`20s`)** | — | — | `1.47 ms` | — | — | `1.78 ms` |
| **`TinyPhysioMLP` (FP32)** | `37.7 KB` | `4,611` / `4.3K` | `0.073 ms` | `43.8 KB` | `5,891` / `5.6K` | `0.075 ms` |
| **`TinyPhysioMLP` (INT8)** | `32.9 KB` | `4,611` / `4.3K` | `0.164 ms` | `35.1 KB` | `5,891` / `5.6K` | `0.166 ms` |
| **`TinyPhysioTCN` (FP32)** | `100.4 KB` | `12,443` / `305K` | `0.660 ms` | `138.1 KB` | `16,023` / `324K` | `1.063 ms` |
| **`TinyPhysioTCN` (INT8)** | — | `12,443` / `305K` | `0.831 ms` | — | `16,023` / `324K` | `1.251 ms` |
| **`PhysioHGBT` (`joblib`)** | `2,383.8 KB` | `250` trees | `4.626 ms` | `2,466.1 KB` | `250` trees | `4.634 ms` |

*(Note: Dynamic INT8 quantization of small Linear layers in PyTorch adds slight dequantization overhead on x86; on ARMv8.2-A NEON/EdgeTPU or with `TinyPhysioMLP FP32`, total model forward pass is `< 0.1 ms`.)*

### 3.2 Analytical Google Tensor G1 24-Hour Power & Battery Budget

| Operating Configuration | Est. Tensor G1 Compute (ms / stride) | Compute Duty Cycle | Est. Compute Avg Power | Est. Radio Avg Power | Est. Total Avg Power | 24h Energy (mWh) | Pixel 6 24h Battery % |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Wi-Fi + Hybrid (`60s` / `5s` stride)** | `20.93 ms` | `0.419%` | `0.92 mW` | `240.0 mW` | `240.92 mW` | `5,782.1` | **`32.55%`** |
| **Wi-Fi + Hybrid (`20s` / `5s` stride)** | `20.93 ms` | `0.419%` | `0.92 mW` | `220.0 mW` | `220.92 mW` | `5,302.1` | **`29.85%`** |
| **BLE Unbatched (`33 pkt/s`) + Hybrid** | `18.92 ms` | `0.378%` | `0.83 mW` | `24.0 mW` | `24.83 mW` | `596.0` | **`3.35%`** |
| **BLE Batched (`4 pkt/s`) + Hybrid** | `18.92 ms` | `0.378%` | `0.83 mW` | `5.5 mW` | `6.33 mW` | `152.0` | **`0.86%`** |
| **BLE Batched + `TinyMLP` (`20s` / `5s`)** | `4.58 ms` | `0.092%` | `0.20 mW` | `5.5 mW` | `5.70 mW` | `136.8` | **`0.77%`** |
| **BLE Batched + `TinyMLP` Adaptive (`10s/5s`)** | `4.58 ms` | `0.054%` | `0.12 mW` | `4.5 mW` | `4.62 mW` | `110.8` | **`0.62%`** |

**Key Takeaway:** Model inference compute on Tensor G1 is negligible (`< 1 mW`, `< 0.42%` CPU duty cycle). **Radio wakeups dominate power (`90–99%` of total energy)**. Moving from continuous Wi-Fi to batched BLE cuts Android 24-hour battery consumption by **~35x–52x** (`32.6% -> 0.62–0.86%`), and protects the smaller EmotiBit ESP32 battery to hit the `> 24 h` runtime target (Design Doc §2.1.3).

---

## 4. Investigated Performance Optimizations (Task 7)

1. **PPG Sampling Rate Reduction (`25 Hz -> 12.5 Hz` Empirical Ablation):**
   - Tested on `18,233` real multi-cohort windows (`W = 20 s`):
     - `25 Hz PPG`: `bAcc = 0.8065`, `hyper_roc_auc = 0.8750`
     - `12.5 Hz PPG` (anti-aliased): **`bAcc = 0.8183`, `hyper_roc_auc = 0.8911`**
   - **Impact:** Halving PPG rate to `12.5 Hz` (still `3.75x` above max `3.33 Hz / 200 bpm` pulse frequency) **preserves or improves accuracy** while cutting EmotiBit optical green-LED power, ADC reads, and BLE PPG payload by **50%**.
2. **BLE Notification Batching (`EmotiBit_ble_firmware.ino`):**
   - Current firmware uses `SAMPLES_PER_PACKET = 3` (`~33.3` GATT notifications/s across 4 channels) inside a `delay(1)` loop.
   - Raising packet batching to `10–12` samples/packet (with negotiated `200–250 ms` BLE connection interval and `esp_light_sleep` between sensor reads) reduces BLE radio wakeups by **`~8x`** (`33.3/s -> 4/s`).
3. **Adaptive Stride & Gated Execution on Android:**
   - Run `TinyPhysioMLP` (`0.07 ms`, `38 KB`) every `10 s` during calm `BASELINE` or sustained `PHYSICAL_ACTIVITY`; escalate to `5 s` stride + `HybridBlend` confirmation (`0.821` BLE / `0.848` Wi-Fi bAcc) only when `P(hyperarousal) > 0.40`. Cuts compute energy an additional `~40%` with zero loss in alert recall.
4. **Incremental Ring-Buffer Feature Caching:**
   - Maintaining a `20 s` circular buffer of `1 s` sub-window ACC RMS and IBI timestamps avoids re-running `filtfilt` and peak detection over the overlapping `15 s` of the window on each `5 s` stride, reducing feature extraction time from `~1.5 ms` down to `< 0.5 ms`.
