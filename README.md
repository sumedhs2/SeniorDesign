# Steady | Wearable Assistance Cue

**Iowa State University Senior Design · Team sdmay27-09 · Sumedh Singh**

Steady explores whether wearable pulse and motion signals can cue a trained service dog to assist a veteran experiencing elevated arousal. The team project pairs a human wearable with a vibration actuator in the dog's vest. Iowa State's project page describes the collaboration with America's VetDogs and BAE Systems.

[Official project website and team](https://sdmay27-09.sd.ece.iastate.edu/#teammembers)

## My contributions

- **EmotiBit BLE firmware and tools.** Adapted the ESP32 firmware to stream green photoplethysmography (PPG) and three-axis acceleration. Built a Python receiver and a simulated packet source to exercise the transport.
- **Signal processing and edge inference.** Built a hybrid classifier combining calibrated physiological features and a compact temporal convolutional network. It evaluates 20-second windows every five seconds and uses a signal-quality gate, persistence, and cooldown to control cueing.
- **Validation across studies.** Compared pulse and motion with a multimodal EmotiBit lab configuration that adds electrodermal activity and skin temperature. Used subject-disjoint folds and whole-study holdouts to measure transfer across collection conditions.

## Results

The shared PPG and motion model reached **82.1% three-class balanced accuracy** and **0.886 elevated-arousal ROC-AUC** in subject-disjoint cross-validation on 118 participants. Strict leave-one-dataset-out performance was **61.6% mean binary balanced accuracy**. These are research-task results for a non-diagnostic prototype. The model verification report covers the datasets, operating thresholds, and limitations.

## Repository guide

| Directory | Contents |
| --- | --- |
| [EmotiBit-BLE](EmotiBit-BLE/) | Firmware snapshot, BLE decoder, receiver, and build instructions |
| [emotibit_ptsd_model](emotibit_ptsd_model/) | Training, feature extraction, model artifacts, and [validation write-up](emotibit_ptsd_model/docs/MODEL_VERIFICATION_AND_JUSTIFICATION.md) |
| [Stage6_Multidataset_Research](Stage6_Multidataset_Research/) | Earlier model experiments and selected aggregate results |
| [assistance_model](assistance_model/) | Earlier portable model and synthetic demonstration |

## Run the demos

From the repository root, run the Python receiver simulation and portable model demonstration.

```sh
python EmotiBit-BLE/receive.py --simulate
python assistance_model/demo.py
```

Use the [firmware README](EmotiBit-BLE/README.md) for hardware build instructions. The upstream EmotiBit firmware license and revision are preserved in the firmware directory and UPSTREAM_COMMIT file.
