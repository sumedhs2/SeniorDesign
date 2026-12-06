# Steady: Wearable sensing for a service-dog cue

Steady is an Iowa State University senior design project by Team sdmay27-09, in collaboration with America's VetDogs and BAE Systems. The prototype streams wearable signals to a phone, estimates physiological arousal, and is designed to cue a vibration actuator in a service dog's vest. [Official project and team page](https://sdmay27-09.sd.ece.iastate.edu/#teammembers)

## My part

I worked on the EmotiBit Bluetooth firmware, signal processing, and model evaluation. EmotiBit is the primary wearable. The live path uses 25 Hz green PPG and three-axis acceleration, which the Galaxy Watch 5 backup can also provide. I evaluated EDA and skin temperature in a separate multimodal model.

The live classifier combines resting-baseline features with a compact temporal convolutional network. It scores a 20-second window every five seconds. Signal quality, persistence, and cooldown determine whether the system can issue a cue.

## What the validation showed

The pulse-and-motion model reached **82.1% three-class balanced accuracy** and **0.886 ROC-AUC** for elevated arousal in subject-disjoint cross-validation across 118 participants. Mean binary balanced accuracy fell to **61.6%** when each study was held out in turn. The drop informed which signals we kept in the live model. These are research-task results from a non-diagnostic prototype.

## Explore the project

- [EmotiBit BLE firmware and receiver](EmotiBit-BLE/)
- [Model verification report](emotibit_ptsd_model/docs/MODEL_VERIFICATION_AND_JUSTIFICATION.md)
- [Training and inference code](emotibit_ptsd_model/)
- [Earlier cross-study experiments](Stage6_Multidataset_Research/)
- [Portable assistance model](assistance_model/)

Run the packet simulation and the earlier portable model with:

```sh
python EmotiBit-BLE/receive.py --simulate
python assistance_model/demo.py
```

The [firmware build guide](EmotiBit-BLE/README.md) describes the ESP32 target and the BLE packet format. The upstream EmotiBit revision and license are documented with the firmware.
