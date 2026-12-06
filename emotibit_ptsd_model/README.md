# Model development and validation

This folder contains the classifier used in Steady's pulse-and-motion experiments. The code extracts features relative to a resting baseline, combines a boosted-tree predictor with a small temporal network, and applies signal and timing gates before cueing.

- [Feature extraction](features.py), [neural architectures](models.py), and [cue controller](controller.py)
- [Subject-disjoint training and validation](train_and_validate.py)
- [Cross-study audit](real_accuracy_audit.py) and [window-size sweep](window_sweep.py)
- [Synthetic replay](synthetic_emotibit_test.py)
- [Verification report](docs/MODEL_VERIFICATION_AND_JUSTIFICATION.md) and [exported artifacts](results/exported/)

The reports distinguish research-dataset discrimination from live hardware behavior. Training requires data obtained separately under the dataset providers' terms. The synthetic replay uses the exported model artifacts.
