# Stage 7.1: Pretraining ablation

This experiment compares a ResNet, a temporal Transformer, and a hybrid under the same participant-grouped evaluation. The main question is whether masked-patch pretraining improves results when the downstream task and split stay fixed.

- [Experiment implementation](stage71_ablation.py)
- [Path configuration](stage71_config.py)
- [Runner](run_stage71.sh) and [tests](test_stage71.py)

Set paths for the locally available datasets before running the experiment. Use `python -m unittest test_stage71 -v` to check the experiment helpers. Keep the split and downstream settings fixed when comparing pretrained and supervised runs.
