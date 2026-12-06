# Stage 7: Raw-signal network experiments

[stage7_pipeline.py](stage7_pipeline.py) compares temporal convolutional, Transformer, and hybrid feature extractors. The experiment includes masked-patch pretraining followed by supervised fine-tuning. Participant grouping keeps windows from the same person together when evaluating the model.

Use [run_stage71.sh](run_stage71.sh) for the later controlled ablation, or inspect the [Stage 7.1 notes](README_STAGE71.md) for the evaluation setup. Research datasets are obtained separately from their providers. The [data preparation overview](README.md) lists the entry points.
