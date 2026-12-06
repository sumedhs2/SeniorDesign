# Earlier cross-study modeling experiments

I used this workspace to test how a stress model trained on one or more wearable datasets behaved on new participants and new studies. It covers window construction, feature-based and raw-signal baselines, and dataset holdouts that informed the later [Steady model](../emotibit_ptsd_model/).

| Work | Entry point |
| --- | --- |
| Data preparation and window construction | [setup_stage6.py](setup_stage6.py), [build_raw_windows.py](build_raw_windows.py) |
| Feature baseline and raw-signal fusion | [train_feature_benchmark.py](train_feature_benchmark.py), [train_raw_fusion.py](train_raw_fusion.py) |
| Domain-holdout experiments | [Stage 6.3 notes](README_STAGE63.md) |
| Training and ablation | [Stage 7 notes](README_STAGE7.md), [Stage 7.1 notes](README_STAGE71.md) |
| Later VitaStress experiments | [Stage 7.2](stage72_vitastress.py), [Stage 7.3](stage73_vitastress.py), [Stage 7.4](stage74_vitastress.py) |

Install the packages in [requirements.txt](requirements.txt) and run `python setup_stage6.py --help` to see the dataset options. Use participant-disjoint splits when comparing models. Use a whole-study holdout to test transfer between collection settings. The [results directory](results/) contains selected aggregate outputs.
