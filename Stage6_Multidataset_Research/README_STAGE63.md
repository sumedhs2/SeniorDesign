# Stage 6.3: Physiological features across studies

This experiment asks whether features estimated from pulse and motion transfer to a study with a different collection setup. [stage63_domain.py](stage63_domain.py) implements the evaluation. The [Stage 6.3 runner](run_stage63.sh) passes the data and output settings to it.

Install [requirements.txt](requirements.txt), point the runner at the prepared course datasets, and run the synthetic checks first:

```sh
python -m unittest test_stage63 -v
bash run_stage63.sh
```

Keep results grouped by the held-out study. For the later evaluation with the live input set, see the [model verification report](../emotibit_ptsd_model/docs/MODEL_VERIFICATION_AND_JUSTIFICATION.md).
