# CATSA CSV format notes

The CATSA v2 export uses named columns for BVP, EDA, temperature, and accelerometer axes. The standard Empatica export uses timestamp and sampling-rate rows. A loader needs to distinguish those formats before reshaping or resampling the data.

The CATSA headers do not carry explicit per-sample timestamps. The earlier experiment treated the first sample of each channel as co-timed and rejected recordings whose channel durations differed by more than three seconds. Treat alignment as an assumption when interpreting results.

The [later model loader](../emotibit_ptsd_model/data_loader.py) documents the data sources used by the shared Steady model.
