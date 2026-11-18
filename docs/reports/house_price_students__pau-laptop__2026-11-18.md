# Profile: house_price_students

- Host: `PortátilDePau`, Windows 11, 12th Gen Intel(R) Core(TM) i7-1255U (10 cores / 12 threads), RAM 16,055 MB, Python 3.12.16
- Run: 2026-11-18T18:59:48+01:00, mode `subprocess`, repetitions 1, data fingerprints on, thread cap none
- Workload env: `{'TAXI_READ_ROWS': '300000'}`

## Headline metrics

| metric                                             | value                               |
|----------------------------------------------------|-------------------------------------|
| trajectory wall time (sum of pipelines)            | 944.06s                             |
| pipelines (failed)                                 | 19 (0)                              |
| CPU utilization (cpu/wall)                         | 5.38                                |
| peak RAM, single pipeline (process / process tree) | 6,533 MB / 6,528 MB                 |
| best score (RMSE on log10(price))                  | 0.20545466394364875 (pipeline_10_1) |
| speedup vs baseline                                | n/a (no baseline given)             |
| predictive quality invariance / ranking preserved  | None / None                         |
| potential cache hit ratio (fingerprinted events)   |  54.3%                              |
| profiler overhead fraction                         |   0.0%                              |

## Where the time goes (stage breakdown)

| stage      | group                          | wall    | share  | cpu/wall | traced calls |
|------------|--------------------------------|---------|--------|----------|--------------|
| startup    | imports & startup              | 24.24s  |   2.6% |          | 0            |
| import     | imports & startup              | 38.88s  |   4.1% | 0.83     | 84           |
| io_read    | data loading / I/O             | 56.59s  |   6.0% | 4.39     | 19           |
| preprocess | cleaning & feature engineering | 337.34s |  35.7% | 1.04     | 17637        |
| split      | splitting / CV setup           | 0.50s   |   0.1% | 0.90     | 114          |
| train      | model training & prediction    | 464.01s |  49.2% | 9.04     | 65           |
| predict    | model training & prediction    | 22.11s  |   2.3% | 10.79    | 97           |
| evaluate   | model training & prediction    | 0.00s   |   0.0% |          | 0            |
| io_write   | data loading / I/O             | 0.00s   |   0.0% |          | 0            |

| stage group                    | wall    | share  |
|--------------------------------|---------|--------|
| model training & prediction    | 486.12s |  51.5% |
| cleaning & feature engineering | 337.34s |  35.7% |
| imports & startup              | 63.12s  |   6.7% |
| data loading / I/O             | 56.59s  |   6.0% |
| splitting / CV setup           | 0.50s   |   0.1% |

## Per-stage workload counters

| counter                                                   | value                   |
|-----------------------------------------------------------|-------------------------|
| files read / bytes on disk                                | 19 / 43,591 MB          |
| rows read / in-memory size of loaded frames               | 427,297,612 / 72,671 MB |
| OS read counters during I/O, lower bound (logical / disk) | 28 MB / 28 MB           |
| fit calls (train) / rows fitted                           | 8 / 2,472,647           |
| max features seen by a model                              | 78                      |
| predict calls / rows predicted                            | 43 / 3,971,568          |
| transformer fit / fit_transform / transform calls         | 0 / 0 / 0               |
| preprocess: explicit traced ops vs residual python/pandas | 259.74s vs 77.60s       |
| CV splitters created / folds                              | 19 / 95                 |

## Hottest operations (exclusive time, all pipelines)

| stage      | operation                        | calls | time    | share  | cpu/wall | pipelines |
|------------|----------------------------------|-------|---------|--------|----------|-----------|
| train      | lightgbm.train                   | 19    | 271.47s |  28.8% | 9.16     | 19        |
| preprocess | pandas.Series.map                | 2399  | 136.12s |  14.4% | 1.03     | 19        |
| train      | xgboost:XGBModel.fit             | 5     | 102.61s |  10.9% | 9.21     | 5         |
| train      | catboost:CatBoostRegressor.fit   | 3     | 89.93s  |   9.5% | 8.48     | 3         |
| preprocess | pandas.NDFrame.sample            | 19    | 61.20s  |   6.5% | 0.97     | 19        |
| io_read    | pandas.read_csv                  | 19    | 56.59s  |   6.0% | 4.39     | 19        |
| import     | import                           | 84    | 38.88s  |   4.1% | 0.83     | 19        |
| predict    | lightgbm:_InnerPredictor.predict | 27    | 20.57s  |   2.2% | 10.85    | 19        |
| preprocess | pandas.groupby.median            | 435   | 16.09s  |   1.7% | 0.99     | 19        |
| preprocess | pandas.groupby.sum               | 1193  | 15.89s  |   1.7% | 0.99     | 19        |
| preprocess | pandas.to_datetime               | 19    | 9.51s   |   1.0% | 0.99     | 19        |
| preprocess | pandas.str.upper                 | 133   | 6.55s   |   0.7% | 0.97     | 19        |
| preprocess | pandas.str.strip                 | 133   | 5.85s   |   0.6% | 0.99     | 19        |
| preprocess | pandas.NDFrame.copy              | 4129  | 3.42s   |   0.4% | 0.94     | 19        |
| predict    | xgboost:XGBModel.predict         | 10    | 1.24s   |   0.1% | 10.84    | 5         |
| preprocess | pandas.groupby.count             | 146   | 1.10s   |   0.1% | 0.85     | 15        |
| preprocess | pandas.groupby.first             | 59    | 0.83s   |   0.1% | 0.96     | 16        |
| preprocess | pandas.groupby.std               | 60    | 0.81s   |   0.1% | 1.05     | 5         |
| preprocess | pandas.NDFrame.astype            | 1465  | 0.71s   |   0.1% | 0.87     | 19        |
| preprocess | pandas.NDFrame.fillna            | 3127  | 0.58s   |   0.1% | 0.96     | 19        |

## Steps

| step | name                                                          | pipelines | sum     | max    | min    |
|------|---------------------------------------------------------------|-----------|---------|--------|--------|
| 1    | Detrended LightGBM baseline: leaf count                       | 3         | 104.14s | 38.21s | 29.05s |
| 2    | Bug fix: trend model string keys                              | 1         | 32.67s  | 32.67s | 32.67s |
| 3    | County macro trend and town encodings: encoding smoothing     | 3         | 116.85s | 46.31s | 32.75s |
| 4    | Bug fix: trend model prediction                               | 1         | 42.95s  | 42.95s | 42.95s |
| 5    | Historical relative price priors: training window             | 3         | 118.87s | 45.20s | 35.04s |
| 6    | LightGBM + CatBoost with momentum features: recency weighting | 3         | 209.48s | 70.85s | 69.11s |
| 7    | LightGBM + XGBoost blend                                      | 1         | 62.52s  | 62.52s | 62.52s |
| 8    | Disambiguated location keys                                   | 1         | 61.01s  | 61.01s | 61.01s |
| 9    | District trend slopes                                         | 1         | 61.91s  | 61.91s | 61.91s |
| 10   | Relative hedonic premium features                             | 1         | 75.64s  | 75.64s | 75.64s |
| 11   | Stationary features and town trend intercepts                 | 1         | 58.01s  | 58.01s | 58.01s |

## Reuse potential

| event | events | unique | duplicates | dup. time | share of trajectory | within step / across steps / same pipeline |
|-------|--------|--------|------------|-----------|---------------------|--------------------------------------------|
| read  | 19     | 1      | 18         | 49.69s    |   5.3%              | 2 / 16 / 0                                 |
| split | 19     | 12     | 7          | 0.00s     |   0.0%              | 6 / 1 / 0                                  |
| fit   | 8      | 8      | 0          | 0.00s     |   0.0%              | 0 / 0 / 0                                  |

- **Prefix cache upper bound:** 132.28s (14.0% of trajectory time) across 4 shared prefix nodes (deepest shared prefix: 2 events).
- **Warm workers** (no repeated interpreter start + imports): save up to 59.20s (6.3%).

### Static code overlap (AST)

| pair set          | pairs | mean shared prefix | mean statement similarity |
|-------------------|-------|--------------------|---------------------------|
| within_step       | 12    |  54.3%             |  98.8%                    |
| consecutive_steps | 28    |  13.3%             |  87.5%                    |
| all_pairs         | 171   |  11.2%             |  74.0%                    |

- 98.3% of all statements appear in more than one pipeline; 4 distinct import blocks for 19 pipelines.
- Functions shared verbatim: `eval_official_rmse` (19x), `compute_smoothed_means` (17x), `compute_official_rmse` (12x), `compute_official_rmse` (7x), `compute_hierarchical_target_encodings` (6x), `compute_hierarchical_target_encodings` (6x), `apply_hierarchical_encodings` (6x), `apply_hierarchical_encodings` (5x)
- Most frequent calls: `astype` 1171, `fillna` 571, `map` 503, `print` 379, `float` 325, `groupby` 296, `sum` 277, `to_numeric` 208, `to_dict` 178, `len` 173, `predict` 141, `compute_smoothed_means` 137, `maximum` 132, `get` 117, `zip` 115

## Inter-pipeline parallelism (projected from measured costs, step barriers)

| workers | makespan | projected speedup | worker idle fraction |
|---------|----------|-------------------|----------------------|
| 2       | 743.49s  | 1.27x             |  36.5%               |
| 4       | 595.29s  | 1.59x             |  60.4%               |
| 8       | 595.29s  | 1.59x             |  80.2%               |
| 12      | 595.29s  | 1.59x             |  86.8%               |

- Critical path 595.29s: at most 1.59x from parallel execution alone.

## Pipelines

| pipeline      | step | status | score               | wall   | ±     | peak RAM | cpu/wall | top stage  |
|---------------|------|--------|---------------------|--------|-------|----------|----------|------------|
| pipeline_1_1  | 1    | ok     | 0.22077351808547974 | 38.21s | 0.00s | 6,524 MB | 3.87     | preprocess |
| pipeline_1_2  | 1    | ok     | 0.22273261845111847 | 29.05s | 0.00s | 6,525 MB | 3.28     | preprocess |
| pipeline_1_3  | 1    | ok     | 0.2206760197877884  | 36.88s | 0.00s | 6,522 MB | 4.70     | preprocess |
| pipeline_2_1  | 2    | ok     | 0.22182220220565796 | 32.67s | 0.00s | 6,520 MB | 4.08     | preprocess |
| pipeline_3_1  | 3    | ok     | 0.22012652456760406 | 32.75s | 0.00s | 6,519 MB | 4.24     | preprocess |
| pipeline_3_2  | 3    | ok     | 0.22022221982479095 | 46.31s | 0.00s | 6,525 MB | 5.24     | train      |
| pipeline_3_3  | 3    | ok     | 0.2194526046514511  | 37.79s | 0.00s | 6,525 MB | 4.53     | train      |
| pipeline_4_1  | 4    | ok     | 0.21628491875789632 | 42.95s | 0.00s | 6,525 MB | 5.42     | train      |
| pipeline_5_1  | 5    | ok     | 0.2170994281296502  | 38.63s | 0.00s | 6,521 MB | 4.74     | preprocess |
| pipeline_5_2  | 5    | ok     | 0.21702377452549063 | 45.20s | 0.00s | 6,523 MB | 4.77     | preprocess |
| pipeline_5_3  | 5    | ok     | 0.2160819887975329  | 35.04s | 0.00s | 6,522 MB | 4.88     | preprocess |
| pipeline_6_1  | 6    | ok     | 0.2164252065279122  | 70.85s | 0.00s | 6,532 MB | 6.08     | train      |
| pipeline_6_2  | 6    | ok     | 0.21608649842403146 | 69.11s | 0.00s | 6,533 MB | 6.09     | train      |
| pipeline_6_3  | 6    | ok     | 0.21654943632641235 | 69.51s | 0.00s | 6,526 MB | 6.32     | train      |
| pipeline_7_1  | 7    | ok     | 0.21506255544289168 | 62.52s | 0.00s | 6,531 MB | 6.36     | train      |
| pipeline_8_1  | 8    | ok     | 0.21255780255834417 | 61.01s | 0.00s | 6,526 MB | 5.92     | train      |
| pipeline_9_1  | 9    | ok     | 0.2055273377390995  | 61.91s | 0.00s | 6,529 MB | 5.79     | train      |
| pipeline_10_1 | 10   | ok     | 0.20545466394364875 | 75.64s | 0.00s | 6,523 MB | 6.22     | train      |
| pipeline_11_1 | 11   | ok     | 0.20581336227006244 | 58.01s | 0.00s | 6,525 MB | 5.04     | train      |
