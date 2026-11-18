# Profile: spaceship_titanic_students

- Host: `PortátilDePau`, Windows 11, 12th Gen Intel(R) Core(TM) i7-1255U (10 cores / 12 threads), RAM 16,055 MB, Python 3.12.16
- Run: 2026-11-18T17:30:00+01:00, mode `subprocess`, repetitions 1, data fingerprints on, thread cap none
- Workload env: `{'TAXI_READ_ROWS': '300000'}`

## Headline metrics

| metric                                             | value                             |
|----------------------------------------------------|-----------------------------------|
| trajectory wall time (sum of pipelines)            | 168.80s                           |
| pipelines (failed)                                 | 25 (0)                            |
| CPU utilization (cpu/wall)                         | 1.48                              |
| peak RAM, single pipeline (process / process tree) | 227 MB / 228 MB                   |
| best score (pooled out-of-fold accuracy)           | 0.8126078453928448 (pipeline_4_3) |
| speedup vs baseline                                | n/a (no baseline given)           |
| predictive quality invariance / ranking preserved  | None / None                       |
| potential cache hit ratio (fingerprinted events)   |  79.7%                            |
| profiler overhead fraction                         |   1.8%                            |

## Where the time goes (stage breakdown)

| stage      | group                          | wall   | share  | cpu/wall | traced calls |
|------------|--------------------------------|--------|--------|----------|--------------|
| startup    | imports & startup              | 18.22s |  10.8% |          | 0            |
| import     | imports & startup              | 55.40s |  32.8% | 0.89     | 252          |
| io_read    | data loading / I/O             | 0.50s  |   0.3% | 0.96     | 50           |
| preprocess | cleaning & feature engineering | 26.37s |  15.6% | 1.75     | 321559       |
| split      | splitting / CV setup           | 0.07s  |   0.0% | 1.30     | 100          |
| train      | model training & prediction    | 59.21s |  35.1% | 2.25     | 198          |
| predict    | model training & prediction    | 5.19s  |   3.1% | 2.07     | 11922        |
| evaluate   | model training & prediction    | 0.15s  |   0.1% | 1.45     | 100          |
| io_write   | data loading / I/O             | 1.28s  |   0.8% | 1.27     | 50           |

| stage group                    | wall   | share  |
|--------------------------------|--------|--------|
| imports & startup              | 73.62s |  43.6% |
| model training & prediction    | 64.56s |  38.2% |
| cleaning & feature engineering | 26.37s |  15.6% |
| data loading / I/O             | 1.79s  |   1.1% |
| splitting / CV setup           | 0.07s  |   0.0% |

## Per-stage workload counters

| counter                                                   | value              |
|-----------------------------------------------------------|--------------------|
| files read / bytes on disk                                | 50 / 28 MB         |
| rows read / in-memory size of loaded frames               | 324,250 / 46 MB    |
| OS read counters during I/O, lower bound (logical / disk) | 30 MB / 30 MB      |
| fit calls (train) / rows fitted                           | 117 / 678,054      |
| max features seen by a model                              | 76                 |
| predict calls / rows predicted                            | 11886 / 42,639,044 |
| transformer fit / fit_transform / transform calls         | 345 / 399 / 1017   |
| preprocess: explicit traced ops vs residual python/pandas | 23.68s vs 2.69s    |
| CV splitters created / folds                              | 25 / 75            |

## Hottest operations (exclusive time, all pipelines)

| stage      | operation                                    | calls  | time   | share  | cpu/wall | pipelines |
|------------|----------------------------------------------|--------|--------|--------|----------|-----------|
| import     | import                                       | 252    | 55.40s |  32.8% | 0.89     | 25        |
| train      | sklearn:BaseForest.fit                       | 27     | 29.18s |  17.3% | 0.98     | 9         |
| train      | sklearn:BaseHistGradientBoosting.fit         | 27     | 14.14s |   8.4% | 6.11     | 9         |
| train      | catboost:CatBoostClassifier.fit              | 6      | 7.48s  |   4.4% | 0.95     | 2         |
| preprocess | pandas.DataFrame.apply                       | 25     | 4.60s  |   2.7% | 0.98     | 25        |
| preprocess | pandas.to_numeric                            | 316775 | 3.70s  |   2.2% | 0.93     | 25        |
| train      | xgboost:XGBClassifier.fit                    | 6      | 3.13s  |   1.9% | 1.72     | 2         |
| preprocess | sklearn:OrdinalEncoder.transform             | 216    | 2.76s  |   1.6% | 2.70     | 16        |
| predict    | sklearn:DecisionTreeClassifier.predict_proba | 5760   | 2.66s  |   1.6% | 0.94     | 9         |
| train      | sklearn:LogisticRegression.fit               | 39     | 2.18s  |   1.3% | 0.93     | 13        |
| preprocess | pandas.Series.apply                          | 544    | 2.08s  |   1.2% | 1.10     | 25        |
| preprocess | sklearn:SimpleImputer.fit                    | 111    | 1.97s  |   1.2% | 2.93     | 25        |
| preprocess | pandas.Series.map                            | 263    | 1.71s  |   1.0% | 0.89     | 25        |
| train      | lightgbm:LGBMModel.fit                       | 6      | 1.50s  |   0.9% | 0.95     | 2         |
| train      | sklearn:_BinMapper.fit                       | 27     | 1.38s  |   0.8% | 1.34     | 9         |
| preprocess | sklearn:OneHotEncoder.transform              | 117    | 1.31s  |   0.8% | 1.03     | 13        |
| io_write   | pandas.to_csv                                | 50     | 1.28s  |   0.8% | 1.27     | 25        |
| preprocess | sklearn:SimpleImputer.transform              | 333    | 1.27s  |   0.8% | 2.18     | 25        |
| preprocess | sklearn:ColumnTransformer.fit_transform      | 111    | 1.00s  |   0.6% | 2.26     | 25        |
| preprocess | sklearn:ColumnTransformer.transform          | 222    | 0.97s  |   0.6% | 2.12     | 25        |

## Steps

| step | name                           | pipelines | sum    | max    | min   |
|------|--------------------------------|-----------|--------|--------|-------|
| 1    | Linear baselines               | 3         | 19.96s | 10.56s | 4.20s |
| 2    | Domain feature additions       | 3         | 11.54s | 4.83s  | 2.98s |
| 3    | Feature ablations              | 3         | 11.39s | 4.97s  | 2.90s |
| 4    | CPU histogram boosting         | 5         | 30.98s | 6.80s  | 5.13s |
| 5    | CPU random forests             | 4         | 36.57s | 10.62s | 7.98s |
| 6    | Fixed probability blends       | 4         | 37.35s | 11.84s | 7.75s |
| 7    | Decision threshold sensitivity | 3         | 21.01s | 7.08s  | 6.91s |

## Reuse potential

| event         | events | unique | duplicates | dup. time | share of trajectory | within step / across steps / same pipeline |
|---------------|--------|--------|------------|-----------|---------------------|--------------------------------------------|
| read          | 50     | 2      | 48         | 0.40s     |   0.2%              | 4 / 44 / 0                                 |
| split         | 25     | 7      | 18         | 0.00s     |   0.0%              | 2 / 16 / 0                                 |
| fit           | 462    | 106    | 356        | 32.22s    |  19.1%              | 45 / 285 / 26                              |
| fit_transform | 399    | 75     | 324        | 10.43s    |   6.2%              | 57 / 267 / 0                               |

- **Prefix cache upper bound:** 34.66s (20.5% of trajectory time) across 122 shared prefix nodes (deepest shared prefix: 72 events).
- **Warm workers** (no repeated interpreter start + imports): save up to 64.96s (38.5%).

### Static code overlap (AST)

| pair set          | pairs | mean shared prefix | mean statement similarity |
|-------------------|-------|--------------------|---------------------------|
| within_step       | 34    |  50.0%             |  96.1%                    |
| consecutive_steps | 81    |  22.2%             |  94.6%                    |
| all_pairs         | 300   |  16.8%             |  93.0%                    |

- 97.2% of all statements appear in more than one pipeline; 9 distinct import blocks for 25 pipelines.
- Functions shared verbatim: 
- Most frequent calls: `len` 175, `isna` 169, `astype` 150, `ValueError` 150, `split` 150, `apply` 125, `map` 125, `str` 100, `transform` 99, `sum` 79, `copy` 75, `fillna` 75, `to_dict` 75, `print` 75, `any` 75

## Inter-pipeline parallelism (projected from measured costs, step barriers)

| workers | makespan | projected speedup | worker idle fraction |
|---------|----------|-------------------|----------------------|
| 2       | 93.62s   | 1.80x             |   9.9%               |
| 4       | 60.91s   | 2.77x             |  30.7%               |
| 8       | 56.70s   | 2.98x             |  62.8%               |
| 12      | 56.70s   | 2.98x             |  75.2%               |

- Critical path 56.70s: at most 2.98x from parallel execution alone.

## Pipelines

| pipeline     | step | status | score              | wall   | ±     | peak RAM | cpu/wall | top stage |
|--------------|------|--------|--------------------|--------|-------|----------|----------|-----------|
| pipeline_1_1 | 1    | ok     | 0.783734038881859  | 10.56s | 0.00s | 190 MB   | 0.67     | import    |
| pipeline_1_2 | 1    | ok     | 0.7869550212814909 | 5.20s  | 0.00s | 190 MB   | 0.80     | import    |
| pipeline_1_3 | 1    | ok     | 0.7866099160243875 | 4.20s  | 0.00s | 191 MB   | 0.90     | import    |
| pipeline_2_1 | 2    | ok     | 0.7966179684803865 | 2.98s  | 0.00s | 201 MB   | 0.87     | import    |
| pipeline_2_2 | 2    | ok     | 0.792016565052341  | 3.73s  | 0.00s | 196 MB   | 0.75     | import    |
| pipeline_2_3 | 2    | ok     | 0.7979983895088002 | 4.83s  | 0.00s | 202 MB   | 0.84     | import    |
| pipeline_3_1 | 3    | ok     | 0.7974232140802945 | 4.97s  | 0.00s | 204 MB   | 0.92     | import    |
| pipeline_3_2 | 3    | ok     | 0.7968480386517888 | 3.51s  | 0.00s | 202 MB   | 0.76     | import    |
| pipeline_3_3 | 3    | ok     | 0.7959277579661796 | 2.90s  | 0.00s | 203 MB   | 0.87     | import    |
| pipeline_4_1 | 4    | ok     | 0.807776371793397  | 5.13s  | 0.00s | 205 MB   | 2.20     | import    |
| pipeline_4_2 | 4    | ok     | 0.8108823191073278 | 6.69s  | 0.00s | 204 MB   | 2.54     | train     |
| pipeline_4_3 | 4    | ok     | 0.8126078453928448 | 6.48s  | 0.00s | 204 MB   | 3.62     | train     |
| pipeline_4_4 | 4    | ok     | 0.8109973541930289 | 6.80s  | 0.00s | 202 MB   | 0.83     | import    |
| pipeline_4_5 | 4    | ok     | 0.8063959507649833 | 5.88s  | 0.00s | 205 MB   | 1.08     | train     |
| pipeline_5_1 | 5    | ok     | 0.8007592315656276 | 7.98s  | 0.00s | 206 MB   | 0.89     | train     |
| pipeline_5_2 | 5    | ok     | 0.8008742666513287 | 8.10s  | 0.00s | 211 MB   | 0.95     | train     |
| pipeline_5_3 | 5    | ok     | 0.8015644771655355 | 10.62s | 0.00s | 209 MB   | 0.90     | train     |
| pipeline_5_4 | 5    | ok     | 0.8050155297365696 | 9.87s  | 0.00s | 218 MB   | 0.88     | train     |
| pipeline_6_1 | 6    | ok     | 0.8068560911077879 | 11.84s | 0.00s | 209 MB   | 2.12     | train     |
| pipeline_6_2 | 6    | ok     | 0.8105372138502244 | 9.77s  | 0.00s | 208 MB   | 1.92     | train     |
| pipeline_6_3 | 6    | ok     | 0.8090417577361095 | 7.99s  | 0.00s | 211 MB   | 2.36     | train     |
| pipeline_6_4 | 6    | ok     | 0.8078914068790981 | 7.75s  | 0.00s | 227 MB   | 1.03     | train     |
| pipeline_7_1 | 7    | ok     | 0.8074312665362936 | 7.03s  | 0.00s | 210 MB   | 2.34     | train     |
| pipeline_7_2 | 7    | ok     | 0.8090417577361095 | 7.08s  | 0.00s | 209 MB   | 2.14     | train     |
| pipeline_7_3 | 7    | ok     | 0.8057057402507765 | 6.91s  | 0.00s | 210 MB   | 2.32     | train     |
