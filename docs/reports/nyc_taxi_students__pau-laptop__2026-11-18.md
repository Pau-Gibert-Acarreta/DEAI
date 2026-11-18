# Profile: nyc_taxi_students

- Host: `PortátilDePau`, Windows 11, 12th Gen Intel(R) Core(TM) i7-1255U (10 cores / 12 threads), RAM 16,055 MB, Python 3.12.16
- Run: 2026-11-18T18:05:57+01:00, mode `subprocess`, repetitions 1, data fingerprints on, thread cap none
- Workload env: `{'TAXI_READ_ROWS': '300000'}`

## Headline metrics

| metric                                                | value                            |
|-------------------------------------------------------|----------------------------------|
| trajectory wall time (sum of pipelines)               | 3,229.15s                        |
| pipelines (failed)                                    | 20 (0)                           |
| CPU utilization (cpu/wall)                            | 0.97                             |
| peak RAM, single pipeline (process / process tree)    | 334 MB / 325 MB                  |
| best score (mean five-fold RMSE on fare_amount (USD)) | 4.671133932918863 (pipeline_1_3) |
| speedup vs baseline                                   | n/a (no baseline given)          |
| predictive quality invariance / ranking preserved     | None / None                      |
| potential cache hit ratio (fingerprinted events)      |  69.6%                           |
| profiler overhead fraction                            |   0.7%                           |

## Where the time goes (stage breakdown)

| stage      | group                          | wall      | share  | cpu/wall | traced calls |
|------------|--------------------------------|-----------|--------|----------|--------------|
| startup    | imports & startup              | 24.04s    |   0.7% |          | 0            |
| import     | imports & startup              | 49.29s    |   1.5% | 0.86     | 180          |
| io_read    | data loading / I/O             | 1.80s     |   0.1% | 0.99     | 20           |
| preprocess | cleaning & feature engineering | 74.32s    |   2.3% | 1.01     | 218936       |
| split      | splitting / CV setup           | 0.10s     |   0.0% | 1.24     | 120          |
| train      | model training & prediction    | 3,062.33s |  94.8% | 0.98     | 240          |
| predict    | model training & prediction    | 14.62s    |   0.5% | 0.97     | 10470        |
| evaluate   | model training & prediction    | 0.08s     |   0.0% | 0.82     | 110          |
| io_write   | data loading / I/O             | 0.00s     |   0.0% |          | 0            |

| stage group                    | wall      | share  |
|--------------------------------|-----------|--------|
| model training & prediction    | 3,077.02s |  95.3% |
| cleaning & feature engineering | 74.32s    |   2.3% |
| imports & startup              | 73.32s    |   2.3% |
| data loading / I/O             | 1.80s     |   0.1% |
| splitting / CV setup           | 0.10s     |   0.0% |

## Per-stage workload counters

| counter                                                   | value               |
|-----------------------------------------------------------|---------------------|
| files read / bytes on disk                                | 20 / 108,665 MB     |
| rows read / in-memory size of loaded frames               | 6,000,000 / 452 MB  |
| OS read counters during I/O, lower bound (logical / disk) | 591 MB / 591 MB     |
| fit calls (train) / rows fitted                           | 120 / 5,759,544     |
| max features seen by a model                              | 87                  |
| predict calls / rows predicted                            | 10360 / 124,309,966 |
| transformer fit / fit_transform / transform calls         | 200 / 14230 / 10350 |
| preprocess: explicit traced ops vs residual python/pandas | 73.28s vs 1.04s     |
| CV splitters created / folds                              | 20 / 100            |

## Hottest operations (exclusive time, all pipelines)

| stage      | operation                              | calls  | time      | share  | cpu/wall | pipelines |
|------------|----------------------------------------|--------|-----------|--------|----------|-----------|
| train      | sklearn:BaseForest.fit                 | 110    | 3,062.27s |  94.8% | 0.98     | 20        |
| import     | import                                 | 180    | 49.29s    |   1.5% | 0.86     | 20        |
| preprocess | skrub:ApplyToEachCol.fit_transform     | 600    | 25.38s    |   0.8% | 0.97     | 10        |
| preprocess | pandas.to_datetime                     | 74     | 17.82s    |   0.6% | 0.98     | 20        |
| predict    | sklearn:BaseDecisionTree.predict       | 10240  | 13.36s    |   0.4% | 1.01     | 20        |
| preprocess | skrub:MinHashEncoder.transform         | 400    | 8.18s     |   0.3% | 0.98     | 10        |
| preprocess | pandas.NDFrame.replace                 | 830    | 7.64s     |   0.2% | 0.95     | 11        |
| preprocess | pandas.NDFrame.astype                  | 3130   | 3.85s     |   0.1% | 1.01     | 19        |
| preprocess | pandas.NDFrame.copy                    | 115454 | 2.60s     |   0.1% | 0.95     | 20        |
| preprocess | skrub:DropUninformative.fit_transform  | 1170   | 2.28s     |   0.1% | 1.12     | 10        |
| io_read    | pandas.read_csv                        | 20     | 1.80s     |   0.1% | 0.99     | 20        |
| preprocess | skrub:ApplyToEachCol.transform         | 600    | 1.36s     |   0.0% | 0.83     | 10        |
| predict    | sklearn:ForestRegressor.predict        | 110    | 1.24s     |   0.0% | 0.63     | 20        |
| preprocess | sklearn:TransformerMixin.fit_transform | 200    | 0.66s     |   0.0% | 0.98     | 10        |
| preprocess | pandas.NDFrame.sample                  | 220    | 0.60s     |   0.0% | 1.01     | 20        |
| preprocess | pandas.to_numeric                      | 224    | 0.41s     |   0.0% | 0.92     | 11        |
| preprocess | skrub:TableVectorizer.fit_transform    | 50     | 0.31s     |   0.0% | 0.95     | 10        |
| preprocess | skrub:ToDatetime.fit_transform         | 1170   | 0.30s     |   0.0% | 1.27     | 10        |
| preprocess | pandas.Series.reset_index              | 40280  | 0.27s     |   0.0% | 1.09     | 10        |
| preprocess | pandas.Series.rename                   | 32490  | 0.25s     |   0.0% | 1.13     | 10        |

## Steps

| step | name                                                | pipelines | sum     | max     | min     |
|------|-----------------------------------------------------|-----------|---------|---------|---------|
| 1    | Calendar and distance features                      | 3         | 296.68s | 177.11s | 45.72s  |
| 2    | Direction, distance ratios, and cyclic time         | 3         | 310.67s | 164.79s | 52.75s  |
| 3    | Spatial bins and distance per passenger             | 3         | 576.76s | 280.64s | 133.16s |
| 4    | Spatial bins with cyclic time and distance ratios   | 3         | 593.05s | 280.90s | 129.80s |
| 5    | Cyclic weekdays and passenger-distance interactions | 3         | 509.92s | 204.27s | 134.26s |
| 6    | Trip midpoints, rush hours, and passenger density   | 3         | 292.35s | 175.41s | 37.74s  |
| 7    | Coordinate interactions and log-target ensembles    | 2         | 649.72s | 325.96s | 323.76s |

## Reuse potential

| event         | events | unique | duplicates | dup. time | share of trajectory | within step / across steps / same pipeline |
|---------------|--------|--------|------------|-----------|---------------------|--------------------------------------------|
| read          | 20     | 1      | 19         | 1.70s     |   0.1%              | 2 / 17 / 0                                 |
| split         | 20     | 6      | 14         | 0.00s     |   0.0%              | 11 / 3 / 0                                 |
| fit           | 320    | 170    | 150        | 314.51s   |   9.7%              | 110 / 40 / 0                               |
| fit_transform | 14230  | 4252   | 9978       | 86.26s    |   2.7%              | 7140 / 2670 / 168                          |

- **Prefix cache upper bound:** 75.73s (2.3% of trajectory time) across 1176 shared prefix nodes (deepest shared prefix: 325 events).
- **Warm workers** (no repeated interpreter start + imports): save up to 66.33s (2.1%).

### Static code overlap (AST)

| pair set          | pairs | mean shared prefix | mean statement similarity |
|-------------------|-------|--------------------|---------------------------|
| within_step       | 19    |  83.2%             |  97.1%                    |
| consecutive_steps | 51    |  38.7%             |  51.1%                    |
| all_pairs         | 190   |  39.4%             |  61.8%                    |

- 98.3% of all statements appear in more than one pipeline; 2 distinct import blocks for 20 pipelines.
- Functions shared verbatim: `load_data` (20x), `engineer_features` (3x), `process_chunk` (3x), `engineer_features` (3x), `process_chunk` (3x), `engineer_features` (3x), `engineer_features` (3x), `process_chunk` (2x)
- Most frequent calls: `astype` 118, `fillna` 107, `copy` 95, `cos` 62, `print` 60, `sin` 59, `radians` 56, `abs` 46, `round` 44, `len` 40, `sqrt` 34, `between` 30, `clip` 25, `read_csv` 20, `sample` 20

## Inter-pipeline parallelism (projected from measured costs, step barriers)

| workers | makespan  | projected speedup | worker idle fraction |
|---------|-----------|-------------------|----------------------|
| 2       | 1,757.20s | 1.84x             |   8.1%               |
| 4       | 1,609.09s | 2.01x             |  49.8%               |
| 8       | 1,609.09s | 2.01x             |  74.9%               |
| 12      | 1,609.09s | 2.01x             |  83.3%               |

- Critical path 1,609.09s: at most 2.01x from parallel execution alone.

## Pipelines

| pipeline     | step | status | score              | wall    | ±     | peak RAM | cpu/wall | top stage |
|--------------|------|--------|--------------------|---------|-------|----------|----------|-----------|
| pipeline_1_1 | 1    | ok     | 4.685096730322899  | 73.85s  | 0.00s | 218 MB   | 0.95     | train     |
| pipeline_1_2 | 1    | ok     | 5.46032940001289   | 45.72s  | 0.00s | 231 MB   | 0.96     | train     |
| pipeline_1_3 | 1    | ok     | 4.671133932918863  | 177.11s | 0.00s | 229 MB   | 0.97     | train     |
| pipeline_2_1 | 2    | ok     | 4.704933108466955  | 93.12s  | 0.00s | 235 MB   | 0.96     | train     |
| pipeline_2_2 | 2    | ok     | 4.784702330973095  | 52.75s  | 0.00s | 246 MB   | 0.95     | train     |
| pipeline_2_3 | 2    | ok     | 4.6911276226553795 | 164.79s | 0.00s | 247 MB   | 0.97     | train     |
| pipeline_3_1 | 3    | ok     | 4.703111223217606  | 133.16s | 0.00s | 294 MB   | 0.95     | train     |
| pipeline_3_2 | 3    | ok     | 5.015676911801068  | 162.96s | 0.00s | 296 MB   | 0.97     | train     |
| pipeline_3_3 | 3    | ok     | 4.687955561187943  | 280.64s | 0.00s | 304 MB   | 0.97     | train     |
| pipeline_4_1 | 4    | ok     | 4.692187896317335  | 129.80s | 0.00s | 308 MB   | 0.97     | train     |
| pipeline_4_2 | 4    | ok     | 4.758620957470376  | 182.35s | 0.00s | 314 MB   | 0.97     | train     |
| pipeline_4_3 | 4    | ok     | 4.683685498486546  | 280.90s | 0.00s | 319 MB   | 0.97     | train     |
| pipeline_5_1 | 5    | ok     | 4.683006350745619  | 134.26s | 0.00s | 315 MB   | 0.96     | train     |
| pipeline_5_2 | 5    | ok     | 5.088058249237493  | 171.39s | 0.00s | 315 MB   | 0.97     | train     |
| pipeline_5_3 | 5    | ok     | 4.6722969095017595 | 204.27s | 0.00s | 264 MB   | 0.97     | train     |
| pipeline_6_1 | 6    | ok     | 4.69270187170734   | 79.19s  | 0.00s | 216 MB   | 0.96     | train     |
| pipeline_6_2 | 6    | ok     | 5.501618642538341  | 37.74s  | 0.00s | 230 MB   | 0.95     | train     |
| pipeline_6_3 | 6    | ok     | 4.677782394155054  | 175.41s | 0.00s | 229 MB   | 0.97     | train     |
| pipeline_7_1 | 7    | ok     | 4.85136158322229   | 323.76s | 0.00s | 334 MB   | 0.97     | train     |
| pipeline_7_2 | 7    | ok     | 4.831324068917384  | 325.96s | 0.00s | 331 MB   | 0.97     | train     |
