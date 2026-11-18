# Profile: nyc_housing_students

- Host: `PortátilDePau`, Windows 11, 12th Gen Intel(R) Core(TM) i7-1255U (10 cores / 12 threads), RAM 16,055 MB, Python 3.12.16
- Run: 2026-11-18T17:32:50+01:00, mode `subprocess`, repetitions 1, data fingerprints on, thread cap none
- Workload env: `{'TAXI_READ_ROWS': '300000'}`

## Headline metrics

| metric                                             | value                             |
|----------------------------------------------------|-----------------------------------|
| trajectory wall time (sum of pipelines)            | 1,985.74s                         |
| pipelines (failed)                                 | 20 (0)                            |
| CPU utilization (cpu/wall)                         | 1.38                              |
| peak RAM, single pipeline (process / process tree) | 9,249 MB / 9,213 MB               |
| best score (average precision)                     | 0.6131019785601632 (pipeline_9_1) |
| speedup vs baseline                                | n/a (no baseline given)           |
| predictive quality invariance / ranking preserved  | None / None                       |
| potential cache hit ratio (fingerprinted events)   |  76.3%                            |
| profiler overhead fraction                         |   0.3%                            |

## Where the time goes (stage breakdown)

| stage      | group                          | wall      | share  | cpu/wall | traced calls |
|------------|--------------------------------|-----------|--------|----------|--------------|
| startup    | imports & startup              | 50.01s    |   2.5% |          | 0            |
| import     | imports & startup              | 70.08s    |   3.5% | 0.78     | 161          |
| io_read    | data loading / I/O             | 186.39s   |   9.4% | 5.06     | 387          |
| preprocess | cleaning & feature engineering | 1,640.13s |  82.6% | 0.94     | 58957        |
| split      | splitting / CV setup           | 0.00s     |   0.0% |          | 0            |
| train      | model training & prediction    | 31.11s    |   1.6% | 4.91     | 60           |
| predict    | model training & prediction    | 2.71s     |   0.1% | 6.41     | 100          |
| evaluate   | model training & prediction    | 0.42s     |   0.0% | 5.56     | 20           |
| io_write   | data loading / I/O             | 0.00s     |   0.0% |          | 0            |

| stage group                    | wall      | share  |
|--------------------------------|-----------|--------|
| cleaning & feature engineering | 1,640.13s |  82.6% |
| data loading / I/O             | 186.39s   |   9.4% |
| imports & startup              | 120.09s   |   6.0% |
| model training & prediction    | 34.24s    |   1.7% |
| splitting / CV setup           | 0.00s     |   0.0% |

## Per-stage workload counters

| counter                                                   | value                    |
|-----------------------------------------------------------|--------------------------|
| files read / bytes on disk                                | 387 / 31,409 MB          |
| rows read / in-memory size of loaded frames               | 649,778,989 / 141,404 MB |
| OS read counters during I/O, lower bound (logical / disk) | 8,762 MB / 8,762 MB      |
| fit calls (train) / rows fitted                           | 40 / 2,726,200           |
| max features seen by a model                              | 390                      |
| predict calls / rows predicted                            | 40 / 1,370,880           |
| transformer fit / fit_transform / transform calls         | 20 / 0 / 40              |
| preprocess: explicit traced ops vs residual python/pandas | 1,149.02s vs 491.12s     |
| CV splitters created / folds                              | 0 / 0                    |

## Hottest operations (exclusive time, all pipelines)

| stage      | operation              | calls | time    | share  | cpu/wall | pipelines |
|------------|------------------------|-------|---------|--------|----------|-----------|
| preprocess | pandas.NDFrame.sample  | 387   | 420.50s |  21.2% | 0.88     | 20        |
| preprocess | pandas.str.contains    | 875   | 274.73s |  13.8% | 0.97     | 20        |
| io_read    | pandas.read_parquet    | 387   | 186.39s |   9.4% | 5.06     | 20        |
| preprocess | pandas.str.upper       | 361   | 91.08s  |   4.6% | 0.97     | 20        |
| preprocess | pandas.to_numeric      | 2023  | 77.36s  |   3.9% | 0.97     | 20        |
| import     | import                 | 161   | 70.08s  |   3.5% | 0.78     | 20        |
| preprocess | pandas.Series.isin     | 537   | 60.78s  |   3.1% | 0.96     | 20        |
| preprocess | pandas.groupby.size    | 4605  | 55.57s  |   2.8% | 0.96     | 20        |
| preprocess | pandas.Series.map      | 6268  | 38.45s  |   1.9% | 0.96     | 20        |
| preprocess | pandas.NDFrame.astype  | 9867  | 34.29s  |   1.7% | 0.97     | 20        |
| train      | lightgbm:LGBMModel.fit | 20    | 29.84s  |   1.5% | 5.08     | 20        |
| preprocess | pandas.groupby.max     | 302   | 26.11s  |   1.3% | 0.97     | 20        |
| preprocess | pandas.NDFrame.copy    | 11833 | 9.12s   |   0.5% | 0.94     | 20        |
| preprocess | pandas.str.strip       | 162   | 8.77s   |   0.4% | 0.95     | 20        |
| preprocess | pandas.NDFrame.fillna  | 8754  | 7.46s   |   0.4% | 1.02     | 20        |
| preprocess | pandas.groupby.nunique | 276   | 5.78s   |   0.3% | 0.94     | 14        |
| preprocess | pandas.str.split       | 21    | 4.89s   |   0.2% | 0.97     | 8         |
| preprocess | pandas.str.lower       | 151   | 4.81s   |   0.2% | 0.91     | 20        |
| preprocess | pandas.to_datetime     | 214   | 4.62s   |   0.2% | 0.97     | 20        |
| preprocess | pandas.groupby.sum     | 669   | 4.10s   |   0.2% | 0.92     | 18        |

## Steps

| step | name                                           | pipelines | sum     | max     | min     |
|------|------------------------------------------------|-----------|---------|---------|---------|
| 1    | Violation history and building characteristics | 1         | 9.89s   | 9.89s   | 9.89s   |
| 2    | Complaint history and recent violations        | 1         | 12.95s  | 12.95s  | 12.95s  |
| 3    | Building classes and neighborhood risk         | 1         | 23.70s  | 23.70s  | 23.70s  |
| 4    | Violation backlogs and municipal distress      | 1         | 32.64s  | 32.64s  | 32.64s  |
| 5    | Heating complaints and bedbug reports          | 1         | 108.45s | 108.45s | 108.45s |
| 6    | Ownership portfolios and safety violations     | 1         | 96.91s  | 96.91s  | 96.91s  |
| 7    | Property sales and inspection frequency        | 1         | 99.56s  | 99.56s  | 99.56s  |
| 8    | Census tract risk and building alterations     | 1         | 112.43s | 112.43s | 112.43s |
| 9    | Apartment diffusion and violation cures        | 1         | 120.15s | 120.15s | 120.15s |
| 10   | Chronic violations and portfolio complaints    | 1         | 130.07s | 130.07s | 130.07s |
| 11   | Neighborhood deviations and repair charges     | 1         | 139.36s | 139.36s | 139.36s |
| 12   | Building morphology and violation categories   | 1         | 167.34s | 167.34s | 167.34s |
| 13   | Open complaints and overdue violations         | 1         | 96.02s  | 96.02s  | 96.02s  |
| 14   | Emergency repairs and litigation history       | 1         | 93.01s  | 93.01s  | 93.01s  |
| 15   | Violation recurrence and eviction history      | 1         | 86.85s  | 86.85s  | 86.85s  |
| 16   | Cure duration and buildings per lot            | 1         | 110.59s | 110.59s | 110.59s |
| 17   | Recent complaints and litigation penalties     | 1         | 180.41s | 180.41s | 180.41s |
| 18   | Alternative historical aggregates              | 1         | 158.02s | 158.02s | 158.02s |
| 19   | Building dimensions and ownership risk         | 1         | 102.07s | 102.07s | 102.07s |
| 20   | Safety violations and feature interactions     | 1         | 105.33s | 105.33s | 105.33s |

## Reuse potential

| event | events | unique | duplicates | dup. time | share of trajectory | within step / across steps / same pipeline |
|-------|--------|--------|------------|-----------|---------------------|--------------------------------------------|
| read  | 387    | 65     | 322        | 145.32s   |   7.3%              | 0 / 322 / 0                                |
| fit   | 60     | 41     | 19         | 0.02s     |   0.0%              | 0 / 19 / 0                                 |

- **Prefix cache upper bound:** 527.47s (26.6% of trajectory time) across 76 shared prefix nodes (deepest shared prefix: 23 events).
- **Warm workers** (no repeated interpreter start + imports): save up to 110.78s (5.6%).

### Static code overlap (AST)

| pair set          | pairs | mean shared prefix | mean statement similarity |
|-------------------|-------|--------------------|---------------------------|
| within_step       | 0     |   n/a              |   n/a                     |
| consecutive_steps | 19    |  51.3%             |  86.9%                    |
| all_pairs         | 190   |  20.9%             |  77.1%                    |

- 93.5% of all statements appear in more than one pipeline; 3 distinct import blocks for 20 pipelines.
- Functions shared verbatim: `_canonical_bbl/clean_bbl_to_int` (20x), `get_available_columns` (19x), `get_pluto_release_df` (19x), `get_positive_bbls` (18x), `safe_load_aux_bbl` (10x), `safe_load_aux_bbl` (3x), `safe_load_aux_bbl` (2x), `safe_load_aux_bbl` (2x)
- Most frequent calls: `astype` 3799, `fillna` 2748, `map` 1976, `groupby` 1483, `size` 960, `count_by_bbl` 600, `to_numeric` 509, `len` 459, `lower` 457, `clip` 371, `notna` 332, `print` 310, `copy` 276, `safe_load_aux_bbl` 260, `Series` 225

## Inter-pipeline parallelism (projected from measured costs, step barriers)

| workers | makespan  | projected speedup | worker idle fraction |
|---------|-----------|-------------------|----------------------|
| 2       | 1,985.74s | 1.00x             |  50.0%               |
| 4       | 1,985.74s | 1.00x             |  75.0%               |
| 8       | 1,985.74s | 1.00x             |  87.5%               |
| 12      | 1,985.74s | 1.00x             |  91.7%               |

- Critical path 1,985.74s: at most 1.00x from parallel execution alone.

## Pipelines

| pipeline      | step | status | score              | wall    | ±     | peak RAM | cpu/wall | top stage  |
|---------------|------|--------|--------------------|---------|-------|----------|----------|------------|
| pipeline_1_1  | 1    | ok     | 0.5888538178480767 | 9.89s   | 0.00s | 1,844 MB | 1.77     | preprocess |
| pipeline_2_1  | 2    | ok     | 0.6064273387309174 | 12.95s  | 0.00s | 2,336 MB | 1.84     | preprocess |
| pipeline_3_1  | 3    | ok     | 0.6063134112077472 | 23.70s  | 0.00s | 2,256 MB | 1.52     | preprocess |
| pipeline_4_1  | 4    | ok     | 0.606552346290311  | 32.64s  | 0.00s | 2,451 MB | 1.52     | preprocess |
| pipeline_5_1  | 5    | ok     | 0.6121458938968577 | 108.45s | 0.00s | 7,627 MB | 1.38     | preprocess |
| pipeline_6_1  | 6    | ok     | 0.6123453723047478 | 96.91s  | 0.00s | 8,645 MB | 1.49     | preprocess |
| pipeline_7_1  | 7    | ok     | 0.6130642853126267 | 99.56s  | 0.00s | 8,663 MB | 1.43     | preprocess |
| pipeline_8_1  | 8    | ok     | 0.6130768166041543 | 112.43s | 0.00s | 8,633 MB | 1.40     | preprocess |
| pipeline_9_1  | 9    | ok     | 0.6131019785601632 | 120.15s | 0.00s | 8,585 MB | 1.41     | preprocess |
| pipeline_10_1 | 10   | ok     | 0.6099984296802957 | 130.07s | 0.00s | 8,287 MB | 1.39     | preprocess |
| pipeline_11_1 | 11   | ok     | 0.610975690162955  | 139.36s | 0.00s | 8,341 MB | 1.28     | preprocess |
| pipeline_12_1 | 12   | ok     | 0.6113164488743817 | 167.34s | 0.00s | 8,582 MB | 1.32     | preprocess |
| pipeline_13_1 | 13   | ok     | 0.6120594811905623 | 96.02s  | 0.00s | 8,634 MB | 1.57     | preprocess |
| pipeline_14_1 | 14   | ok     | 0.6122025978632674 | 93.01s  | 0.00s | 8,626 MB | 1.44     | preprocess |
| pipeline_15_1 | 15   | ok     | 0.6114801336076515 | 86.85s  | 0.00s | 9,235 MB | 1.49     | preprocess |
| pipeline_16_1 | 16   | ok     | 0.6120024347843408 | 110.59s | 0.00s | 9,245 MB | 1.34     | preprocess |
| pipeline_17_1 | 17   | ok     | 0.6123542845353743 | 180.41s | 0.00s | 7,775 MB | 1.29     | preprocess |
| pipeline_18_1 | 18   | ok     | 0.6126066078671011 | 158.02s | 0.00s | 6,464 MB | 1.12     | preprocess |
| pipeline_19_1 | 19   | ok     | 0.6113387209267016 | 102.07s | 0.00s | 9,249 MB | 1.43     | preprocess |
| pipeline_20_1 | 20   | ok     | 0.6115590115838132 | 105.33s | 0.00s | 9,094 MB | 1.44     | preprocess |
