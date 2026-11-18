# Workload analysis of the four course trajectories (baseline, Nov 2026)

Answers the Presentation 1 feedback: *"pipeline stage profiling was missing"* and *"the workload
analysis needed to justify [reusability] was lacking"*. All numbers come from one profiler run:

```bash
TAXI_READ_ROWS=300000 uv run python -m deai.profiling suite --fingerprint-data --quiet
```

- Host: Windows 11, Intel i7-1255U (10 cores / 12 threads), 16 GB RAM, Python 3.12, pandas 3.1.
- Mode `subprocess` (one fresh process per pipeline, like `run_trajectory.py`), 1 repetition.
- Workloads at course defaults **except nyc_taxi**: 300k rows read instead of 3M (then the default
  20 % sample), so a full taxi run takes about 1 h instead of about 9 h. Taxi times are therefore
  about 10× smaller than the course workload; its stage *shares* are what matters.
- All 84 pipelines succeeded. Scores are identical to an uninstrumented run (tested), and the
  profiler overhead is 0–1.8 % of wall time.
- Raw output: `profiles/suite_20261118-173000/` (gitignored; per-trajectory `summary.md`, CSVs, `profile.json`).

## 1. Where the time goes (share of trajectory wall time)

| trajectory | pipelines | total | peak RAM | imports+startup | data loading | cleaning & features | split | train+predict | CPU/wall |
|---|---|---|---|---|---|---|---|---|---|
| spaceship_titanic | 25 | 169 s | 0.2 GB | **43.6 %** | 1.1 % | 15.6 % | 0.0 % | 38.2 % | 1.48 |
| nyc_housing | 20 | 1986 s | **9.2 GB** | 6.0 % | 9.4 % | **82.6 %** | 0.0 % | 1.7 % | 1.38 |
| nyc_taxi (300k rows) | 20 | 3229 s | 0.3 GB | 2.3 % | 0.1 % | 2.3 % | 0.0 % | **95.3 %** | 0.97 |
| house_price | 19 | 944 s | 6.5 GB | 6.7 % | 6.0 % | 35.7 % | 0.1 % | 51.5 % | 5.38 |

**Takeaway:** there is no single bottleneck. Each trajectory is dominated by a different stage, so
one technique cannot be enough. This is the concrete argument for a *hybrid* optimizer that picks
techniques per workload from a profile.

## 2. Hottest operations (exclusive time, summed over all pipelines)

| trajectory | operation | share | what it tells us |
|---|---|---|---|
| spaceship | `import` (252 imports) | 32.8 % | interpreter + sklearn/lightgbm/catboost import per process |
| spaceship | `RandomForest.fit` | 17.3 % | single-threaded (CPU/wall 0.98) |
| nyc_housing | `DataFrame.sample` (387 calls) | **21.2 %** | each table is read in full, *then* 20 % is sampled |
| nyc_housing | `Series.str.contains` (875 calls) | 13.8 % | Python-object string scans |
| nyc_housing | `read_parquet` (387 calls) | 9.4 % | 650M rows read in total, 31 GB of partitions scanned |
| nyc_taxi | `RandomForest.fit` (110 calls) | **94.8 %** | `n_jobs=1` everywhere: CPU/wall 0.98 on a 12-thread laptop |
| house_price | `lightgbm.train` | 28.8 % | already multithreaded (CPU/wall 9.2) |
| house_price | `Series.map` (2399 calls) | 14.4 % | per-element Python mapping |
| house_price | `DataFrame.sample` + `read_csv` | 6.5 % + 6.0 % | full 22.5M-row read, then a 2M-row sample |

## 3. Reusability: identical work across pipelines

The profiler fingerprints file reads (path, size, mtime, arguments) and, with `--fingerprint-data`,
the *data* entering CV splits, `fit` and `fit_transform`. An event whose fingerprint was already
seen earlier in the trajectory is duplicated work that a cache could have skipped.

| trajectory | duplicate reads | duplicate fits / fit_transforms | potential cache hit ratio | shared-prefix cache saving (upper bound) | warm-worker saving (imports+startup) |
|---|---|---|---|---|---|
| spaceship | 48 / 50 | 356 / 462 · 324 / 399 | 79.7 % | 35 s (20.5 %) | **65 s (38.5 %)** |
| nyc_housing | 322 / 387 (145 s) | 19 / 60 | 76.3 % | **527 s (26.6 %)** | 111 s (5.6 %) |
| nyc_taxi | 19 / 20 | 150 / 320 (315 s) · 9978 / 14230 (86 s) | 69.6 % | 76 s (2.3 %) | 66 s (2.1 %) |
| house_price | 18 / 19 (50 s) | 0 / 8 | 54.3 % | 132 s (14.0 %) | 59 s (6.3 %) |

Static check (AST, no execution): 94–98 % of statements in each trajectory also appear in another
pipeline of the same trajectory. Variants are mostly copies with small edits.

What the duplicates are (verified in the event logs):
- **nyc_housing:** 20 single-pipeline steps re-read the same lake tables (83 % of reads are
  repeats across steps) and repeat the same read → sample → clean prefix. This is the trajectory
  where intermediate reuse pays off most.
- **nyc_taxi:** within a step the three model variants share the same feature code, so the same
  skrub `MinHashEncoder` fits repeat on identical fold data. The step-7 ensembles refit an
  identical `RandomForestRegressor` in all 5 folds (≈ 315 s of duplicate fitting).
- **spaceship:** the trajectory is so small that per-process imports and startup (44 %) cost more than
  any data work. A warm worker pool is the biggest single win.
- **house_price:** every pipeline reads the whole 2.3 GB CSV again (18 repeated reads); fits differ.

## 4. Inter-pipeline parallelism (projected from measured times, step barriers respected)

| trajectory | critical path | max speedup, unlimited workers | 2 workers (speedup / idle) | 4 workers (speedup / idle) |
|---|---|---|---|---|
| spaceship | 57 s | 2.98× | 1.80× / 10 % | 2.77× / 31 % |
| nyc_housing | 1986 s | **1.00×** | 1.00× / 50 % | 1.00× / 75 % |
| nyc_taxi | 1609 s | 2.01× | 1.84× / 8 % | 2.01× / 50 % |
| house_price | 595 s | 1.59× | 1.27× / 37 % | 1.59× / 60 % |

nyc_housing has one pipeline per step, so parallel execution alone cannot speed it up at all.
Its speedup must come from reuse and code-level optimization. Barriers also cap
spaceship and taxi at about 2–3×, so worker idle time quickly exceeds 50 %. More than about 4 workers is wasted.
(House price and nyc_housing also need 6.5–9.2 GB per pipeline on a 16 GB laptop, so memory, not cores,
limits how many pipelines can run concurrently.)

## 5. What this means for each technique (trade-offs backed by data)

| technique (owner) | where it pays off | where it does not |
|---|---|---|
| warm worker / persistent interpreter (Samar) | spaceship (−38 %) | taxi, housing, house (2–6 %) |
| intermediate caching / prefix reuse (Samar) | nyc_housing (≤ −27 %), house_price reads (≤ −14 %), taxi encoders + step-7 RF | spaceship data work is tiny |
| inter-pipeline parallelism (Samar) | spaceship, taxi (≤ 2–3×) | nyc_housing (1.0×); memory-bound on house_price |
| thread management / `n_jobs` (Pau) | taxi RF fits (95 %, single-threaded) | house_price LightGBM is already multithreaded |
| sample pushdown / column pruning (Pau) | nyc_housing `sample` 21 % + reads 9 %; house_price | taxi already reads only a prefix |
| vectorization / Arrow strings / Polars (Pau) | nyc_housing `str.contains` 14 %, house_price `Series.map` 14 % | taxi (preprocessing 2 %) |

Interactions to watch: thread management competes with parallel workers for the same cores
(a 12-thread laptop cannot use both at full width), and caching reduces the work available
to parallelize. Evaluate both through the ablation plan (incremental stacking + leave-one-out).

## 6. Measurement caveats

- One repetition on one laptop. Run `--repeat 3` before quoting final numbers, and teammates should
  add their hardware with `python -m deai.profiling compare ...`.
- House-price reads are served from the OS file cache after the first read (≈ 3 s per 2.3 GB read), i.e.
  warm-cache numbers. A cold-cache run would make reads and read reuse more expensive.
- OS read-byte counters are a lower bound (multithreaded/memory-mapped readers bypass them; see
  `docs/PROFILING.md`). The workload-size numbers above use file sizes and rows instead.
- Prefix-cache saving is an upper bound (assumes free, perfect caching); worker idle fractions assume
  no CPU/memory contention.
- Taxi uses `TAXI_READ_ROWS=300000`: train share would grow, not shrink, at the 3M-row default.
