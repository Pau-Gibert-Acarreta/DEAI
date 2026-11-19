# Stage-level profiler & workload analyzer

Answers the Presentation 1 feedback: *"pipeline stage profiling was missing"* and
*"the workload analysis needed to justify reusability was lacking"*. The tool measures where
trajectory time goes and how much of it is repeated work. It needs **no edits to pipeline files**.
To reproduce the baseline run step by step, see [RUN_PROFILER.md](RUN_PROFILER.md).

```bash
uv run python -m deai.profiling run <trajectory> [options]
uv run python -m deai.profiling analyze <profile.json> [--baseline other/profile.json]
uv run python -m deai.profiling static <trajectory>
uv run python -m deai.profiling compare <profile.json> ... [--baseline base.json] [--out file.md]
```

| option | meaning |
|---|---|
| `--mode subprocess` (default) | one fresh Python process per pipeline, like `run_trajectory.py` |
| `--mode inprocess` | all selected pipelines in one warm process (shows what persistent workers save) |
| `--repeat N` | N full passes; medians and spread are reported, scores checked for determinism |
| `--fingerprint-data` | hash the data entering split/fit/fit_transform to find identical work (adds hashing cost, reported as overhead) |
| `--deep` | additionally record cProfile top functions per pipeline (high overhead; for drilling into `preprocess`) |
| `--no-hooks` | time pipelines without instrumentation (measures profiler overhead) |
| `--threads N` | cap OpenMP/BLAS threads in the pipelines |
| `--pipelines`, `--steps` | subsets, e.g. `--pipelines "pipeline_1_*"`, `--steps 1-3` |
| `--baseline profile.json` | adds speedup, score parity (`--tolerance`) and ranking checks |

Output: `profiles/<trajectory>/<timestamp>_<host>_<mode>/`

| file | content |
|---|---|
| `profile.json` | everything below + hardware/software fingerprint + workload env (schema v1) |
| `summary.md` | human-readable report (headline metrics, stages, counters, hot ops, reuse, parallelism) |
| `pipelines.csv` | one row per pipeline: score, wall, CPU, peak RAM, I/O, threads, per-stage seconds |
| `stages.csv` | pipeline × stage: wall, CPU, traced calls, stage counters (JSON) |
| `ops.csv` | pipeline × operation: calls, exclusive/inclusive time, CPU |
| `reuse_events.csv` | every fingerprinted event (read/split/fit/fit_transform) with key and timing |
| `static_reuse.csv` | per pipeline: statements, shared prefix with earlier steps |

## How attribution works

1. The parent launches `python -m deai.profiling.bootstrap` in the trajectory folder (same cwd and
   `sys.path` as `cd <folder> && python pipeline.py`) and samples the **whole process tree** with psutil:
   RSS, CPU, threads, I/O counters. `n_jobs` worker processes are included.
2. The bootstrap wraps `builtins.__import__`. When pandas, numpy, polars, sklearn, lightgbm, xgboost,
   catboost or skrub modules finish importing, their entry points are wrapped:

| stage | what is traced |
|---|---|
| `startup` | interpreter start + bootstrap (process wall − script wall) |
| `import` | `import` statements that actually load a module (cached lookups are skipped) |
| `io_read` / `io_write` | `pd.read_*`, `pl.read_*`, `np.load*` / `to_csv`, `to_parquet`, `np.save*` ... |
| `preprocess` | sklearn/skrub transformer `fit`/`transform`/`fit_transform` **+ residual** script time |
| `split` | each iteration of a CV splitter, `train_test_split`, `cross_val_*` orchestration |
| `train` | `fit`/`partial_fit` of predictors (decided per object), `lgb.train`, `xgb.train` |
| `predict` | `predict`, `predict_proba`, `predict_log_proba`, `decision_function`, `score` |
| `evaluate` | public `sklearn.metrics` functions |

3. Timing is **exclusive**. Every wrapped call pushes a frame. A nested call pauses its parent, so the
   stages add up to the wall time with nothing counted twice. `fit` inside `cross_val_score` is train
   time; only the CV bookkeeping is split time. Private helper objects (e.g. `_BinMapper` inside
   HistGradientBoosting) inherit the enclosing stage.
4. Selected pandas operations (`apply`, `map`, `merge`, `groupby` + aggregations, `str.*`,
   `to_datetime`, `fillna`, `astype`, ...) are wrapped as **operations** that inherit the enclosing
   stage. They give call counts and exclusive time inside `preprocess`, e.g. a row-wise
   `DataFrame.apply` or 50k `to_numeric` calls from a per-row lambda: direct targets for
   vectorization and library substitution.
5. Remaining script time (plain Python, un-wrapped pandas/numpy) is reported as
   `preprocess.residual_s`. Use `--deep` to break it down by function.
6. Only the main thread is traced. Library threads show up as `cpu/wall > 1` for the enclosing stage.

## Metrics

**Per stage:** wall, CPU, cpu/wall (parallelism), traced calls, plus counters:
- `io_read`: files read, bytes on disk, rows read, in-memory size of the loaded frames, OS-level
  logical and physical read bytes and syscalls (Linux/Windows; `n/a` on macOS).
  The OS read counters are a **lower bound**: memory-mapped and multithreaded readers bypass them
  (on Windows a full pandas 3.1 `read_csv` of the 2.3 GB house-price CSV adds only ~1.5 MB, while an
  `nrows`-limited C-engine read is counted in full). On Windows "disk" equals "logical"
  (cache hits are not separated). Use `bytes_on_disk`, `rows_read` and `in_memory_bytes` for workload size.
- `train` / `predict` / `preprocess`: fit, predict and transform calls, rows processed, max feature
  count, RSS growth across the call (largest increase in resident memory).
- `split`: splitters created, folds.

**Per pipeline:** status, score (parsed from `Final Validation Score:`), process wall, peak RSS
(exact for the main process; sampled for the process tree), max threads and processes, CPU time,
I/O bytes, profiler overhead.

**Presentation 1 metrics** (`analysis.metrics` in `profile.json`):

| metric | how it is computed now |
|---|---|
| trajectory speedup | `T_baseline / T_this` when `--baseline` is given (sum of pipeline walls) |
| predictive quality invariance | best score within `--tolerance` of the baseline best; ranking preserved |
| peak memory footprint | max over pipelines of exact main-process peak and sampled process-tree peak |
| worker idle fraction | *projected* for 2/4/8/#cpu workers by LPT scheduling the measured costs with step barriers |
| cache hit ratio | *potential*: duplicate fingerprinted events / all fingerprinted events |
| optimizer overhead fraction | reserved for the optimizer (filled by the evaluation harness); profiler overhead is reported separately |

## Reuse analysis

- **Dynamic (time-based).** Every read is keyed by reader + absolute path + file size/mtime +
  arguments. With `--fingerprint-data`, the data entering `split`, `fit` and `fit_transform` is also
  hashed together with the estimator parameters. A *duplicate* is a key already seen earlier in
  trajectory order; its time is what a perfect cache saves. Duplicates are classified as
  within-step, across-steps or same-pipeline.
- **Prefix cache upper bound.** Each pipeline's event sequence is inserted into a trie. A node shared
  by *n* pipelines saves (n − 1) × the median duration of the segment leading to it, i.e. the script
  time, including the pandas code that produced the identical data. Import time is excluded here.
- **Warm workers.** Σ(startup + import) minus one copy: the saving from not restarting the
  interpreter per pipeline. Compare with `--mode inprocess`.
- **Static (code-based).** Each pipeline becomes a sequence of normalized statements, in execution
  order with local functions inlined. The analysis reports shared prefixes within a step, between
  consecutive steps and across all pairs, verbatim-shared functions, and call histograms.

Caveats: projected numbers assume no contention, and fingerprints only prove identical *inputs*,
not identical code. The profiler adds a small, measured overhead (`profiler_overhead_fraction`). Run
`--no-hooks` once per machine to confirm it.
