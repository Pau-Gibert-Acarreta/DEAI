# Optimizer: plan → rewrite → execute → validate

`python -m deai.optimize` runs a trajectory with optimizations chosen from its workload, checks
every score against a baseline, and reports the Presentation 1 metrics. Original pipeline files are
never modified. Rewritten copies go to `runs/<trajectory>/<run>/code/` (gitignored).

```bash
# 1. fair baseline: same harness, no optimizations, one fresh process per pipeline (= run_trajectory.py)
uv run python -m deai.optimize run spaceship_titanic_students --config baseline \
    --out runs/spaceship_titanic_students/eval_baseline
# 2. optimized run, planned from a profile, compared with that baseline
uv run python -m deai.optimize run spaceship_titanic_students \
    --profile profiles/<suite>/spaceship_titanic_students/profile.json \
    --baseline runs/spaceship_titanic_students/eval_baseline/results.json
# show the plan only
uv run python -m deai.optimize plan nyc_taxi_students --profile profiles/<suite>/nyc_taxi_students/profile.json
```

Taxi needs the same workload as its baseline: add `--env TAXI_READ_ROWS=300000` to both runs if the
baseline used it. Output: `results.json`, `summary.md`, `pipelines.csv`, `plan.json`, `logs/`.

## Optimizations (one rulebook for every trajectory)

| name | kind | what it does | why results stay identical |
|---|---|---|---|
| `R1` | intra-pipeline parallelism | RandomForest/ExtraTrees `fit` uses the pipeline's thread budget; `n_jobs` restored for `predict` | parallel fit builds identical trees; predict stays serial (parallel predict differs by ~1e-15) |
| `R2` | rewrite | `X = pd.read_parquet(..)` + `X = X.sample(..)` → sample in Arrow, convert only sampled rows | same positions via pandas' own sampling code; falls back for stored indexes/unusual args |
| `R3` | rewrite | `.str.lower().str.contains(p)` → `.str.contains(p, case=False)` (p already lower-case; same for upper) | equal for normal text; Unicode corner cases are caught by validation |
| `R4` | rewrite | `s.map(dict)` → factorize, map unique keys, gather | each value is produced by mapping its key exactly as pandas does; falls back for non-dict, small or mostly-unique input |
| `R5` | rewrite | element-wise string methods `E.str.<m>(...)` (contains, upper, strip, replace, ...) are computed once per distinct value and gathered back | every output is the method applied to an equal string; falls back for missing values, short or mostly-unique columns, callable arguments and list-returning methods |
| `R6` | rewrite | drop unused imports of side-effect-free libraries | nothing used is removed; `sklearn.experimental` etc. are kept |
| `R7` | library substitution (experimental) | `pd.read_csv` / `pd.read_parquet` served by Polars | every distinct read is compared once with pandas; a mismatch disables Polars for that read |
| `cache` | cross-pipeline reuse | repeated, expensive reads are stored once as Arrow files and loaded by later pipelines | admitted only after a read-back comparison; key includes file size + mtime + arguments |
| `warm` | import cache | persistent workers pre-import the trajectory's libraries and run many pipelines | per-pipeline reset of cwd, sys.path, argv, env, warnings, pandas options, trajectory modules |
| `parallel` | inter-pipeline parallelism | pipelines of a step run concurrently (barrier between steps) | the manifests declare variants independent ("any order or concurrent") |
| `budget` | intra-pipeline parallelism (live) | all CPU threads are shared by the running tasks via weighted water-filling and re-split whenever a task starts or finishes; heavy calls read their grant when they start: forest fit `n_jobs` 1/-1 → grant; HistGB OpenMP → grant; a single-threaded LightGBM call (`n_jobs`=1, or default with `OMP_NUM_THREADS=1`) → grant with `force_col_wise=True, deterministic=True`; CV helpers capped | bit-identical predictions at 1, 2, 4 and 12 threads (`tests/codeopt/test_thread_invariance.py`); column-wise LightGBM histograms are built per feature in row order, so the thread count does not change them (row-wise mode changed a tps_dec score 0.8733 → 0.8785 at 12 threads). Never re-threaded: multi-threaded or row-wise LightGBM calls (already thread-dependent), XGBoost (per-thread histogram reduction), CatBoost (trees change with `thread_count`), BLAS (last bits change) |
| `memo` | intermediate-result reuse | an identical `fit` / `fit_transform` (class + parameters + library versions + data fingerprint) loads the fitted state instead of refitting; concurrent identical fits wait for the first (single-flight) | only calls with a fixed integer `random_state`; a hit loads a fresh copy |

**Read cache, no OOM, nothing hard-coded:** keys are computed at run time. An entry is admitted on
the second identical read (`--cache-min-hits`) if that read took ≥ 0.5 s (`--cache-min-seconds`)
and the stored entry loads in under 60 % of the original read time (measured during the read-back
check; otherwise the key is marked "not beneficial", e.g. a CSV that pandas already parses quickly).
Entries live on disk (default budget: min(20 GB, half the free disk), LRU eviction), never in a
resident in-memory store, so caching adds no RAM. Each run starts with an empty cache unless
`--keep-cache` is given (a warm cache from an earlier run would inflate speedups).

**Import cache:** a warm worker pays interpreter start-up and library imports once. Workers recycle
after `--max-jobs` pipelines or when their memory exceeds `--max-rss-mb`, which frees leaked
memory and protects the RAM budget.

**Execution model:** a planner turns the trajectory into a task graph (`deai/common/tasks.py`) and
the executor (`deai/orchestration/executor.py`) runs it on persistent worker processes, not
threads. The GIL serializes pandas work (measured: 4 threads 1.19× vs 4 processes 1.56×), and the
working directory, environment, `np.random` and stdout belong to the whole process. Step barriers
are dependencies, so a DAG planner can replace the interim planner without executor changes (see
[DAG_INTEGRATION.md](DAG_INTEGRATION.md)). The read cache admits files that the planner expects
to be read several times from their first read, makes concurrent identical reads wait for one
(single-flight), and deletes an entry after the last expected read.

**Inter vs intra pipeline parallelism, live budget (default):** up to `--workers` tasks run at
once, bounded by step width and RAM. `--threads` total threads (default: all logical CPUs) are
split by water-filling: each thread goes to the task projected to finish last, only if it helps
(serial pandas tasks keep 1 thread). Threads freed by early finishers are lent to running tasks at
their next heavy call (`--no-borrowing` disables this for ablation). With `--disable budget` the
older fixed split below is used.

**Fixed split (ablation):** `workers × threads ≤ logical CPUs`. The planner projects
the makespan for every worker count, with per-step LPT scheduling and barriers. Operations that
are already multithreaded need their cores, and forests scale with the R1 efficiency measured on
this laptop. RAM caps the worker count: `workers × peak ≤ 85 % RAM`. At run time a memory guard
starts a pipeline only if the available RAM covers its expected peak, otherwise it waits.
Forest fit, HistGB and single-threaded LightGBM switched to column-wise histograms give identical models at 1, 2, 4 and 12 threads; XGBoost, CatBoost and multi-threaded LightGBM calls are never re-threaded. Any remaining difference is caught by the per-pipeline score check and rolled back.
BLAS (OpenBLAS) is not capped in either mode: LogisticRegression/Ridge differ by up to 2e-10
between 1 and 12 BLAS threads.

## How options are selected (workload-aware, no dataset names)

See `deai/codeopt/analyzer.py` and [reports/codeopt_analysis_2026-11.md](reports/codeopt_analysis_2026-11.md).
Each option has a threshold on workload features: static AST matches always, plus per-operation
time shares from a profile when one is given. Every decision and its reason is written to
`plan.json` and `summary.md`.

## Validation and rollback

With `--baseline`, every pipeline's score is compared with the baseline (`--tolerance`, default
1e-9). A failing or changed pipeline is re-run without any optimization (rollback, time counted
as overhead). The report states score parity, ranking preservation and the number of rollbacks.

## Ablations

`--disable cache,warm,parallel,memo` (code-level only: rewrites + thread budget, one pipeline at a time), `--only R1,parallel` (exactly these), `--enable R7`, `--disable cache`, `--disable memo`,
`--disable budget` (fixed split), `--no-borrowing`, `--workers 3 --threads 12`.
For incremental stacking, add options one at a time; for leave-one-out, use `--disable X` on the
automatic plan.
