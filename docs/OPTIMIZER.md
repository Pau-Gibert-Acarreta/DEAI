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

## Analyze and visualize preprocessing dependencies

The DAG analyzer reads the trajectory manifests and Python source before execution. It
recognizes straight-line regions rooted in a pandas CSV or Parquet read, with seeded
sampling, column renaming and dropping, null filtering, and index resets. It merges
candidate operators with matching expressions and predecessors within a trajectory.
The JSON includes occurrences, source lines, fan-out, terminal outputs, and per-site
decisions. Arguments bound at runtime are marked in the viewer.

```bash
uv run python -m deai.optimize dag *_students     --out runs/dag-analysis/operator-plan.json --html runs/dag-analysis/dag.html
```

Open the HTML file locally to inspect node dependencies and consumers. Search by
operator or argument, filter by pipeline, or show shared nodes and their ancestors.
Use `dag --kind prefix` to export the earlier statement-prefix analysis.

### Find reusable candidates beyond the executable DAG

```bash
uv run python -m deai.optimize dag *_students --kind redundancy --out runs/redundancy.json
```

The redundancy report compares executable DAG coverage with repeated source statements
and matching function bodies anywhere in the analyzed pipeline sequence. Source overlap
includes imports and control flow. A matching body can receive different frames, folds,
or globals, so candidate counts require runtime validation before reuse.

### Optimization passes

| Pass | Effect |
|---|---|
| `cse` | Reuse a computed frame when the same operator, arguments, and upstream data recur. |
| `fuse` | Cache eligible region outputs and branch points while skipping cache probes and writes at private internal nodes. |
| `deduplicate` | Eliminate consecutive identical null-filtering or index-reset operations and retain the output's cache policy. |
| `sample_index` | Lower a private sample followed by an index reset to one pandas sample with `ignore_index=True`. |
| `prune` | Skip upstream evaluation when a usable cached output already exists. |
| `single_flight` | On POSIX, serialize cache misses at selected shared region nodes and retry the cache after acquiring the producer lock. |
| `fuse_bbl_filter` | Compute tax-lot IDs, filter rows, and attach the IDs only to the surviving frame. |
| `fuse_date_filter` | Normalize dates over the original input, filter missing dates, and attach the dates only to surviving rows. |
| `cow_filter` | Skip a separate deep copy after supported row selection on pandas 3 with copy-on-write. |

The workers verify runtime identity using resolved paths, input file signatures, reader
configuration, arguments, and upstream keys. They admit cache entries using the existing
disk budget, Arrow round-trip check, and measured read-back cost. At selected shared nodes, concurrent requests can reuse the first
eligible producer's result. The ordinary cache path remains available without advisory locks. When R2 is enabled alongside
the DAG, an eligible private Parquet read followed by a sample can take the sampled
positions in Arrow before conversion. Public intermediate results and branches retain
their independent cache decisions. Arbitrary Python, feature-engineering functions,
joins, and model training continue to run in the pipeline scripts.

### Elo card sampling

The analyzer recognizes the seeded NumPy selection and sorted row positions
shared by the Elo pipelines. The DAG keys the sampled frame by the Parquet
source, fraction, and seed. With DAG fusion and R2 enabled, eligible reads take
the requested row positions in Arrow before converting them to pandas. A
fraction of 1 keeps the original row order and index. Customer-filtered
transactions, feature engineering, and model training continue to run inside
the original pipeline flow.

### Reuse normalized NYC housing tables

The analyzer can keep the NYC housing read and sample in the same region as the
reviewed tax-lot ID conversion, positive-ID row filter, UTC date normalization,
and missing-date row filter. A hit on the cleaned table skips its eligible
upstream operations. The tax-lot helper is checked against its reviewed original
and R4-rewritten implementations. The runtime keeps the original computation for
other helper implementations. The auxiliary-table loader can also fold exact
lowercasing and space-to-underscore column normalization into its read, sample,
and filter region. Its guarded rewrite requires a simple try block whose
fallback exits without accessing the rewritten dataframe. Assignments observable
in exception handlers or finally blocks keep their original boundaries.

Use `--only dag,R2,R4` to test the combined Parquet sampling and cleaning path.
The operator graph shows the new cleaning stages individually even when the
physical plan caches only the final table. The two normalization/filter fusions
run only when the derived column has a private consumer and the intermediate
does not have its own cache decision. If the output column already exists or
columns are duplicated, the runtime evaluates the original operations.
The logging and viewer counters separate the two fusions from skipped copies.

For a matched comparison with the six-pass plan, keep the same input and options
and run the older pass set with
`--dag-rules cse,fuse,deduplicate,sample_index,prune,single_flight`.
Omit `--dag-rules` to use all nine passes.

### Run the checks directly

Run all seven trajectory audits and produce one HTML viewer per trajectory:

```bash
uv run python tests/manual/test_all_trajectory_dags.py
```

To run only one trajectory, run its file from `tests/manual/`.

| Trajectory | File |
|---|---|
| Home Credit | `test_home_credit_dag.py` |
| UK House Prices | `test_house_price_dag.py` |
| NYC Housing | `test_housing_dag.py` |
| NYC Taxi | `test_nyc_taxi_dag.py` |
| Spaceship Titanic | `test_spaceship_dag.py` |
| TPS December 2021 | `test_tps_dec_dag.py` |
| TPS May 2022 | `test_tps_may_dag.py` |

For example, use `uv run python tests/manual/test_tps_may_dag.py`. The audits check
combined source rewrites and exact preprocessing frame parity on generated inputs.
Each run prints its HTML path. If a trajectory folder is absent from the checkout,
the runner reads its sources from the local `origin/trajectories` ref.

Use `uv run python tests/manual/test_dag_demo.py` to see runtime cache hits and
upstream skips on generated data. Use
`uv run python tests/orchestration/test_combined_optimizer.py` for the
end-to-end tests that enable both the DAG and the original rules.

### Evaluation and ablations

Run the generated fixture to compare the baseline, existing read cache, cache reuse
with pruning, and all DAG passes. It generates `comparison.json` and an interactive
`dag.html` in each DAG run directory.

```bash
uv run python -m deai.optimize dag-demo --out runs/dag-demo --rows 300000
```

For a competition benchmark, use identical data and workload settings for each run.

```bash
uv run python -m deai.optimize run nyc_housing_students --config baseline     --out runs/housing-baseline
uv run python -m deai.optimize run nyc_housing_students --only dag     --baseline runs/housing-baseline/results.json --out runs/housing-dag
```

Use `--dag-rules cse,prune` to isolate reuse, or pass the full rule list minus the rule being tested for a leave-one-out comparison.
Use `--only dag,R2` to measure the interaction with Parquet pushdown. Use
`--enable dag` to add it to the existing plan. Auto mode enables it when there are
at least two shared transform candidates or one with at least three pipeline consumers,
and the supplied profile attributes at least 5% of wall time to CSV/Parquet reads and pandas sampling. The thresholds are
heuristics and can be evaluated across datasets and sizes. With a profile, the plan
also estimates repeated exclusive read/sample work from measured per-call averages.
The estimate assumes equivalent bindings at candidate sites and excludes cache costs.

Each optimized run saves `dag-plan.json` before execution, and `dag.json` and
`dag.html` afterward. The viewer switches between planned operators and observed
worker activity. Report end-to-end wall time, planning overhead, cache hits, pruned
dependencies, peak memory, score parity, ranking, and rollback count. Repeat runs
with separate output directories and use the median before drawing timing
conclusions. The demo validates reuse and operator equivalence on generated data,
while actual speedup depends on the competition workload.

### Audit the trajectory branch

The TPS May and December pipelines use a shared `settings.sample_rows` helper.
The worker checks the helper's implementation and includes its sampling fraction,
seed, and class threshold where applicable in the reuse key. Unrecognized helper
implementations use the original call.

Home Credit uses a conditional seeded sample after reading the application table.
The DAG keeps that condition and preserves the original rows and index at a fraction of 1.
For smaller fractions, R2 can sample in Arrow when the Parquet read is private to
the region. The analyzer follows simple module-level aliases and Home Credit's
configured data root, so a literal path and an alias can share a plan node when
they resolve to the same path. Workers still validate the resolved file identity.

Audit the trajectory folders in the checkout:

```bash
uv run python -m deai.optimize dag-audit *_students --out runs/trajectory-audit --smoke
```

The audit compiles every original and combined optimizer rewrite, checks that the
rewrite agrees with DAG extraction, and writes a graph and viewer per trajectory.
The optional smoke run checks distinct preprocessing regions for exact frame parity
on generated local inputs. Competition score and runtime comparisons require the
original data and model dependencies.
