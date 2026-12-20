# DAG integration with the task executor

The task planner builds one script task per pipeline and expresses trajectory step
barriers as dependencies. The executor schedules those tasks and manages process
isolation, thread budgets, memoization, and artifacts. With `--enable dag`, the
preprocessing analyzer also builds an operator graph for each eligible read
region. Workers use that graph to reuse matching intermediate frames. The
optimizer exports both the static operator plan and runtime DAG metrics.

```bash
python -m deai.optimize dag elo_students --out runs/elo-plan.json --html runs/elo-plan.html
python -m deai.optimize plan elo_students --enable dag
```

A custom planner can also supply callable tasks through `--planner module:Class`.
The contract below describes that extension point.

## 1. The contract (`deai/common/tasks.py`)

| piece | meaning | who fills it |
|---|---|---|
| `TaskSpec.task_id` | unique id | planner |
| `TaskSpec.run` | `ScriptRun(script, original, cwd, env)` for a whole script, or `CallableRun(target="pkg.mod:func", kwargs, inputs, outputs, cwd)` for a sub-task | planner |
| `TaskSpec.dependencies` | ids that must finish first (ordering only) | planner |
| `TaskSpec.requires_success` | `True` if this task consumes a predecessor's output: it is skipped if a predecessor failed | planner |
| `TaskSpec.threads` | `ThreadProfile(weight, parallel_fraction, min_threads, max_threads, efficiency)`, i.e. how the task scales | planner |
| `TaskSpec.expected_cache_reads` / `writes` | `ArtifactRef(key, kind)`; reads drive liveness (an artifact is deleted after its last consumer) | planner |
| `TaskSpec.expected_peak_bytes` | RAM estimate for the memory guard | planner (optional) |
| `TaskSpec.pipeline_id`, `group`, `reports_score` | reporting: which pipeline a task belongs to; set `reports_score=True` only on the task that prints `Final Validation Score:` | planner |
| `lineage_key(operation, config, input_keys)` | Merkle key = hash(operation, config, input keys); identical keys mean identical values, without hashing data | helper |

A planner is any class with the constructor below and a `plan() -> TaskGraph` method:

```python
class DagPlanner:
    def __init__(self, trajectory, scripts=None, profile=None, cores=None, steps=None, pipelines=None): ...
    def plan(self) -> TaskGraph: ...
```

`scripts` maps pipeline ids to the rewritten scripts (the code rules R2–R6 have already been
applied), and `profile` is the baseline `profile.json`, or `None`.

## 2. What the runtime guarantees

- **Execution:** each task runs in a persistent worker process whose working directory is
  `run.cwd`, or the trajectory folder if unset. Global state (cwd, `sys.path`, argv, env, warnings,
  pandas options, trajectory modules) is reset after every task.
- **Callable tasks:** `CallableRun` loads every `inputs` key from the artifact store, calls
  `target(**kwargs, **inputs)` and stores the return value under `outputs[0]`, or one value per
  key when there are several outputs. Every load is a fresh copy, so a task can never mutate
  another task's data.
- **Scheduling:** ready tasks start longest-remaining-path first. They are admitted only if
  threads (sum of `min_threads`) and RAM allow it, and threads are re-split by water-filling
  whenever a task starts or finishes.
- **Thread budget:** forest fits, HistGradientBoosting, eligible single-threaded LightGBM
  calls, and sklearn CV helpers can follow the live grant. XGBoost, CatBoost, and BLAS
  retain their own thread settings. See [the optimizer guide](OPTIMIZER.md).
- **Caches:**
  - **File reads:** shared by all workers, with single-flight and liveness from consumer counts.
  - **Fit memo:** class + parameters + data fingerprint; only for a fixed `random_state`.
  - **Artifacts:** deleted after their last consumer.
- **Validation:** every score is checked against the baseline, and a pipeline whose score changed
  is re-run unoptimized.

## 3. Minimal example (a working version is in `tests/orchestration/test_executor.py::test_dag_of_callable_tasks`)

```python
from deai.common.tasks import ArtifactRef, CallableRun, TaskGraph, TaskSpec, ThreadProfile, lineage_key

g = TaskGraph()
k_data = lineage_key("read+clean", {"path": "input/train.csv", "frac": 0.2})
k_feat = lineage_key("features", {"variant": 1}, [k_data])
g.add(TaskSpec("p1.clean", CallableRun("mypkg.ops:clean", {"frac": 0.2}, outputs=(k_data,)),
               threads=ThreadProfile(weight=12), pipeline_id="pipeline_1_1", reports_score=False))
g.add(TaskSpec("p1.features", CallableRun("mypkg.ops:features", inputs={"df": k_data}, outputs=(k_feat,)),
               dependencies=("p1.clean",), requires_success=True,
               expected_cache_reads=(ArtifactRef(k_data),), pipeline_id="pipeline_1_1", reports_score=False))
g.add(TaskSpec("p1.cv", CallableRun("mypkg.ops:cross_validate", inputs={"X": k_feat}),
               dependencies=("p1.features",), requires_success=True,
               threads=ThreadProfile(weight=60, parallel_fraction=0.9, max_threads=12),
               expected_cache_reads=(ArtifactRef(k_feat),), pipeline_id="pipeline_1_1"))
```

Two pipelines that share the cleaning step simply both depend on `p1.clean` and read `k_data`.
That is cross-pipeline reuse with no extra machinery. A shared node counts once in the consumer
counts of each reader.

## 4. Checklist for a new planner

1. **Callables are importable top-level functions**, and kwargs and return values are picklable
   (workers use *spawn* on Windows and macOS).
2. **Keys are stable across processes:** use `lineage_key`, never `id()` or `hash()` of objects.
3. **Every task has a sensible `ThreadProfile`:** `parallel_fraction=0, max_threads=1` for pandas
   work, high for forest/GBDT/CV tasks. If unsure, take `weight` from the profile's per-op times
   (see `deai.orchestration.planner.profile_thread_profile`).
4. **Exactly one task per pipeline prints the score line** and has `reports_score=True`.
5. **Run the equivalence check:** `--config baseline` against your planner, and require identical
   scores and no rollbacks.
6. **Step barriers stay** unless the course protocol allows overlapping steps: add the previous
   step's tasks as dependencies of each step's first tasks, as `InterimPlanner` does.
