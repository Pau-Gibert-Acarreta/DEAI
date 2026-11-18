"""Legacy parallel trajectory runner (first experiment, Presentation 1).

Moved from the repository root ``fast_trajectory_runner.py`` as a starting
point for the orchestration work (owner: Samar). Shared pieces now live in
``deai.common`` (thread capping, worker env setup, manifest parsing).

Known limitations, to be addressed in the real orchestrator:
* The LPT cost estimate is a keyword heuristic; use measured per-pipeline
  costs from ``python -m deai.profiling run ...`` (profile.json) instead.
* ``sys.exit`` inside a pipeline escapes ``except Exception``.
* No ranking / ``results/summary.json`` is written and failures do not abort.
* The in-memory read cache keeps one copy per worker (RAM x workers).

Usage: uv run python -m deai.orchestration.legacy_fast_runner spaceship_titanic_students
"""

from __future__ import annotations

import contextlib
import io
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

from deai.common.runtime import clamp_threads, prepare_pipeline_env
from deai.common.trajectory import load_trajectory, parse_score

_DF_CACHE: dict = {}


def init_worker(working_dir: str, threads: int):
    """Runs once per worker process (spawned on Windows/macOS: nothing is inherited)."""
    clamp_threads(threads)  # avoid oversubscription: workers x BLAS threads
    prepare_pipeline_env(working_dir)
    import pandas as pd

    real_read_csv = pd.read_csv

    def cached_read_csv(filepath, *args, **kwargs):
        # The key must include the reader arguments: pipelines read the same file
        # with different usecols/nrows (e.g. nyc_taxi).
        key = (str(filepath), repr(args), repr(sorted(kwargs.items())))
        if key not in _DF_CACHE:
            _DF_CACHE[key] = real_read_csv(filepath, *args, **kwargs)
        return _DF_CACHE[key].copy()  # pipelines may mutate their frame

    pd.read_csv = cached_read_csv


def execute_pipeline_in_process(args):
    script_name, est_cost, traj_dir = args
    script_path = Path(traj_dir) / script_name
    code_obj = compile(script_path.read_text(encoding="utf-8"), filename=str(script_path), mode="exec")
    exec_globals = {"__name__": "__main__", "__file__": str(script_path), "__doc__": None, "__package__": None}
    stdout_buf = io.StringIO()
    start = time.perf_counter()
    retcode, error_msg = 0, ""
    try:
        with contextlib.redirect_stdout(stdout_buf), contextlib.redirect_stderr(stdout_buf):
            exec(code_obj, exec_globals)
    except BaseException:  # includes SystemExit from pipelines
        import traceback

        retcode, error_msg = 1, traceback.format_exc()
    finally:
        exec_globals.clear()
    elapsed = time.perf_counter() - start
    output = stdout_buf.getvalue()
    score = next((s for s in map(parse_score, output.splitlines()) if s is not None), None)
    return script_name, elapsed, est_cost, retcode, score, error_msg or output


def estimate_task_cost(script_path: Path) -> int:
    """Keyword heuristic from the first experiment (replace with profiler costs)."""
    try:
        code = script_path.read_text(encoding="utf-8")
    except OSError:
        return 1
    cost = 1
    if "RandomForest" in code:
        cost += 10
    elif "HistGradientBoosting" in code or "LGBM" in code:
        cost += 6
    elif "SVC" in code:
        cost += 8
    elif "Voting" in code or "Stacking" in code or "blend" in script_path.name.lower():
        cost += 12
    elif "LogisticRegression" in code or "Ridge" in code:
        cost += 2
    if "n_splits=5" in code:
        cost *= 5
    elif "n_splits=3" in code:
        cost *= 3
    return cost


def run(trajectory_dir: str, threads_per_worker: int = 1):
    trajectory = load_trajectory(trajectory_dir)
    cores = os.cpu_count() or 4
    by_step = trajectory.pipelines_by_step()
    pool_size = min(cores, max(len(v) for v in by_step.values()))
    print(f"[INFO] in-process runner | cores: {cores} | workers: {pool_size}")
    total_start = time.perf_counter()
    with ProcessPoolExecutor(max_workers=pool_size, initializer=init_worker,
                             initargs=(str(trajectory.folder), threads_per_worker)) as executor:
        for step, refs in by_step.items():
            tasks = sorted(((r.file, estimate_task_cost(trajectory.folder / r.file), str(trajectory.folder))
                            for r in refs), key=lambda t: t[1], reverse=True)
            print(f"\n[STEP {step}] {refs[0].step_name} ({len(tasks)} variants)")
            futures = [executor.submit(execute_pipeline_in_process, task) for task in tasks]
            for future in as_completed(futures):  # barrier between steps
                name, elapsed, _cost, retcode, score, details = future.result()
                if retcode == 0:
                    print(f"  [OK]   {name:<16} {elapsed:6.2f}s | score {score}")
                else:
                    print(f"  [FAIL] {name:<16}\n{details}")
    print(f"\n[SUMMARY] trajectory finished in {time.perf_counter() - total_start:.2f}s")


if __name__ == "__main__":
    run(sys.argv[1] if len(sys.argv) > 1 else "spaceship_titanic_students")
