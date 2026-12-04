"""Worker process: runs pipelines like ``cd <folder> && python pipeline.py``, optionally warm.

Started by :mod:`deai.orchestration.scheduler` with the *spawn* method (identical on Windows,
macOS and Linux). Keep the module-level imports light: thread caps must be set before numpy and
friends load.

* **Import cache (warm worker):** the worker imports the trajectory's heavy modules once
  (``preimport``), then runs many pipelines. A pipeline's own ``import`` statements become cheap
  dictionary lookups. Isolation between pipelines: cwd, ``sys.path``, ``sys.argv``,
  ``os.environ``, warnings filters and pandas options are restored, and modules that belong to the
  trajectory (e.g. ``settings``) are unloaded so they re-read the environment. The worker
  recycles itself after ``max_jobs`` pipelines or when its memory exceeds ``max_rss_mb``.
* **Cold mode** (``warm=False``): one fresh process per pipeline, which matches ``run_trajectory.py``.
* Pipeline stdout/stderr (including C-level output from LightGBM etc.) go to a per-pipeline log
  via file-descriptor redirection; the score is parsed from that log.
"""

from __future__ import annotations

import os
import sys
import time


def _apply_thread_caps(threads):
    if threads:
        for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
                     "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
            os.environ[name] = str(int(threads))


def _counter_snapshot():
    from deai.codeopt import helpers, patches
    from deai.orchestration import cache

    return {"helpers": dict(helpers.STATS), "patches": dict(patches.STATS), "cache": dict(cache.STATS)}


def _counter_delta(before, after):
    out = {}
    for group, values in after.items():
        diff = {k: v - before.get(group, {}).get(k, 0) for k, v in values.items()}
        diff = {k: v for k, v in diff.items() if v}
        if diff:
            out[group] = diff
    return out


def _setup(config) -> dict:
    """Thread caps, pre-imports and patches. Returns timing info."""
    t0 = time.perf_counter()
    repo = config["repo_root"]
    if repo not in sys.path:
        sys.path.insert(0, repo)
    _apply_thread_caps(config.get("thread_caps"))
    imported, failed = [], []
    for name in config.get("preimport") or []:
        try:
            __import__(name)
            imported.append(name)
        except Exception:  # noqa: BLE001 - a module a pipeline imports lazily may be missing
            failed.append(name)
    patches_cfg = config.get("patches") or {}
    installed = []
    if patches_cfg.get("cache") or patches_cfg.get("dag"):
        from deai.orchestration import cache

        c = patches_cfg.get("cache") or patches_cfg["dag"]
        cache.configure(c["dir"], c.get("budget_bytes"), c.get("min_hits", 2), c.get("min_seconds", 0.5))
        if patches_cfg.get("cache"):
            installed.append("cache")
    elif patches_cfg.get("state_dir"):
        from deai.orchestration import cache

        cache.configure(patches_cfg["state_dir"], enabled=False)
    if patches_cfg.get("polars"):
        from deai.codeopt import patches

        if patches.install_polars_readers():
            installed.append("R7")
    if patches_cfg.get("cache"):  # cache outermost: a hit skips Polars/pandas entirely
        from deai.orchestration import cache

        cache.patch_pandas()
    if patches_cfg.get("dag"):
        from deai.orchestration import dag

        options = patches_cfg["dag"]
        dag.patch_pandas(reuse=options.get("reuse", True), parquet_pushdown=options.get("parquet_pushdown", False))
        installed.append("dag")
    if patches_cfg.get("forest_threads", 0) > 1:
        from deai.codeopt import patches

        if patches.install_thread_budget(int(patches_cfg["forest_threads"])):
            installed.append("R1")
    return {"setup_s": time.perf_counter() - t0, "preimported": imported, "preimport_failed": failed,
            "patches": installed}


def _reset_state(snapshot, folders):
    import warnings

    os.chdir(snapshot["cwd"])
    sys.path[:] = snapshot["path"]
    sys.argv[:] = snapshot["argv"]
    os.environ.clear()
    os.environ.update(snapshot["environ"])
    warnings.filters[:] = snapshot["warnings"]
    for name, module in list(sys.modules.items()):
        file = getattr(module, "__file__", None) or ""
        if name not in snapshot["modules"] and file and any(
                os.path.abspath(file).startswith(f) for f in folders):
            del sys.modules[name]
    pd = sys.modules.get("pandas")
    if pd is not None:
        try:
            pd.reset_option("all")
        except Exception:  # noqa: BLE001
            pass
    mpl = sys.modules.get("matplotlib.pyplot")
    if mpl is not None:
        try:
            mpl.close("all")
        except Exception:  # noqa: BLE001
            pass
    import gc

    gc.collect()


def run_job(job, config) -> dict:
    """Run one pipeline in this process and restore the process state afterwards."""
    import runpy
    import traceback
    import warnings

    from deai.common.trajectory import parse_score

    folder = os.path.abspath(config["trajectory_folder"])
    folders = [folder + os.sep] + [os.path.abspath(f) + os.sep for f in config.get("code_dirs", [])]
    snapshot = {"cwd": os.getcwd(), "path": list(sys.path), "argv": list(sys.argv),
                "environ": dict(os.environ), "warnings": list(warnings.filters),
                "modules": set(sys.modules)}
    dag_nodes = None
    if config.get("patches", {}).get("dag"):
        from deai.orchestration import dag

        dag_nodes = dag.begin_pipeline(config.get("dag_policies", {}).get(job["pipeline_id"], {}))
    counters_before = _counter_snapshot()
    os.environ.update(job.get("env") or {})
    os.chdir(folder)
    sys.path.insert(0, folder)
    sys.argv[:] = [job["original"]]

    log = open(job["log"], "w", encoding="utf-8", errors="replace")  # noqa: SIM115
    sys.stdout.flush()
    sys.stderr.flush()
    saved = os.dup(1), os.dup(2)
    os.dup2(log.fileno(), 1)
    os.dup2(log.fileno(), 2)
    status, error = "ok", None
    c0, t0 = time.process_time(), time.perf_counter()
    try:
        runpy.run_path(job["script"], run_name="__main__")
    except SystemExit as exc:
        if exc.code not in (None, 0):
            status, error = "failed", f"SystemExit({exc.code})"
    except BaseException as exc:  # noqa: BLE001 - report every pipeline failure
        status, error = "failed", f"{type(exc).__name__}: {exc}"
        traceback.print_exc()
    wall = time.perf_counter() - t0
    cpu = time.process_time() - c0
    sys.stdout.flush()
    sys.stderr.flush()
    os.dup2(saved[0], 1)
    os.dup2(saved[1], 2)
    os.close(saved[0])
    os.close(saved[1])
    log.close()
    _reset_state(snapshot, folders)

    score = None
    with open(job["log"], encoding="utf-8", errors="replace") as fh:
        for line in fh:
            parsed = parse_score(line)
            if parsed is not None:
                score = parsed
    if status == "ok" and score is None:
        status, error = "failed", "no 'Final Validation Score:' line"
    return {"pipeline_id": job["pipeline_id"], "status": status, "error": error, "score": score,
            "wall_s": wall, "cpu_s": cpu, "pid": os.getpid(),
            "counters": _counter_delta(counters_before, _counter_snapshot()),
            **({"dag_nodes": list(dag_nodes.values())} if dag_nodes is not None else {})}


def worker_main(conn, config) -> None:
    """Process entry point: set up once, then serve jobs until told to stop or recycled."""
    info = _setup(config)
    conn.send({"ready": True, **info})
    jobs = 0
    try:
        import psutil
    except ImportError:  # pragma: no cover
        psutil = None
    while True:
        job = conn.recv()
        if job is None:
            break
        try:
            result = run_job(job, config)
        except Exception as exc:  # noqa: BLE001 - harness problem: report it, keep the worker alive
            result = {"pipeline_id": job["pipeline_id"], "status": "failed", "score": None, "wall_s": 0.0,
                      "cpu_s": 0.0, "error": f"worker error: {type(exc).__name__}: {exc}", "counters": {}}
        jobs += 1
        rss_mb = psutil.Process().memory_info().rss / 1e6 if psutil else 0.0
        recycle = jobs >= config.get("max_jobs", 10**9) or rss_mb > config.get("max_rss_mb", 10**9)
        result.update({"worker_rss_after_mb": rss_mb, "recycle": recycle})
        conn.send(result)
        if recycle:
            break
    conn.close()
