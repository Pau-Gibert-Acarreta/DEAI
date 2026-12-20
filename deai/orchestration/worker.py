"""Worker process: executes tasks (whole scripts today, DAG callables later), optionally warm.

Started by :mod:`deai.orchestration.executor` with the *spawn* method (identical on Windows,
macOS and Linux). Keep module-level imports light.

* **Import cache (warm worker):** the worker imports the trajectory's heavy modules once
  (``preimport``), then runs many tasks. Isolation between tasks: cwd, ``sys.path``, ``sys.argv``,
  ``os.environ``, warnings filters and pandas options are restored, and modules that belong to the
  trajectory (e.g. ``settings``) are unloaded so they re-read the environment. The worker recycles
  itself after ``max_jobs`` tasks or when its memory exceeds ``max_rss_mb``.
* **Thread budget:** the worker owns slot ``slot`` of the shared grant array. Patched heavy calls
  read ``grants[slot]`` when they start (:func:`deai.codeopt.patches.install_budget_enforcement`).
  BLAS thread pools are never changed (their results depend on the thread count).
* **Caches:** file reads (:mod:`deai.orchestration.cache`) and fit memoization
  (:mod:`deai.orchestration.memo`) are shared with all other workers through the state directory.
* Task stdout/stderr (including C-level output from LightGBM etc.) go to a per-task log via
  file-descriptor redirection; a script's score is parsed from that log.
"""

from __future__ import annotations

import os
import sys
import time


def _counter_snapshot():
    from deai.codeopt import helpers, patches
    from deai.orchestration import cache, memo

    return {"helpers": dict(helpers.STATS), "patches": dict(patches.STATS), "cache": dict(cache.STATS),
            "memo": dict(memo.STATS)}


def _counter_delta(before, after):
    out = {}
    for group, values in after.items():
        diff = {k: v - before.get(group, {}).get(k, 0) for k, v in values.items()}
        diff = {k: v for k, v in diff.items() if v}
        if diff:
            out[group] = diff
    return out


class _Grant:
    """Reads this worker's live thread grant from the shared array."""

    def __init__(self, grants, slot, fallback):
        self.grants, self.slot, self.fallback = grants, slot, fallback

    def __call__(self) -> int:
        if self.grants is None:
            return self.fallback
        value = self.grants[self.slot]
        return value if value > 0 else self.fallback


def _setup(config, grants=None, slot=0) -> dict:
    """Pre-imports and patches. Returns timing info."""
    t0 = time.perf_counter()
    repo = config["repo_root"]
    if repo not in sys.path:
        sys.path.insert(0, repo)
    imported, failed = [], []
    for name in config.get("preimport") or []:
        try:
            __import__(name)
            imported.append(name)
        except Exception:  # noqa: BLE001 - a module a pipeline imports lazily may be missing
            failed.append(name)
    p = config.get("patches") or {}
    installed = []
    from deai.orchestration import cache

    if p.get("cache") or p.get("dag"):
        c = p.get("cache") or p["dag"]
        cache.configure(c["dir"], c.get("budget_bytes"), c.get("min_hits", 2), c.get("min_seconds", 0.5),
                        expected_reads=c.get("expected_reads"))
        if p.get("cache"):
            installed.append("cache")
    elif p.get("state_dir"):
        cache.configure(p["state_dir"], enabled=False)
    if p.get("polars"):
        from deai.codeopt import patches

        if patches.install_polars_readers():
            installed.append("R7")
    if p.get("cache"):  # cache outermost: a hit skips Polars/pandas entirely
        cache.patch_pandas()
    if p.get("dag"):
        from deai.orchestration import dag

        options = p["dag"]
        dag.patch_pandas(reuse=options.get("reuse", True), parquet_pushdown=options.get("parquet_pushdown", False))
        installed.append("dag")
    if p.get("thread_budget"):
        from deai.codeopt import patches

        if p.get("static_threads"):  # fixed split (ablation): every task gets the same threads
            get_grant = _Grant(None, slot, int(p["static_threads"]))
        else:
            get_grant = _Grant(grants, slot, int(p.get("default_threads") or 1))
        # lazy: a wrapper is installed when the pipeline first imports its library
        installed += [f"budget:{name}" for name in patches.install_budget_enforcement_lazy(get_grant)]
    if p.get("memo"):  # after the budget wrappers, so a memo hit skips the fit entirely
        from deai.orchestration import memo

        installed += [f"memo:{name}" for name in memo.install(p["memo"]["dir"], p["memo"].get("min_seconds", 0.5))]
    return {"setup_s": time.perf_counter() - t0, "preimported": imported, "preimport_failed": failed,
            "patches": installed, "slot": slot}


def _reset_state(snapshot, folders):
    import warnings

    os.chdir(snapshot["cwd"])
    sys.path[:] = snapshot["path"]
    sys.argv[:] = snapshot["argv"]
    os.environ.clear()
    os.environ.update(snapshot["environ"])
    warnings.filters[:] = snapshot["warnings"]
    keep_roots = _protected_roots()
    for name, module in list(sys.modules.items()):
        file = getattr(module, "__file__", None) or ""
        if name in snapshot["modules"] or not file or name.split(".")[0] == "deai":
            continue
        path = os.path.abspath(file)
        if any(path.startswith(f) for f in folders) and not any(path.startswith(r) for r in keep_roots):
            del sys.modules[name]  # task-local module (e.g. settings.py): re-imported fresh next time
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


def _protected_roots() -> list[str]:
    """Installed packages are never unloaded (C extensions such as numpy cannot be loaded twice)."""
    import site
    import sysconfig

    roots = {sys.prefix, sys.base_prefix, sysconfig.get_paths().get("purelib", ""),
             sysconfig.get_paths().get("platlib", "")}
    try:
        roots.update(site.getsitepackages())
    except AttributeError:  # pragma: no cover - virtualenv without getsitepackages
        pass
    return [os.path.abspath(r) + os.sep for r in roots if r]


def _run_script(run: dict):
    import runpy

    sys.argv[:] = [run["original"]]
    runpy.run_path(run["script"], run_name="__main__")


def _run_callable(run: dict, config):
    import importlib

    from deai.orchestration.artifacts import ArtifactStore

    store = ArtifactStore(config["artifact_dir"])
    module, _, name = run["target"].partition(":")
    func = importlib.import_module(module)
    for part in name.split("."):
        func = getattr(func, part)
    kwargs = dict(run.get("kwargs") or {})
    kwargs.update({param: store.get(key) for param, key in (run.get("inputs") or {}).items()})
    result = func(**kwargs)
    outputs = list(run.get("outputs") or [])
    if len(outputs) == 1:
        store.put(outputs[0], result)
    elif outputs:
        for key, value in zip(outputs, result, strict=True):
            store.put(key, value)


def run_job(job, config) -> dict:
    """Run one task in this process and restore the process state afterwards."""
    import traceback
    import warnings

    from deai.common.trajectory import parse_score

    run = job["run"]
    folder = os.path.abspath(run.get("cwd") or config["trajectory_folder"])
    folders = [folder + os.sep] + [os.path.abspath(f) + os.sep for f in config.get("code_dirs", [])]
    snapshot = {"cwd": os.getcwd(), "path": list(sys.path), "argv": list(sys.argv),
                "environ": dict(os.environ), "warnings": list(warnings.filters),
                "modules": set(sys.modules)}
    dag_nodes = None
    if config.get("patches", {}).get("dag"):
        from deai.orchestration import dag

        dag_nodes = dag.begin_pipeline(config.get("dag_policies", {}).get(job.get("pipeline_id") or job["task_id"], {}))
    counters_before = _counter_snapshot()
    os.environ.update(run.get("env") or {})
    os.chdir(folder)
    sys.path.insert(0, folder)

    log = open(job["log"], "w", encoding="utf-8", errors="replace")  # noqa: SIM115
    sys.stdout.flush()
    sys.stderr.flush()
    saved = os.dup(1), os.dup(2)
    os.dup2(log.fileno(), 1)
    os.dup2(log.fileno(), 2)
    status, error = "ok", None
    c0, t0 = time.process_time(), time.perf_counter()
    try:
        if run["kind"] == "script":
            _run_script(run)
        else:
            _run_callable(run, config)
    except SystemExit as exc:
        if exc.code not in (None, 0):
            status, error = "failed", f"SystemExit({exc.code})"
    except BaseException as exc:  # noqa: BLE001 - report every task failure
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
    if job.get("reports_score", True):
        with open(job["log"], encoding="utf-8", errors="replace") as fh:
            for line in fh:
                parsed = parse_score(line)
                if parsed is not None:
                    score = parsed
        if status == "ok" and score is None:
            status, error = "failed", "no 'Final Validation Score:' line"
    return {"task_id": job["task_id"], "pipeline_id": job.get("pipeline_id") or job["task_id"],
            "status": status, "error": error, "score": score, "wall_s": wall, "cpu_s": cpu,
            "pid": os.getpid(), "counters": _counter_delta(counters_before, _counter_snapshot()),
            **({"dag_nodes": list(dag_nodes.values())} if dag_nodes is not None else {})}


def worker_main(conn, config, grants=None, slot=0) -> None:
    """Process entry point: set up once, then serve jobs until told to stop or recycled."""
    info = _setup(config, grants, slot)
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
            result = {"task_id": job["task_id"], "pipeline_id": job.get("pipeline_id") or job["task_id"],
                      "status": "failed", "score": None, "wall_s": 0.0, "cpu_s": 0.0,
                      "error": f"worker error: {type(exc).__name__}: {exc}", "counters": {}}
        jobs += 1
        rss_mb = psutil.Process().memory_info().rss / 1e6 if psutil else 0.0
        recycle = jobs >= config.get("max_jobs", 10**9) or rss_mb > config.get("max_rss_mb", 10**9)
        result.update({"worker_rss_after_mb": rss_mb, "recycle": recycle})
        conn.send(result)
        if recycle:
            break
    conn.close()
