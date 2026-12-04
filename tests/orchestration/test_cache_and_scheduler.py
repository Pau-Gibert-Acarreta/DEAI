"""Read cache admission/exactness, planner decisions and the worker/scheduler end to end."""

from __future__ import annotations

import json
import os
import time

import numpy as np
import pandas as pd
import pytest

from deai.orchestration import cache


@pytest.fixture()
def fresh_cache(tmp_path):
    saved = (cache.CONFIG.enabled, cache.CONFIG.directory, cache.CONFIG.min_hits, cache.CONFIG.min_seconds,
             cache.CONFIG.min_gain_ratio)
    cache.configure(tmp_path / "cache", budget_bytes=10**9, min_hits=2, min_seconds=0.0)
    cache.CONFIG.min_gain_ratio = 1e9  # tiny test files: skip the benefit check here
    cache.STATS.clear()
    yield tmp_path
    (cache.CONFIG.enabled, cache.CONFIG.directory, cache.CONFIG.min_hits, cache.CONFIG.min_seconds,
     cache.CONFIG.min_gain_ratio) = saved


def test_entry_not_admitted_when_loading_is_not_cheaper(fresh_cache):
    path = _csv(fresh_cache)
    cache.CONFIG.min_gain_ratio = 0.0  # loading can never beat reading
    key = cache.make_key("read_csv", path, {})
    cache._count_hit(key)
    cache._count_hit(key)
    assert not cache.store("read_csv", path, {}, None, pd.read_csv(path), 1.0)
    assert cache._paths(key)[2].exists() and cache.STATS["not_beneficial"] == 1


def _csv(tmp_path):
    path = tmp_path / "data.csv"
    rng = np.random.RandomState(0)
    pd.DataFrame({"a": rng.randint(0, 9, 2000), "b": rng.choice(["x", "y", None], 2000),
                  "c": rng.rand(2000)}).to_csv(path, index=False)
    return path


def test_second_hit_admission_and_identical_results(fresh_cache):
    path = _csv(fresh_cache)
    read = cache._wrap_reader(pd.read_csv, "read_csv")
    expected = pd.read_csv(path, usecols=["a", "b"])
    first = read(str(path), usecols=["a", "b"])  # seen once: not admitted
    assert not list(cache.CONFIG.directory.glob("*.arrow"))
    second = read(str(path), usecols=["a", "b"])  # seen twice: admitted
    assert len(list(cache.CONFIG.directory.glob("*.arrow"))) == 1
    third = read(str(path), usecols=["a", "b"])  # served from disk
    assert cache.STATS["hits"] == 1
    for frame in (first, second, third):
        assert cache.frames_identical(expected, frame)
    other = read(str(path), usecols=["a"])  # different arguments -> different key
    assert cache.frames_identical(pd.read_csv(path, usecols=["a"]), other)


def test_changed_file_invalidates_key(fresh_cache):
    path = _csv(fresh_cache)
    k1 = cache.make_key("read_csv", path, {})
    time.sleep(0.01)
    path.write_text(path.read_text(encoding="utf-8") + "1,x,0.5\n", encoding="utf-8")
    assert cache.make_key("read_csv", path, {}) != k1
    assert cache.make_key("read_csv", path, {"f": object()}) is None  # unkeyable arguments


def test_budget_eviction(fresh_cache):
    path = _csv(fresh_cache)
    frame = pd.read_csv(path)
    for i in range(3):
        cache._count_hit(cache.make_key("read_csv", path, {"i": i}))
        cache._count_hit(cache.make_key("read_csv", path, {"i": i}))
        cache.store("read_csv", path, {"i": i}, None, frame, 1.0)
    one = max(p.stat().st_size for p in cache.CONFIG.directory.glob("*.arrow"))
    cache.CONFIG.budget_bytes = one * 2
    cache._evict()
    assert cache.disk_usage() <= one * 2


def test_planner_uses_workload_not_dataset(tmp_path):
    from deai.codeopt.analyzer import plan_trajectory
    from deai.common.trajectory import load_trajectory

    traj = _toy_trajectory(tmp_path, forest=True)
    pipes = [{"pipeline_id": f"pipeline_{s}_{v}", "wall_s": 100.0, "score": 1.0, "events": [],
              "stage_wall_s": {"import": 1.0, "train": 95.0},
              "process": {"peak_tree_rss_bytes": 10**8},
              "ops": [{"op": "sklearn:BaseForest.fit", "excl_s": 95.0, "cpu_excl_s": 94.0, "calls": 5}]}
             for s in (1, 2) for v in (1, 2)]
    heavy = plan_trajectory(traj, {"pipelines": pipes, "analysis": {}}, cores=8, ram_bytes=16 * 1024**3)
    assert heavy.forest_threads > 1 and heavy.workers * heavy.forest_threads <= 8
    for p in pipes:  # same code, tiny workload: forest fit no longer worth threads
        p["ops"][0].update(excl_s=0.2, cpu_excl_s=0.2)
        p["wall_s"], p["stage_wall_s"] = 3.0, {"import": 2.0, "train": 0.2}
    light = plan_trajectory(traj, {"pipelines": pipes, "analysis": {}}, cores=8, ram_bytes=16 * 1024**3)
    assert light.forest_threads == 0 and light.warm
    big_ram = [dict(p, process={"peak_tree_rss_bytes": 12 * 1024**3}) for p in pipes]
    assert plan_trajectory(traj, {"pipelines": big_ram, "analysis": {}}, cores=8,
                           ram_bytes=16 * 1024**3).workers == 1  # memory caps inter-pipeline parallelism


def _toy_trajectory(tmp_path, forest=False):
    from deai.common.trajectory import load_trajectory

    folder = tmp_path / "toy_students"
    folder.mkdir()
    (folder / "settings.py").write_text("import os\nFACTOR = float(os.environ.get('TOY_FACTOR', '1'))\n",
                                        encoding="utf-8")
    model = ("from sklearn.ensemble import RandomForestRegressor\n"
             "m = RandomForestRegressor(n_estimators=8, random_state=0, n_jobs=1).fit(X, y)\n"
             "score = float(m.predict(X[:5]).sum())\n") if forest else "score = float(y.sum())\n"
    steps = []
    for s in (1, 2):
        names = []
        for v in (1, 2):
            name = f"pipeline_{s}_{v}.py"
            (folder / name).write_text(
                "import numpy as np\nimport pandas as pd\nfrom settings import FACTOR\n"
                f"rng = np.random.RandomState({s * 10 + v})\nX = rng.rand(200, 3)\ny = X[:, 0] * FACTOR\n"
                + model + "print(f'Final Validation Score: {score}')\n", encoding="utf-8")
            names.append({"file": name, "artifact_dependencies": []})
        steps.append({"step": s, "name": f"s{s}", "pipelines": names})
    (folder / "trajectory.json").write_text(json.dumps(
        {"name": "toy", "schema_version": 1, "execution": {}, "evaluation": {"maximize": True}, "steps": steps}),
        encoding="utf-8")
    return load_trajectory(folder)


@pytest.mark.parametrize("warm", [False, True])
def test_scheduler_runs_steps_in_parallel_with_isolation(tmp_path, warm):
    from deai.orchestration.scheduler import Job, Scheduler, idle_fraction

    traj = _toy_trajectory(tmp_path)
    repo = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    config = {"repo_root": repo, "trajectory_folder": str(traj.folder), "code_dirs": [],
              "preimport": ["numpy", "pandas"] if warm else [], "thread_caps": 1,
              "patches": {"state_dir": str(tmp_path / "state")}, "max_jobs": 10 if warm else 1,
              "max_rss_mb": 10**6}
    steps = []
    for step, refs in sorted(traj.pipelines_by_step().items()):
        steps.append([Job(r.pipeline_id, r.step, str(traj.folder / r.file), str(traj.folder / r.file),
                          str(tmp_path / f"{r.pipeline_id}.log"), expected_peak_bytes=10**8,
                          env={"TOY_FACTOR": "2"} if r.pipeline_id == "pipeline_2_1" else {})
                      for r in refs])
    sched = Scheduler(config, workers=2)
    results = {r["pipeline_id"]: r for r in sched.run_steps(steps)}
    assert all(r["status"] == "ok" for r in results.values()), results
    expected = {f"pipeline_{s}_{v}": float((np.random.RandomState(s * 10 + v).rand(200, 3)[:, 0]
                                            * (2 if (s, v) == (2, 1) else 1)).sum()) for s in (1, 2) for v in (1, 2)}
    for pid, value in expected.items():  # settings.py re-read per pipeline: env change only affects 2_1
        assert results[pid]["score"] == pytest.approx(value, rel=1e-12)
    step1_end = max(r["end_s"] for r in results.values() if r["step"] == 1)
    assert all(r["start_s"] >= step1_end for r in results.values() if r["step"] == 2)  # barrier
    assert idle_fraction(sched.timeline, 2) is not None


def test_scheduler_uses_worker_rss_when_process_listing_is_denied(monkeypatch):
    from types import SimpleNamespace
    from unittest.mock import Mock

    from deai.orchestration import scheduler

    process = Mock()
    process.children.side_effect = PermissionError("process enumeration denied")
    process.memory_info.return_value = SimpleNamespace(rss=1024)
    worker = scheduler._Worker.__new__(scheduler._Worker)
    worker.ps = process
    if scheduler.psutil is None:
        monkeypatch.setattr(scheduler, "psutil", SimpleNamespace(
            AccessDenied=PermissionError, NoSuchProcess=ProcessLookupError,
        ))

    assert worker.rss_tree() == 1024
