"""Thread budget, budget enforcement, single-flight, memoization, liveness and the DAG contract."""

from __future__ import annotations

import itertools
import multiprocessing as mp
import os
import time

import numpy as np
import pandas as pd
import pytest

from deai.common.tasks import (ArtifactRef, CallableRun, GraphError, TaskGraph, TaskSpec, ThreadProfile,
                               lineage_key)
from deai.orchestration.budget import ThreadBudgetManager, makespan, water_fill

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


# ----------------------------------------------------------------------------- water-filling
def _brute_force(profiles, total):
    ids = list(profiles)
    best = float("inf")
    ranges = [range(profiles[i].min_threads, profiles[i].max_threads + 1) for i in ids]
    for combo in itertools.product(*ranges):
        if sum(combo) <= total:
            best = min(best, makespan(profiles, dict(zip(ids, combo))))
    return best


@pytest.mark.parametrize("seed", range(25))
def test_water_fill_matches_brute_force(seed):
    rng = np.random.RandomState(seed)
    profiles = {f"t{i}": ThreadProfile(weight=float(rng.uniform(1, 100)), parallel_fraction=float(rng.choice([0, .3, .9])),
                                       max_threads=int(rng.choice([1, 4, 8])), efficiency=float(rng.uniform(.2, 1)))
                for i in range(rng.randint(1, 4))}
    total = int(rng.randint(len(profiles), 10))
    grant = water_fill(profiles, total)
    assert sum(grant.values()) <= total
    assert makespan(profiles, grant) == pytest.approx(_brute_force(profiles, total), rel=1e-9)


def test_water_fill_never_gives_threads_to_serial_tasks():
    grant = water_fill({"pandas": ThreadProfile(weight=100, parallel_fraction=0.0, max_threads=12),
                        "forest": ThreadProfile(weight=50, parallel_fraction=0.9, max_threads=12)}, 12)
    assert grant["pandas"] == 1 and grant["forest"] == 11


def test_budget_manager_lends_freed_threads():
    ctx = mp.get_context("spawn")
    prof = ThreadProfile(weight=10, parallel_fraction=1.0, max_threads=12, efficiency=1.0)
    m = ThreadBudgetManager(12, 3, ctx)
    m.acquire("a", prof, 0)
    m.acquire("b", prof, 1)
    m.acquire("c", prof, 2)
    assert [m.grants[i] for i in range(3)] == [4, 4, 4]
    m.release("c")  # c finished early: a and b borrow its threads
    assert m.grants[0] + m.grants[1] == 12 and m.grants[2] == 0
    static = ThreadBudgetManager(12, 2, ctx, dynamic=False)
    static.acquire("a", prof, 0)
    static.acquire("b", prof, 1)
    static.release("b")
    assert static.grants[0] == 6  # ablation: no borrowing


# ----------------------------------------------------------------------------- budget enforcement
def test_budget_enforcement_identical_results_and_restores_settings():
    import lightgbm as lgb
    from sklearn.ensemble import RandomForestRegressor

    from deai.codeopt import patches

    rng = np.random.RandomState(0)
    X, y = rng.rand(4000, 10), rng.rand(4000)
    ref_rf = RandomForestRegressor(n_estimators=12, random_state=1, n_jobs=1).fit(X, y).predict(X)
    ref_lgb = lgb.LGBMRegressor(n_estimators=40, verbose=-1, n_jobs=-1).fit(X, y).predict(X)
    grant = {"value": 1}
    patches.install_budget_enforcement(lambda: grant["value"])
    for g in (1, 3):
        grant["value"] = g
        rf = RandomForestRegressor(n_estimators=12, random_state=1, n_jobs=1).fit(X, y)
        assert rf.n_jobs == 1 and np.array_equal(ref_rf, rf.predict(X))
        model = lgb.LGBMRegressor(n_estimators=40, verbose=-1, n_jobs=-1).fit(X, y)
        assert model.n_jobs == -1 and np.array_equal(ref_lgb, model.predict(X))
    assert patches._capped(-1, 4) == 4 and patches._capped(8, 4) == 4 and patches._capped(2, 4) == 2
    params = patches._params_with_threads({"nthread": -1, "n_jobs": 3, "eta": 0.1}, patches._LGB_THREAD_KEYS,
                                          "num_threads", 4)
    assert params == {"eta": 0.1, "num_threads": 4}


# ----------------------------------------------------------------------------- single-flight
def _slow_read(cache_dir, csv, counter, out_q):
    import sys

    sys.path.insert(0, REPO)
    from deai.orchestration import cache

    cache.configure(cache_dir, budget_bytes=10**9, min_seconds=0.0, expected_reads={csv: 4})
    cache.CONFIG.min_gain_ratio = 1e9

    def compute():
        with open(counter, "a", encoding="utf-8") as fh:
            fh.write(".")
        time.sleep(1.0)
        return pd.read_csv(csv)

    out_q.put(int(cache.cached_call("read_csv", csv, {}, compute)["a"].sum()))


def test_single_flight_across_processes(tmp_path):
    csv = tmp_path / "data.csv"
    pd.DataFrame({"a": range(1000)}).to_csv(csv, index=False)
    counter = tmp_path / "computed.txt"
    ctx = mp.get_context("spawn")
    q = ctx.Queue()
    procs = [ctx.Process(target=_slow_read, args=(str(tmp_path / "c"), str(csv), str(counter), q)) for _ in range(4)]
    for p in procs:
        p.start()
    results = [q.get(timeout=120) for _ in procs]
    for p in procs:
        p.join(30)
    assert results == [499500] * 4
    assert counter.read_text() == "."  # computed once, three processes waited
    assert not list((tmp_path / "c").glob("*.arrow"))  # freed after its 4 expected reads


# ----------------------------------------------------------------------------- memoization
def test_fit_memoization(tmp_path):
    from sklearn.ensemble import RandomForestRegressor

    from deai.orchestration import memo

    memo.install(tmp_path / "memo", min_seconds=0.0)
    rng = np.random.RandomState(0)
    X, y = pd.DataFrame(rng.rand(3000, 6)), rng.rand(3000)
    a = RandomForestRegressor(n_estimators=10, random_state=3).fit(X, y)
    hits = memo.STATS["hits"]
    b = RandomForestRegressor(n_estimators=10, random_state=3, n_jobs=4).fit(X, y)  # n_jobs not in the key
    assert memo.STATS["hits"] == hits + 1 and np.array_equal(a.predict(X), b.predict(X))
    b.estimators_[0].tree_.value[:] = 0  # mutating a hit cannot affect the stored entry
    c = RandomForestRegressor(n_estimators=10, random_state=3).fit(X, y)
    assert np.array_equal(a.predict(X), c.predict(X))
    RandomForestRegressor(n_estimators=11, random_state=3).fit(X, y)  # other params: miss
    RandomForestRegressor(n_estimators=10, random_state=3).fit(X.iloc[:2000], y[:2000])  # other data: miss
    assert memo.STATS["hits"] == hits + 2
    before = memo.STATS["uncacheable"]
    RandomForestRegressor(n_estimators=5, random_state=None).fit(X, y)  # nondeterministic: never memoized
    assert memo.STATS["uncacheable"] == before + 1


# ----------------------------------------------------------------------------- DAG contract
def test_graph_validation_and_critical_path():
    g = TaskGraph()
    run = CallableRun("x:y")
    g.add(TaskSpec("a", run, threads=ThreadProfile(weight=5)))
    g.add(TaskSpec("b", run, ("a",), threads=ThreadProfile(weight=1)))
    g.add(TaskSpec("c", run, ("a",), threads=ThreadProfile(weight=7)))
    assert g.critical_path()["a"] == 12
    with pytest.raises(GraphError):
        g.add(TaskSpec("a", run))
    g.add(TaskSpec("d", run, ("missing",)))
    with pytest.raises(GraphError):
        g.validate()
    assert lineage_key("fit", {"k": 1}, ["x"]) == lineage_key("fit", {"k": 1}, ["x"]) != lineage_key("fit", {"k": 2}, ["x"])


def test_dag_of_callable_tasks(tmp_path):
    """What the DAG planner will emit: data dependencies through artifacts, failure propagation."""
    from deai.orchestration.artifacts import ArtifactStore
    from deai.orchestration.executor import Executor

    k_data = lineage_key("load", {"n": 50})
    k_sq, k_cube = lineage_key("square", None, [k_data]), lineage_key("cube", None, [k_data])
    k_sum = lineage_key("sum", None, [k_sq, k_cube])
    mod = "tests.orchestration.dag_toy"
    g = TaskGraph()
    g.add(TaskSpec("load", CallableRun(f"{mod}:load", {"n": 50}, outputs=(k_data,)), reports_score=False))
    for name, key in (("square", k_sq), ("cube", k_cube)):
        g.add(TaskSpec(name, CallableRun(f"{mod}:{name}", inputs={"x": k_data}, outputs=(key,)), ("load",),
                       expected_cache_reads=(ArtifactRef(k_data),), requires_success=True, reports_score=False))
    g.add(TaskSpec("total", CallableRun(f"{mod}:total", inputs={"a": k_sq, "b": k_cube}), ("square", "cube"),
                   expected_cache_reads=(ArtifactRef(k_sq), ArtifactRef(k_cube)), requires_success=True))
    g.add(TaskSpec("boom", CallableRun(f"{mod}:boom"), reports_score=False))
    g.add(TaskSpec("after_boom", CallableRun(f"{mod}:total", inputs={"a": k_sq, "b": k_cube}), ("boom",),
                   requires_success=True))
    store = ArtifactStore(tmp_path / "artifacts")
    config = {"repo_root": REPO, "trajectory_folder": REPO, "code_dirs": [], "preimport": [],
              "patches": {"state_dir": str(tmp_path / "state")}, "artifact_dir": str(tmp_path / "artifacts"),
              "max_jobs": 50, "max_rss_mb": 10**6}
    report = Executor(g, config, total_threads=4, max_workers=2, log_dir=tmp_path, artifact_store=store).run()
    res = {r["task_id"]: r for r in report.results}
    assert res["total"]["status"] == "ok" and res["total"]["score"] == float(sum(i**2 + i**3 for i in range(50)))
    assert res["boom"]["status"] == "failed" and res["after_boom"]["status"] == "skipped"
    assert not store.exists(k_data)  # freed after its last consumer
