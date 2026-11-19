"""End-to-end tests of the stage profiler on a tiny synthetic trajectory.

Run: uv run pytest tests/profiling -q
"""

import json
import textwrap

import pytest

from deai.common.trajectory import load_trajectory
from deai.profiling import analysis, static_reuse
from deai.profiling.runner import RunOptions, run_trajectory

PIPELINE = textwrap.dedent('''
    import numpy as np
    import pandas as pd
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import accuracy_score
    from sklearn.model_selection import StratifiedKFold
    from sklearn.preprocessing import StandardScaler

    def main():
        df = pd.read_csv("input/data.csv")
        df["g_mean"] = df.groupby("g")["a"].transform("mean")
        df["c"] = df["a"].apply(lambda v: v * 2){extra}
        X, y = df[["a", "b", "g_mean", "c"]].to_numpy(), df["y"].to_numpy()
        scores = []
        for tr, va in StratifiedKFold(n_splits=3, shuffle=True, random_state=0).split(X, y):
            scaler = StandardScaler()
            model = LogisticRegression(C={C}, max_iter=200)
            model.fit(scaler.fit_transform(X[tr]), y[tr])
            scores.append(accuracy_score(y[va], model.predict(scaler.transform(X[va]))))
        print(f"Final Validation Score: {{float(np.mean(scores))}}")

    if __name__ == "__main__":
        main()
''')


@pytest.fixture(scope="module")
def toy_trajectory(tmp_path_factory):
    import numpy as np
    import pandas as pd

    folder = tmp_path_factory.mktemp("toy_students")
    (folder / "input").mkdir()
    rng = np.random.default_rng(0)
    n = 600
    df = pd.DataFrame({"a": rng.normal(size=n), "b": rng.normal(size=n), "g": rng.integers(0, 5, n)})
    df["y"] = (df["a"] + 0.5 * df["b"] > 0).astype(int)
    df.to_csv(folder / "input" / "data.csv", index=False)
    (folder / "pipeline_1_1.py").write_text(PIPELINE.format(extra="", C=1.0))
    (folder / "pipeline_1_2.py").write_text(PIPELINE.format(extra="", C=0.5))
    (folder / "pipeline_2_1.py").write_text(PIPELINE.format(extra='\n    df["d"] = df["a"] ** 2', C=1.0))
    manifest = {"name": "toy_students", "evaluation": {"metric": "accuracy", "maximize": True},
                "steps": [{"step": 1, "name": "base", "pipelines": [{"file": "pipeline_1_1.py"},
                                                                     {"file": "pipeline_1_2.py"}]},
                          {"step": 2, "name": "more", "pipelines": [{"file": "pipeline_2_1.py"}]}]}
    (folder / "trajectory.json").write_text(json.dumps(manifest))
    return load_trajectory(folder)


@pytest.fixture(scope="module")
def subprocess_profile(toy_trajectory):
    reps = run_trajectory(toy_trajectory, RunOptions(quiet=True, fingerprint_data=True))
    return analysis.summarize_pipelines(reps)


def test_every_pipeline_reports_score_and_stages(subprocess_profile):
    assert len(subprocess_profile) == 3
    for p in subprocess_profile:
        assert p["status"] == "ok", p.get("error")
        assert 0.5 < p["score"] <= 1.0
        stages = p["stage_wall_s"]
        for stage in ("startup", "import", "io_read", "preprocess", "split", "train", "predict", "evaluate"):
            assert stages[stage] > 0, stage
        # stages partition the process wall time (up to measured profiler work)
        assert abs(sum(stages.values()) + p["profiler_measured_overhead_s"] - p["wall_s"]) < 0.05 * p["wall_s"]


def test_counters_and_ops(subprocess_profile):
    p = subprocess_profile[0]
    assert p["counters"]["io_read"]["files_read"] == 1
    assert p["counters"]["io_read"]["rows_read"] == 600
    assert p["counters"]["train"]["fit_calls"] == 3
    assert p["counters"]["split"]["n_folds"] == 3
    ops = {(o["stage"], o["op"]) for o in p["ops"]}
    assert ("train", "sklearn:LogisticRegression.fit") in ops
    assert ("io_read", "pandas.read_csv") in ops
    assert any(op == "pandas.Series.apply" for _, op in ops)
    assert p["process"]["peak_rss_bytes"] > 10 * 2**20


def test_dynamic_reuse_detects_identical_work(subprocess_profile):
    reuse = analysis.dynamic_reuse(subprocess_profile)
    assert reuse["by_kind"]["read"]["duplicates"] == 2  # same file read by 3 pipelines
    # pipeline_1_1 and pipeline_2_1 fit identical models on ... different data (extra column is unused
    # by X), so their scaled X is identical -> split + fits are duplicates
    assert reuse["by_kind"]["split"]["duplicates"] >= 1
    assert reuse["by_kind"]["fit_transform"]["duplicates"] >= 3
    assert reuse["prefix_reuse"]["saved_s"] > 0


def test_full_analysis_and_static(toy_trajectory, subprocess_profile):
    static = static_reuse.analyze_trajectory(toy_trajectory)
    assert static["within_step"]["mean_prefix_share"] > 0.3
    result = analysis.analyze(subprocess_profile, maximize=True, static=static)
    assert result["quality"]["best_pipeline"] in {"pipeline_1_1", "pipeline_1_2", "pipeline_2_1"}
    assert result["parallelism"]["max_speedup_unlimited_workers"] >= 1.0
    baseline = {"pipelines": subprocess_profile, "quality": result["quality"], "summary": result["summary"]}
    again = analysis.analyze(subprocess_profile, maximize=True, baseline=baseline)
    assert again["metrics"]["predictive_quality_invariance"] is True
    assert again["metrics"]["trajectory_speedup_vs_baseline"] == pytest.approx(1.0)


def test_inprocess_mode_saves_imports(toy_trajectory):
    reps = run_trajectory(toy_trajectory, RunOptions(quiet=True, mode="inprocess"))
    pipelines = analysis.summarize_pipelines(reps)
    assert all(p["status"] == "ok" for p in pipelines)
    first, later = pipelines[0]["stage_wall_s"]["import"], pipelines[1]["stage_wall_s"]["import"]
    assert later < 0.2 * first


def test_lpt_makespan():
    assert analysis.lpt_makespan([4, 3, 3, 2], 2) == 6
    assert analysis.lpt_makespan([5, 1], 8) == 5


def test_score_parity_with_uninstrumented_run(toy_trajectory, subprocess_profile):
    """Instrumentation must never change results: compare with a plain `python pipeline.py`."""
    import subprocess
    import sys

    from deai.common.trajectory import parse_score

    for p in subprocess_profile:
        out = subprocess.run([sys.executable, p["file"]], cwd=toy_trajectory.folder, check=True,
                             capture_output=True, text=True, encoding="utf-8").stdout
        plain = [s for s in map(parse_score, out.splitlines()) if s is not None]
        assert plain == [p["score"]], p["pipeline_id"]


def test_quality_detects_broken_parity():
    base = {"pipelines": [{"pipeline_id": "a", "score": 0.8}, {"pipeline_id": "b", "score": 0.7}],
            "quality": {"best_score": 0.8, "ranking": ["a", "b"]}}
    ok = [{"pipeline_id": "a", "score": 0.8, "status": "ok"},
          {"pipeline_id": "b", "score": 0.7, "status": "ok"}]
    q = analysis.quality(ok, True, base, 1e-9)
    assert q["best_score_within_tolerance"] and q["ranking_preserved"]
    q = analysis.quality([dict(ok[0], score=0.6), ok[1]], True, base, 1e-9)
    assert not q["ranking_preserved"] and q["pipelines_outside_tolerance"] == ["a"]
    assert not q["best_score_within_tolerance"]


def test_wrappers_reraise_and_keep_stack_clean():
    from deai.profiling import hooks
    from deai.profiling import stages as S

    tracer, old = hooks.Tracer(sys_metrics=False), hooks.TRACER
    hooks.TRACER, tracer.active = tracer, True
    try:
        def boom():
            raise KeyError("x")

        with pytest.raises(KeyError):
            hooks.wrap_plain(boom, S.TRAIN, "boom")()
        assert tracer.stack == [] and tracer.stage_calls[S.TRAIN] == 1
    finally:
        hooks.TRACER = old


def test_env_option_sets_workload_variables(monkeypatch):
    from deai.common.runtime import workload_env
    from deai.profiling.__main__ import apply_env, build_parser

    monkeypatch.delenv("TAXI_READ_ROWS", raising=False)
    args = build_parser().parse_args(["suite", "--env", "TAXI_READ_ROWS=300000"])
    apply_env(args.env)
    assert workload_env()["TAXI_READ_ROWS"] == "300000"
    with pytest.raises(SystemExit):
        apply_env(["NO_EQUALS_SIGN"])
