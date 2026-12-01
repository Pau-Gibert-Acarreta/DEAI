"""Interim planner: barrier dependencies, thread profiles, expected file reads."""

from __future__ import annotations

import json

from deai.common.trajectory import load_trajectory
from deai.orchestration.planner import InterimPlanner, expected_file_reads, profile_thread_profile, static_profile


def _traj(tmp_path):
    folder = tmp_path / "toy_students"
    folder.mkdir()
    (folder / "pipeline_1_1.py").write_text("import pandas as pd\ndf = pd.read_csv('input/a.csv')\n", encoding="utf-8")
    (folder / "pipeline_1_2.py").write_text(
        "import pandas as pd\nfrom sklearn.ensemble import RandomForestRegressor\n"
        "df = pd.read_csv('input/a.csv')\nRandomForestRegressor(n_jobs=1)\n", encoding="utf-8")
    (folder / "pipeline_2_1.py").write_text("x = 1\n", encoding="utf-8")
    steps = [{"step": 1, "pipelines": [{"file": "pipeline_1_1.py"}, {"file": "pipeline_1_2.py"}]},
             {"step": 2, "pipelines": [{"file": "pipeline_2_1.py"}]}]
    (folder / "trajectory.json").write_text(json.dumps({"name": "t", "steps": steps}), encoding="utf-8")
    return load_trajectory(folder)


def test_interim_planner_graph(tmp_path):
    graph = InterimPlanner(_traj(tmp_path), cores=8).plan()
    assert graph.tasks["pipeline_2_1"].dependencies == ("pipeline_1_1", "pipeline_1_2")  # barrier
    assert graph.tasks["pipeline_1_1"].dependencies == ()
    assert graph.tasks["pipeline_1_1"].threads.max_threads == 1  # pure pandas
    assert graph.tasks["pipeline_1_2"].threads.max_threads == 8  # forest: scalable
    reads = expected_file_reads(graph)
    assert list(reads.values()) == [2] and next(iter(reads)).endswith("a.csv")


def test_profile_based_thread_profile():
    pipe = {"wall_s": 100.0, "ops": [{"op": "sklearn:BaseForest.fit", "excl_s": 80.0, "cpu_excl_s": 79.0},
                                     {"op": "pandas.Series.map", "excl_s": 10.0, "cpu_excl_s": 10.0}]}
    prof = profile_thread_profile(pipe, 12)
    # 80 % parallel at the measured forest efficiency (4.96x at 12 threads): 20 + 80 / 4.96 = 36.1 s
    assert abs(prof.parallel_fraction - 0.8) < 1e-9 and abs(prof.time(12) - 36.129) < 0.01
    serial = profile_thread_profile({"wall_s": 50.0, "ops": [{"op": "pandas.str.contains", "excl_s": 40.0,
                                                              "cpu_excl_s": 40.0}]}, 12)
    assert serial.max_threads == 1
    gbdt = profile_thread_profile({"wall_s": 30.0, "ops": [{"op": "lightgbm.train", "excl_s": 20.0,
                                                            "cpu_excl_s": 180.0}]}, 12)
    assert gbdt.max_threads == 12 and gbdt.weight > 30.0  # single-thread time > measured wall
    assert static_profile("x = 1", 12).parallel_fraction == 0.0
