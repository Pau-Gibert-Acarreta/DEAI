import json

import pytest

from deai.common.trajectory import extract_script_name, load_trajectory, parse_score


def test_parse_score():
    assert parse_score("Final Validation Score: 0.81\n") == 0.81
    assert parse_score("Fold 1 Final Validation Score: 3") is None
    assert parse_score("Final Validation Score: nan?") is None


def test_extract_script_name():
    assert extract_script_name({"file": "pipeline_1_1.py"}) == "pipeline_1_1.py"
    assert extract_script_name("pipeline_1_2") == "pipeline_1_2.py"
    with pytest.raises(ValueError):
        extract_script_name({"script": 3})


def test_load_trajectory_sorts_steps(tmp_path):
    manifest = {"evaluation": {"maximize": False, "metric": "rmse"},
                "steps": [{"step": 2, "pipelines": [{"file": "pipeline_2_1.py"}]},
                          {"step": 1, "pipelines": [{"file": "pipeline_1_1.py"}, {"file": "pipeline_1_2.py"}]}]}
    (tmp_path / "trajectory.json").write_text(json.dumps(manifest))
    traj = load_trajectory(tmp_path)
    assert [p.pipeline_id for p in traj.pipelines()] == ["pipeline_1_1", "pipeline_1_2", "pipeline_2_1"]
    assert traj.maximize is False and traj.metric == "rmse"


@pytest.mark.parametrize("folder", ["spaceship_titanic_students", "house_price_students",
                                    "nyc_housing_students", "nyc_taxi_students"])
def test_repository_trajectories_load(folder):
    from deai.profiling.runner import REPO_ROOT

    if not (REPO_ROOT / folder).exists():
        pytest.skip(f"{folder} not present")
    traj = load_trajectory(REPO_ROOT / folder)
    assert len(traj.pipelines()) >= 19
    assert all((traj.folder / p.file).is_file() for p in traj.pipelines())
