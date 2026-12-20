"""Shared runner for the directly executable trajectory checks."""

import io
import json
import subprocess
import sys
import tarfile
import tempfile
from pathlib import Path, PurePosixPath

ROOT = Path(__file__).resolve().parents[2]
TRAJECTORIES = {
    "elo_students": {"read_parquet", "sample_sorted_if_fraction"},
    "home_credit_students": {"read_parquet", "sample_if_fraction"},
    "house_price_students": {"read_csv", "rename", "drop"},
    "nyc_housing_students": {"read_parquet", "sample", "normalize_bbl", "normalize_utc_date", "filter_notna"},
    "nyc_taxi_students": {"read_csv", "sample", "reset_index"},
    "spaceship_titanic_students": {"read_csv"},
    "tps_dec_students": {"read_csv", "sample_rows"},
    "tps_may_students": {"read_csv", "sample_rows"},
}


def _source(trajectory, out):
    local = ROOT / trajectory
    if (local / "trajectory.json").is_file():
        return local

    branch = "origin/trajectories"
    archive = subprocess.run(
        ["git", "archive", branch, "--", trajectory], cwd=ROOT, capture_output=True,
    )
    if archive.returncode:
        reason = archive.stderr.decode(errors="replace").strip()
        raise RuntimeError(f"Cannot load {trajectory} from the checkout or {branch}. {reason}")
    snapshot = out / "source" / trajectory
    snapshot.mkdir(parents=True)
    with tarfile.open(fileobj=io.BytesIO(archive.stdout)) as files:
        for member in files:
            parts = PurePosixPath(member.name).parts
            if (not member.isfile() or len(parts) != 2 or parts[0] != trajectory
                    or not (parts[1].endswith(".py") or parts[1] == "trajectory.json")):
                continue
            with files.extractfile(member) as content:
                (snapshot / parts[1]).write_bytes(content.read())
    if not (snapshot / "trajectory.json").is_file():
        raise FileNotFoundError(f"No trajectory.json for {trajectory} on {branch}")
    return snapshot


def run_checks(*trajectories):
    runs = ROOT / "runs"
    runs.mkdir(exist_ok=True)
    label = trajectories[0].removesuffix("_students") if len(trajectories) == 1 else "all-trajectories"
    output = Path(tempfile.mkdtemp(prefix=f"{label}-dag-test-", dir=runs))
    sources = [_source(name, output) for name in trajectories]
    subprocess.run(
        [sys.executable, "-m", "deai.optimize", "dag-audit", *(str(path) for path in sources),
         "--out", str(output), "--smoke"],
        cwd=ROOT, check=True,
    )
    audit = json.loads((output / "audit.json").read_text(encoding="utf-8"))
    by_name = {result["trajectory"]: result for result in audit["trajectories"]}
    for name in trajectories:
        summary = by_name[name]
        fixtures = summary["preprocessing_smoke"]["validated"]
        plan_path = output / name / "dag-plan.json"
        plan = json.loads(plan_path.read_text(encoding="utf-8"))
        missing = TRAJECTORIES[name] - {node["operation"] for node in plan["nodes"]}
        if missing or not plan["shared_nodes"] or not fixtures:
            raise RuntimeError(f"Incomplete DAG or fixture coverage for {name}. See {plan_path}")
        if name == "nyc_housing_students" and not all(
            plan[rule] for rule in ("fuse_bbl_filter", "fuse_date_filter", "cow_filter")
        ):
            raise RuntimeError(f"Expected NYC Housing filter optimizations in {plan_path}")
        viewer = output / name / "dag.html"
        if not viewer.is_file():
            raise FileNotFoundError(viewer)
        print(f"{name}: {summary['pipelines']} scripts, {fixtures} preprocessing fixtures passed. Open {viewer}")
