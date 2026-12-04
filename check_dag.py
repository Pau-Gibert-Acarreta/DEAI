"""Run the DAG and optimizer verification suite without competition data."""

import argparse
import os
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent
TRACKED_TRAJECTORIES = (
    "house_price_students",
    "nyc_housing_students",
    "nyc_taxi_students",
    "spaceship_titanic_students",
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--all-trajectories", action="store_true",
                        help="include TPS May and December from the checkout or local origin/trajectories")
    args = parser.parse_args()
    runs = ROOT / "runs"
    runs.mkdir(exist_ok=True)
    output = Path(tempfile.mkdtemp(prefix="dag-verification-", dir=runs))
    env = dict(os.environ)
    env.setdefault("MPLCONFIGDIR", str(output / "matplotlib"))
    commands = [
        ("DAG regression tests", ["-m", "unittest", "discover", "-s", "tests/orchestration", "-p", "test_dag.py"]),
        ("Combined optimizer tests", ["tests/orchestration/test_combined_optimizer.py"]),
    ]
    if args.all_trajectories:
        audit = ["tests/manual/test_all_trajectory_dags.py"]
    else:
        audit = ["-m", "deai.optimize", "dag-audit", *TRACKED_TRAJECTORIES, "--smoke", "--out", str(output)]
    commands.append(("Trajectory audit and HTML reports", audit))
    for label, command in commands:
        print(f"\n{label}", flush=True)
        result = subprocess.run([sys.executable, *command], cwd=ROOT, env=env)
        if result.returncode:
            return result.returncode
    if not args.all_trajectories:
        for name in TRACKED_TRAJECTORIES:
            print(f"{name}: {output / name / 'dag.html'}")
    print("DAG and optimizer verification passed.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
