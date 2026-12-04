"""Run directly to verify DAG reuse on generated data and build the runtime viewer."""

import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def main():
    runs = ROOT / "runs"
    runs.mkdir(exist_ok=True)
    output = Path(tempfile.mkdtemp(prefix="dag-demo-test-", dir=runs)) / "demo"
    env = dict(os.environ)
    env.setdefault("MPLCONFIGDIR", str(output.parent / "matplotlib"))
    subprocess.run(
        [sys.executable, "-m", "deai.optimize", "dag-demo", "--out", str(output), "--rows", "300000"],
        cwd=ROOT, env=env, check=True,
    )
    comparison = json.loads((output / "comparison.json").read_text(encoding="utf-8"))
    full = next(run for run in comparison["runs"] if run["configuration"] == "dag-full")
    if full["score_parity"] is not True or not full["ranking_preserved"] or full["rollbacks"]:
        raise RuntimeError(f"Unexpected score differences. See {output / 'comparison.json'}")
    if full["dag"]["cache_hits"] < 1 or full["dag"]["read_dependencies_skipped"] < 1:
        raise RuntimeError(f"The demo did not observe DAG reuse and upstream pruning. See {output / 'comparison.json'}")
    viewer = output / "dag-full" / "dag.html"
    if not viewer.is_file():
        raise FileNotFoundError(viewer)
    print(f"DAG reuse and score checks passed. Open {viewer}")


if __name__ == "__main__":
    main()
