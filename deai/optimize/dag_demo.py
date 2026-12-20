"""Reproducible DAG ablation on a generated local workload."""

from __future__ import annotations

import csv
import json
import subprocess
import sys
from pathlib import Path

CONFIGURATIONS = {
    "baseline": ("--config", "baseline"),
    "read-cache": ("--only", "cache"),
    "dag-cse": ("--only", "dag", "--dag-rules", "cse,prune"),
    "dag-full": ("--only", "dag"),
}


def run_demo(out: Path, rows: int) -> int:
    out = out.resolve()
    # Reserve a new directory so a demo cannot overwrite previous measurements.
    out.mkdir(parents=True, exist_ok=False)
    trajectory = out / "trajectory"
    trajectory.mkdir()
    with (trajectory / "records.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["amount", "region", "label"])
        writer.writerows((i % 997 or "", i % 13, "example record") for i in range(rows))
    steps = []
    for step, seed in enumerate((42, 42, 42, 42, 17, 42), start=1):
        script = f"pipeline_{step}_1.py"
        (trajectory / script).write_text(
            "import pandas as pd\n\n"
            "def prepare():\n"
            "    frame = pd.read_csv('records.csv')\n"
            "    frame = frame.dropna(subset=['amount']).dropna(subset=['amount'])\n"
            f"    frame = frame.sample(n={min(2_000, rows // 2)}, random_state={seed})\n"
            "    return frame.reset_index(drop=True)\n\n"
            "frame = prepare()\n"
            "print('Final Validation Score:', float((frame.amount * (frame.region + 1)).mean()))\n",
            encoding="utf-8",
        )
        steps.append({"step": step, "pipelines": [script]})
    (trajectory / "trajectory.json").write_text(json.dumps({"name": "DAG demo", "steps": steps}), encoding="utf-8")

    evidence = []
    baseline = out / "baseline" / "results.json"
    for label, config in CONFIGURATIONS.items():
        target = out / label
        command = [sys.executable, "-m", "deai.optimize", "run", str(trajectory), "--out", str(target),
                   "--cache-dir", str(target / "cache"), "--cache-min-seconds", "0", *config]
        if label != "baseline":
            command += ["--baseline", str(baseline)]
        status = subprocess.run(command, check=False).returncode
        if status:
            return status
        result = json.loads((target / "results.json").read_text(encoding="utf-8"))
        evidence.append({"configuration": label, **result["summary"]})

    output = {"rows": rows, "pipeline_count": len(steps), "runs": evidence}
    (out / "comparison.json").write_text(json.dumps(output, indent=2) + "\n", encoding="utf-8")
    print(f"DAG demo comparison written to {out / 'comparison.json'}")
    return int(any(run["score_parity"] is not True or run["rollbacks"] for run in evidence[1:]))
