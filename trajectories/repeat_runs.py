import argparse
import json
import os
import re
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
RUNNER = REPO/"run_trajectory.py"

def run_once(folder, number, env_name, fraction, out_dir):
    target = out_dir / f"summary_run{number}.json"
    if target.exists():
        print(f"run {number}: already stored, skipping", flush=True)
        return
    print(f"run {number}: started", flush=True)
    env = {**os.environ, env_name: str(fraction)}
    with open(out_dir/ f"log_run{number}.txt", "w") as log:
        subprocess.run([sys.executable, str(RUNNER), str(folder)], cwd=REPO, env=env,stdout=log, 
                       stderr=subprocess.STDOUT, check=True)
        target.write_text((folder/"results"/"summary.json").read_text())
        print(f"run {number}: done", flush=True)
        
def load_runs(out_dir):
    files = sorted(out_dir.glob("summary_run*.json"), key= lambda path: int(re.findall(r"\d+", path.stem)[0]))
    return [json.loads(file.read_text()) for file in files]

def compare(runs):
    tables = [{result["pipeline_id"]: result for result in run} for run in runs]
    changes = []
    for pipeline_id in tables[0]:
        scores = [table[pipeline_id]["score"] for table in tables]
        ranks = [table[pipeline_id]["rank"] for table in tables]
        if len(set(scores)) > 1 or len(set(ranks)) > 1:
            changes.append(f"{pipeline_id} : scores {scores}, ranks {ranks}")
    if not changes:
        return f"Everything stayed the same across {len(runs)} runs ({len(tables[0])} pipelines, identical scores and ranks)."
    
    return f"{len(changes)} of {len(tables[0])} pipelines changed across {len(runs)} runs:\n" + "\n".join(changes)


# Command-line options (only the dataset folder is required, the rest have defaults):
#   folder          dataset folder with trajectory.json and the pipelines, e.g. tps_may_students
#   --runs          how many times the whole trajectory is run (default 5)
#   --fraction      share of the training rows used in every run, 0.1 = 10 percent (default 0.1)
#   --env-var       name of the environment variable that the dataset's settings.py reads
#                   for the sample fraction, e.g. TPS_SAMPLE_FRACTION or NYC_SAMPLE_FRACTION
#   --compare-only  switch without a value: run nothing, only compare the stored summaries
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("folder")
    parser.add_argument("--runs", type=int, default = 5)
    parser.add_argument("--fraction", type=float, default=0.1)
    parser.add_argument("--env-var")
    parser.add_argument("--compare-only", action="store_true")
    args = parser.parse_args()
    if not args.compare_only and not args.env_var:
        parser.error("--env-var is required unless --compare-only is used")
    
    folder = Path(args.folder).resolve()
    out_dir = folder / "repeat_runs"
    out_dir.mkdir(exist_ok=True)
    
    if not args.compare_only:
        summary_path = folder/"results"/"summary.json"
        original = summary_path.read_text() if summary_path.exists() else None
        try:
            for number in range(1, args.runs + 1):
                run_once(folder, number, args.env_var, args.fraction, out_dir)
        finally:
            if original is not None:
                summary_path.write_text(original)

    runs = load_runs(out_dir)
    if len(runs) < 2:
        sys.exit("need at least two stored runs to compare")
    print()
    print(compare(runs))


if __name__ == "__main__":
    main()