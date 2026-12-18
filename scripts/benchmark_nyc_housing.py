"""Run NYC Housing optimizer benchmarks and keep all results in one directory."""

import argparse
import csv
import importlib.util
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TRAJECTORY = ROOT / "nyc_housing_students"
CONFIGURATIONS = {
    "baseline": ("--config", "baseline"),
    "read-cache": ("--only", "cache"),
    "original-optimizer": ("--only", "R2,R3,R4,R6,cache,warm"),
    "dag": ("--only", "dag"),
    "combined": ("--only", "dag,R2,R3,R4,R6,cache,warm"),
}
SUMMARY_FIELDS = ("configuration", "exit_code", "pipelines", "failed", "total_wall_s", "speedup",
                  "score_parity", "ranking_preserved", "rollbacks", "peak_rss_bytes", "cache_hit_ratio", "cache_hits",
                  "read_dependencies_skipped", "results", "viewer")


def save_comparison(output, workload, results):
    (output / "comparison.json").write_text(
        json.dumps({"workload": workload, "runs": results}, indent=2) + "\n", encoding="utf-8"
    )
    with (output / "comparison.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=SUMMARY_FIELDS)
        writer.writeheader()
        writer.writerows(results)


def check_lightgbm(env, log_path):
    command = [sys.executable, "-c", "import lightgbm"]
    result = subprocess.run(command, env=env, capture_output=True, text=True)
    if result.returncode and sys.platform == "darwin" and "libomp.dylib" in result.stderr:
        sklearn = importlib.util.find_spec("sklearn")
        if sklearn and sklearn.origin:
            library = Path(sklearn.origin).parent / ".dylibs"
            if (library / "libomp.dylib").is_file():
                current = env.get("DYLD_LIBRARY_PATH")
                env["DYLD_LIBRARY_PATH"] = str(library) if not current else f"{library}:{current}"
                result = subprocess.run(command, env=env, capture_output=True, text=True)
                if result.returncode == 0:
                    print("Using the OpenMP library bundled with scikit-learn.", flush=True)
    log_path.write_text(result.stdout + result.stderr, encoding="utf-8")
    return result.returncode


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, help="new directory for logs and reports")
    parser.add_argument("--fraction", type=float, default=0.2, help="fraction sampled from each table (default: 0.2)")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--threads", type=int, default=2, help="native thread limit per worker (default: 2)")
    parser.add_argument("--pipelines", help="comma-separated pipeline IDs for a smaller check")
    parser.add_argument("--configs", nargs="+", choices=tuple(CONFIGURATIONS),
                        default=list(CONFIGURATIONS), help="benchmark configurations to run, including baseline")
    args = parser.parse_args()
    if not 0 < args.fraction <= 1 or args.threads < 1:
        parser.error("--fraction must be in (0, 1] and --threads must be at least 1")
    if "baseline" not in args.configs:
        parser.error("--configs must include baseline")

    manifest = json.loads((TRAJECTORY / "trajectory.json").read_text(encoding="utf-8"))
    pipeline_ids = {Path(pipeline["file"]).stem for step in manifest["steps"] for pipeline in step["pipelines"]}
    selected = {name.strip() for name in args.pipelines.split(",")} if args.pipelines else pipeline_ids
    if selected - pipeline_ids:
        parser.error(f"unknown pipeline IDs: {', '.join(sorted(selected - pipeline_ids))}")

    data_root = Path(os.environ.get("NYC_DATA_ROOT", TRAJECTORY / "input")).expanduser().resolve()
    if not (data_root / "test_entities.parquet").is_file() or not (data_root / "lake" / "full").is_dir():
        parser.error(f"NYC Housing data is missing from {data_root}. See nyc_housing_students/README.md.")
    if args.out:
        output = args.out.resolve()
        try:
            output.mkdir(parents=True, exist_ok=False)
        except FileExistsError:
            parser.error(f"{output} already exists. Choose a new output directory to keep the previous results.")
    else:
        runs = ROOT / "runs"
        runs.mkdir(exist_ok=True)
        output = Path(tempfile.mkdtemp(prefix="nyc-housing-benchmark-", dir=runs))

    env = dict(os.environ, NYC_DATA_ROOT=str(data_root), NYC_SAMPLE_FRACTION=str(args.fraction),
               NYC_SAMPLE_SEED=str(args.seed))
    for variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        env[variable] = str(args.threads)
    env.setdefault("MPLCONFIGDIR", str(output / "matplotlib"))
    workload = {"trajectory": TRAJECTORY.name, "data_root": str(data_root), "sample_fraction": args.fraction,
                "sample_seed": args.seed, "threads": args.threads, "pipelines": args.pipelines or "all"}
    results = []
    save_comparison(output, workload, results)
    print(f"NYC Housing results will be saved in {output}", flush=True)
    dependency_log = output / "dependency-check.log"
    if check_lightgbm(env, dependency_log):
        print(f"LightGBM could not load. See {dependency_log}", file=sys.stderr)
        return 1

    with (output / "audit-console.log").open("w", encoding="utf-8") as log:
        command = [sys.executable, "-m", "deai.optimize", "dag-audit", TRAJECTORY.name,
                   "--smoke", "--out", str(output / "audit")]
        audit = subprocess.run(command, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT)
    if audit.returncode:
        print(f"DAG audit failed. See {output / 'audit-console.log'}", file=sys.stderr)
        return audit.returncode

    for name in CONFIGURATIONS:
        if name not in args.configs:
            continue
        target = output / name
        target.mkdir()
        command = [sys.executable, "-m", "deai.optimize", "run", TRAJECTORY.name,
                   "--out", str(target), "--cache-dir", str(target / "cache"),
                   "--threads", str(args.threads), *CONFIGURATIONS[name]]
        if args.pipelines:
            command.extend(("--pipelines", args.pipelines))
        if name != "baseline":
            command.extend(("--baseline", str(output / "baseline" / "results.json")))
        console = target / "console.log"
        print(f"Running {name}. Console output: {console}", flush=True)
        with console.open("w", encoding="utf-8") as log:
            result = subprocess.run(command, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT)
        path = target / "results.json"
        summary = json.loads(path.read_text(encoding="utf-8"))["summary"] if path.is_file() else {}
        entry = {field: summary.get(field) for field in SUMMARY_FIELDS}
        for field in ("cache_hits", "read_dependencies_skipped"):
            entry[field] = (summary.get("dag") or {}).get(field)
        entry.update(configuration=name, exit_code=result.returncode, results=str(path) if path.is_file() else None,
                     viewer=str(target / "dag.html") if (target / "dag.html").is_file() else None)
        results.append(entry)
        save_comparison(output, workload, results)
        if name == "baseline" and (result.returncode or summary.get("pipelines") != len(selected)):
            print(f"Baseline did not complete successfully. See {console}", file=sys.stderr)
            return 1
        if result.returncode:
            print(f"{name} exited with code {result.returncode}. See {console}", file=sys.stderr)

    print(f"Comparison saved to {output / 'comparison.csv'}")
    return int(any(run["exit_code"] for run in results))


if __name__ == "__main__":
    sys.exit(main())
