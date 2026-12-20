"""Benchmark one or more unchanged trajectories on their installed datasets."""

import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
RULES = "dag,R1,R2,R3,R4,R5,R6,cache,warm,budget,memo"


def run_config(name, target, flags, threads):
    target.mkdir()
    env = dict(os.environ, MPLCONFIGDIR=str(target / "matplotlib"))
    env.setdefault("SKB_DATA_DIRECTORY", str(target / "skrub-data"))
    for variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        env[variable] = str(threads)
    if sys.platform == "darwin" and "DYLD_LIBRARY_PATH" not in env:
        libraries = Path(sys.prefix).glob("lib/python*/site-packages/sklearn/.dylibs/libomp.dylib")
        library = next(libraries, None)
        if library:
            env["DYLD_LIBRARY_PATH"] = str(library.parent)
    log = target / "console.log"
    print(f"{name} {target.name} → {log}", flush=True)
    command = [sys.executable, "-m", "deai.optimize", "run", name, "--out", str(target),
               "--cache-dir", str(target / "cache"), "--threads", str(threads), *flags]
    with log.open("w", encoding="utf-8") as handle:
        status = subprocess.run(command, cwd=ROOT, env=env, stdout=handle, stderr=subprocess.STDOUT)
    pipeline_outputs = ROOT / name / "results"
    if pipeline_outputs.is_dir():
        shutil.copytree(pipeline_outputs, target / "pipeline-artifacts")
    artifact = target / "results.json"
    summary = json.loads(artifact.read_text(encoding="utf-8"))["summary"] if artifact.is_file() else None
    return {"exit_code": status.returncode, "summary": summary}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    names = sorted(path.parent.name for path in ROOT.glob("*_students/trajectory.json"))
    parser.add_argument("trajectories", nargs="*", metavar="TRAJECTORY",
                        help="space-separated trajectory names, or all trajectories when omitted")
    parser.add_argument("--out", type=Path, required=True, help="directory for a new benchmark")
    parser.add_argument("--threads", type=int, default=2)
    args = parser.parse_args()
    selected = args.trajectories or names
    invalid = sorted(set(selected) - set(names))
    if invalid:
        parser.error(f"unknown trajectories: {', '.join(invalid)}")
    if len(set(selected)) != len(selected) or args.threads < 1:
        parser.error("use distinct trajectories and a positive thread count")
    output = args.out.resolve()
    output.mkdir(parents=True)
    failed = False
    for name in selected:
        folder = output / name
        folder.mkdir()
        pipeline_outputs = ROOT / name / "results"
        if pipeline_outputs.is_dir():
            shutil.copytree(pipeline_outputs, folder / "preexisting-pipeline-artifacts")
        baseline = folder / "baseline"
        comparison = {"baseline": run_config(name, baseline, ["--config", "baseline"], args.threads)}
        comparison_path = folder / "comparison.json"
        comparison_path.write_text(json.dumps(comparison, indent=2) + "\n", encoding="utf-8")
        if comparison["baseline"]["summary"] is not None:
            flags = ["--only", RULES, "--baseline", str(baseline / "results.json")]
            comparison["combined"] = run_config(name, folder / "combined", flags, args.threads)
        comparison_path.write_text(json.dumps(comparison, indent=2) + "\n", encoding="utf-8")
        failed |= any(
            result["exit_code"] or result["summary"] is None or result["summary"]["failed"]
            or result["summary"].get("score_parity") is False
            for result in comparison.values()
        )
    return int(failed)


if __name__ == "__main__":
    sys.exit(main())
