"""Stage-level profiler & workload analyzer CLI.

Examples (from the repository root, any OS)::

    uv run python -m deai.profiling run spaceship_titanic_students
    uv run python -m deai.profiling run nyc_taxi_students --repeat 3 --fingerprint-data
    uv run python -m deai.profiling run house_price_students --pipelines "pipeline_1_*"
    uv run python -m deai.profiling analyze profiles/spaceship_titanic_students/<run>/profile.json
    uv run python -m deai.profiling compare profiles/*/*/profile.json --out docs/reports/compare.md
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from datetime import datetime
from pathlib import Path

from deai.common.runtime import workload_env
from deai.common.trajectory import load_trajectory

from . import analysis, report, static_reuse
from .runner import REPO_ROOT, RunOptions, run_trajectory
from .sysinfo import system_info


def _parse_steps(text: str | None) -> list[int]:
    if not text:
        return []
    steps = []
    for part in text.split(","):
        if "-" in part:
            lo, hi = part.split("-")
            steps += range(int(lo), int(hi) + 1)
        else:
            steps.append(int(part))
    return steps


def cmd_run(args) -> int:
    return _run_one(args)[0]


def _run_one(args) -> tuple[int, Path]:
    trajectory = load_trajectory(args.trajectory)
    opts = RunOptions(mode=args.mode, repeat=args.repeat, fingerprint_data=args.fingerprint_data,
                      deep=args.deep, no_hooks=args.no_hooks, threads=args.threads,
                      quiet=args.quiet, fail_fast=args.fail_fast,
                      pipelines=[p for p in (args.pipelines or "").split(",") if p],
                      steps=_parse_steps(args.steps))
    sysinfo = system_info()
    created = datetime.now().astimezone()
    repetitions = run_trajectory(trajectory, opts)
    pipelines = analysis.summarize_pipelines(repetitions)
    baseline = json.loads(Path(args.baseline).read_text(encoding="utf-8")) if args.baseline else None
    static = None if args.no_static else static_reuse.analyze_trajectory(trajectory)
    profile = {
        "schema_version": report.SCHEMA_VERSION,
        "meta": {
            "trajectory": trajectory.name,
            "trajectory_folder": trajectory.folder.name,
            "metric": trajectory.metric,
            "maximize": trajectory.maximize,
            "created": created.isoformat(timespec="seconds"),
            "mode": opts.mode, "repeat": opts.repeat, "fingerprint_data": opts.fingerprint_data,
            "deep": opts.deep, "hooks": not opts.no_hooks, "threads": opts.threads,
            "selection": {"pipelines": opts.pipelines, "steps": opts.steps},
            "workload_env": workload_env(),
            "baseline": args.baseline,
            "command": sys.argv,
        },
        "system": sysinfo,
        "pipelines": pipelines,
        "raw_repetitions": [[{k: v for k, v in r.items() if k not in ("ops", "events", "deep_top_functions")}
                             for r in rep] for rep in repetitions] if opts.repeat > 1 else None,
    }
    profile["analysis"] = analysis.analyze(pipelines, maximize=trajectory.maximize, baseline=baseline,
                                           tol=args.tolerance, static=static)
    if args.out:
        out_dir = Path(args.out)
    else:
        stamp = created.strftime("%Y%m%d-%H%M%S")
        host = "".join(ch for ch in sysinfo["hostname"] if ch.isalnum() or ch in "-_") or "host"
        out_dir = REPO_ROOT / "profiles" / trajectory.folder.name / f"{stamp}_{host}_{opts.mode}"
    report.write_reports(profile, out_dir)
    report.print_summary(profile, out_dir)
    return (0 if profile["analysis"]["summary"]["failed"] == 0 else 1), out_dir


def discover_trajectories() -> list[Path]:
    """Trajectory folders in the repo root that have a manifest and an input/ folder."""
    return sorted(p for p in REPO_ROOT.iterdir()
                  if (p / "trajectory.json").is_file() and (p / "input").is_dir())


def cmd_suite(args) -> int:
    """Profile every trajectory with data, one after another, then compare them."""
    names = [n for n in (args.trajectories or "").split(",") if n]
    folders = [REPO_ROOT / n for n in names] if names else discover_trajectories()
    if not folders:
        raise SystemExit("no trajectory folder with an input/ directory found")
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    suite_dir = Path(args.out) if args.out else REPO_ROOT / "profiles" / f"suite_{stamp}"
    print(f"[deai.profiling] suite: {', '.join(f.name for f in folders)} -> {suite_dir}", flush=True)
    profiles, status = [], {}
    for folder in folders:
        run_args = build_parser().parse_args(
            ["run", folder.name, "--repeat", str(args.repeat), "--out", str(suite_dir / folder.name)]
            + (["--fingerprint-data"] if args.fingerprint_data else [])
            + (["--threads", str(args.threads)] if args.threads else [])
            + (["--quiet"] if args.quiet else []))
        try:
            rc, out_dir = _run_one(run_args)
            profiles.append(str(out_dir / "profile.json"))
            status[folder.name] = "ok" if rc == 0 else "pipeline failures"
        except (Exception, SystemExit) as exc:  # one broken trajectory must not stop the suite
            status[folder.name] = f"crashed: {exc}"
            print(f"[deai.profiling] {folder.name} crashed: {exc}", file=sys.stderr, flush=True)
    if profiles:
        cmd_compare(argparse.Namespace(profiles=profiles, baseline=None, out=str(suite_dir / "compare.md")))
    print(json.dumps(status, indent=1))
    return 0 if all(v == "ok" for v in status.values()) else 1


def cmd_analyze(args) -> int:
    """Re-run the analysis on an existing profile (e.g. against a new baseline)."""
    path = Path(args.profile)
    profile = json.loads(path.read_text(encoding="utf-8"))
    baseline = json.loads(Path(args.baseline).read_text(encoding="utf-8")) if args.baseline else None
    static = profile["analysis"].get("reuse_static")
    if args.static:
        static = static_reuse.analyze_trajectory(load_trajectory(REPO_ROOT / profile["meta"]["trajectory_folder"]))
    profile["analysis"] = analysis.analyze(profile["pipelines"], maximize=profile["meta"]["maximize"],
                                           baseline=baseline, tol=args.tolerance, static=static)
    profile["meta"]["baseline"] = args.baseline
    out_dir = Path(args.out) if args.out else path.parent
    report.write_reports(profile, out_dir)
    report.print_summary(profile, out_dir)
    return 0


def cmd_static(args) -> int:
    """Static code-overlap analysis only (no data needed)."""
    trajectory = load_trajectory(args.trajectory)
    result = static_reuse.analyze_trajectory(trajectory)
    print(json.dumps({k: v for k, v in result.items() if k != "per_pipeline"}, indent=1))
    return 0


def cmd_compare(args) -> int:
    """Side-by-side table of several profiles (hardware, trajectories, before/after)."""
    profiles = [json.loads(Path(p).read_text(encoding="utf-8")) for p in args.profiles]
    base_by_traj = {}
    if args.baseline:
        base = json.loads(Path(args.baseline).read_text(encoding="utf-8"))
        base_by_traj[base["meta"]["trajectory"]] = base["analysis"]["summary"]["total_wall_s"]
    headers = ["trajectory", "host", "os", "cpu", "mode", "total", "speedup", "peak RAM",
               "import+startup", "io", "preprocess", "split", "train+predict", "best score"]
    rows = []
    for p in profiles:
        an, sysinfo = p["analysis"], p["system"]
        shares = {r["stage"]: r["share"] for r in an["stages"]["stages"]}
        total = an["summary"]["total_wall_s"]
        base = base_by_traj.get(p["meta"]["trajectory"])
        rows.append([
            p["meta"]["trajectory"], sysinfo["hostname"], sysinfo["os"],
            f"{sysinfo['cpu_model'][:28]} ({sysinfo['logical_cpus']})", p["meta"]["mode"],
            f"{total:.1f}s", f"{base / total:.2f}x" if base else "",
            report._mb(an["summary"]["peak_tree_rss_bytes_max"] or an["summary"]["peak_rss_bytes_max"]),
            report._pct(shares.get("startup", 0) + shares.get("import", 0)),
            report._pct(shares.get("io_read", 0) + shares.get("io_write", 0)),
            report._pct(shares.get("preprocess", 0)), report._pct(shares.get("split", 0)),
            report._pct(shares.get("train", 0) + shares.get("predict", 0) + shares.get("evaluate", 0)),
            an["quality"]["best_score"],
        ])
    text = "# Profile comparison\n\n" + report._table(headers, rows) + "\n"
    print(text)
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(text, encoding="utf-8")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="python -m deai.profiling", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)

    run = sub.add_parser("run", help="profile a trajectory folder")
    run.add_argument("trajectory", help="trajectory folder, e.g. spaceship_titanic_students")
    run.add_argument("--mode", choices=("subprocess", "inprocess"), default="subprocess",
                     help="subprocess = one fresh process per pipeline (matches run_trajectory.py); "
                          "inprocess = one warm process runs all pipelines")
    run.add_argument("--repeat", type=int, default=1, help="repetitions (median and spread reported)")
    run.add_argument("--fingerprint-data", action="store_true",
                     help="hash data entering read/split/fit/transform to detect identical work (slower)")
    run.add_argument("--deep", action="store_true", help="also collect cProfile top functions (slow)")
    run.add_argument("--no-hooks", action="store_true", help="time pipelines without instrumentation")
    run.add_argument("--no-static", action="store_true", help="skip AST code-overlap analysis")
    run.add_argument("--threads", type=int, help="cap OpenMP/BLAS threads in the pipelines")
    run.add_argument("--pipelines", help="comma-separated glob patterns, e.g. 'pipeline_1_*,pipeline_2_1'")
    run.add_argument("--steps", help="steps to run, e.g. '1-3,5'")
    run.add_argument("--baseline", help="profile.json of a baseline run (speedup + score parity)")
    run.add_argument("--tolerance", type=float, default=1e-9, help="absolute score tolerance")
    run.add_argument("--out", help="output directory (default profiles/<trajectory>/<timestamp>_<host>_<mode>)")
    run.add_argument("--quiet", action="store_true", help="do not echo pipeline output")
    run.add_argument("--fail-fast", action="store_true")
    run.add_argument("--env", action="append", metavar="KEY=VALUE",
                     help="set a workload variable for the pipelines, e.g. TAXI_READ_ROWS=300000 (repeatable)")
    run.set_defaults(func=cmd_run)

    suite = sub.add_parser("suite", help="profile all trajectories that have data, then compare")
    suite.add_argument("--trajectories", help="comma-separated folders (default: all with input/)")
    suite.add_argument("--repeat", type=int, default=1)
    suite.add_argument("--fingerprint-data", action="store_true")
    suite.add_argument("--threads", type=int)
    suite.add_argument("--quiet", action="store_true")
    suite.add_argument("--out", help="output directory (default profiles/suite_<timestamp>)")
    suite.add_argument("--env", action="append", metavar="KEY=VALUE",
                       help="set a workload variable for the pipelines, e.g. TAXI_READ_ROWS=300000 (repeatable)")
    suite.set_defaults(func=cmd_suite)

    an = sub.add_parser("analyze", help="re-analyze an existing profile.json")
    an.add_argument("profile")
    an.add_argument("--baseline")
    an.add_argument("--tolerance", type=float, default=1e-9)
    an.add_argument("--static", action="store_true", help="recompute static analysis")
    an.add_argument("--out")
    an.set_defaults(func=cmd_analyze)

    st = sub.add_parser("static", help="AST code-overlap analysis only (no data needed)")
    st.add_argument("trajectory")
    st.set_defaults(func=cmd_static)

    cmp_ = sub.add_parser("compare", help="compare several profile.json files")
    cmp_.add_argument("profiles", nargs="+")
    cmp_.add_argument("--baseline", help="baseline profile.json for speedups")
    cmp_.add_argument("--out", help="write the markdown table here")
    cmp_.set_defaults(func=cmd_compare)
    return parser


def apply_env(pairs: list[str] | None) -> None:
    """Set KEY=VALUE pairs for this process and the pipelines it launches (same syntax on every OS)."""
    for pair in pairs or []:
        key, sep, value = pair.partition("=")
        if not sep or not key:
            raise SystemExit(f"--env expects KEY=VALUE, got {pair!r}")
        os.environ[key] = value


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    apply_env(getattr(args, "env", None))
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
