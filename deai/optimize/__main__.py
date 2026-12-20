"""Run a trajectory with workload-selected optimizations and compare it with a baseline.

    uv run python -m deai.optimize plan nyc_taxi_students --baseline profiles/.../profile.json
    uv run python -m deai.optimize run  nyc_taxi_students --baseline profiles/.../profile.json
    uv run python -m deai.optimize run  spaceship_titanic_students --config baseline   # same harness, no optimizations
    uv run python -m deai.optimize run  spaceship_titanic_students --only warm,parallel  # ablation

Options for ablations: ``--only a,b`` (exactly these), ``--enable`` / ``--disable`` (adjust the
automatic plan), ``--workers`` (max concurrent tasks) / ``--threads`` (total thread budget),
``--no-borrowing``. Option names: R1 R2 R3 R4 R5 R6 R7 cache warm parallel memo budget dag.

Keep the imports at module level light: worker processes are spawned and re-import this module.
"""

from __future__ import annotations

import argparse
import csv
import json
import shutil
import sys
import time
from datetime import datetime
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]


def _split(text):
    return [t.strip() for t in (text or "").split(",") if t.strip()]


def _load_baseline(path):
    if not path:
        return None
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if "pipelines" in data and isinstance(data["pipelines"], list) and data["pipelines"] and "ops" in data["pipelines"][0]:
        return data  # deai.profiling profile.json
    if "results" in data:  # results.json of a previous `deai.optimize run`
        return {"pipelines": [{"pipeline_id": r["pipeline_id"], "wall_s": r["wall_s"], "score": r["score"],
                               "ops": [], "stage_wall_s": {}, "process": {"peak_tree_rss_bytes": r.get("peak_rss_bytes")}}
                              for r in data["results"]], "analysis": {}, "_from_run": True,
                "_total_wall_s": data["summary"]["total_wall_s"], "_selection": [r["pipeline_id"] for r in data["results"]]}
    raise SystemExit(f"unrecognized baseline file: {path}")


def _dag_passes(value):
    from deai.codeopt.dag_analysis import PASSES

    rules = _split(value)
    if value == "none":
        return ()
    unknown = set(rules) - set(PASSES)
    if unknown:
        raise argparse.ArgumentTypeError(f"unknown DAG rules: {', '.join(sorted(unknown))}")
    return tuple(rule for rule in PASSES if rule in rules)


def analyze_selection(args, trajectory):
    from deai.codeopt.dag_analysis import analyze

    selected = set(_split(getattr(args, "pipelines", None)))
    steps = {int(s) for s in _split(getattr(args, "steps", None))}
    ids = {ref.pipeline_id for ref in trajectory.pipelines()
           if (not selected or ref.pipeline_id in selected) and (not steps or ref.step in steps)}
    return analyze([trajectory], args.dag_rules, ids)


def _write_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=1) + "\n", encoding="utf-8")


def build_plan(args, trajectory, baseline, graph=None):
    from deai.codeopt.analyzer import Plan, plan_trajectory

    if args.config == "baseline":
        import os

        plan = Plan(trajectory=trajectory.folder.name, total_threads=args.threads or os.cpu_count() or 1,
                    reasons={"config": "baseline: no optimizations, one fresh process per pipeline"})
        return plan, None
    profile = _load_baseline(args.profile) if getattr(args, "profile", None) else None
    if profile is None and baseline and not baseline.get("_from_run"):
        profile = baseline
    if profile is not None and profile.get("_from_run"):
        raise SystemExit("--profile needs a deai.profiling profile.json (per-operation times)")
    only = set(_split(args.only)) if args.only else None
    if args.config == "all":
        only = {"R1", "R2", "R3", "R4", "R5", "R6", "cache", "warm", "parallel", "memo", "budget", "dag"}
    if graph is not None:
        from deai.codeopt.dag_analysis import attach_profile

        attach_profile(graph, profile)
    dag_summary = {key: value for key, value in (graph or {}).items() if key not in {"nodes", "sites", "policies"}}
    plan = plan_trajectory(trajectory, profile, dag_summary=dag_summary, enable=_split(args.enable), disable=_split(args.disable),
                           only=only, workers=args.workers, threads=args.threads)
    return plan, profile


def cmd_plan(args) -> int:
    from deai.common.trajectory import load_trajectory

    trajectory = load_trajectory(REPO_ROOT / args.trajectory)
    graph = analyze_selection(args, trajectory) if args.config != "baseline" else None
    plan, _ = build_plan(args, trajectory, _load_baseline(args.baseline), graph)
    print(json.dumps(plan.to_json(), indent=1, default=str))
    return 0


def cmd_dag(args) -> int:
    from deai.codeopt.dag_analysis import analyze
    from deai.common.trajectory import load_trajectory
    from deai.profiling.static_reuse import prefix_dag, redundancy_candidates

    trajectories = [load_trajectory(REPO_ROOT / path) for path in dict.fromkeys(args.trajectories)]
    operators = analyze(trajectories, args.dag_rules)
    graph = operators
    if args.kind == "prefix":
        graph = prefix_dag(trajectories)
    elif args.kind == "redundancy":
        graph = redundancy_candidates(trajectories, operators)
    if args.html:
        from deai.codeopt.dag_visual import write_viewer

        write_viewer(args.html, operators)
    if args.out:
        _write_json(args.out, graph)
    elif not args.html:
        print(json.dumps(graph, indent=1))
    return 0


def cmd_dag_audit(args) -> int:
    from deai.optimize.dag_audit import audit

    return audit([REPO_ROOT / path for path in args.trajectories], args.out, args.smoke)


def cmd_dag_demo(args) -> int:
    from deai.optimize.dag_demo import run_demo

    if args.rows < 10:
        raise SystemExit("--rows must be at least 10")
    if args.out.exists():
        raise SystemExit(f"demo output already exists: {args.out}")
    return run_demo(args.out, args.rows)


def cmd_run(args) -> int:
    from deai.codeopt.analyzer import save_plan
    from deai.codeopt.rewrite import rewrite_trajectory
    from deai.common.trajectory import load_trajectory
    from deai.common.tasks import ScriptRun, TaskGraph
    from deai.orchestration import cache as read_cache
    from deai.orchestration.artifacts import ArtifactStore
    from deai.orchestration.executor import Executor
    from deai.orchestration.planner import InterimPlanner, expected_file_reads

    t_start = time.perf_counter()
    trajectory = load_trajectory(REPO_ROOT / args.trajectory)
    baseline = _load_baseline(args.baseline)
    args._baseline_total = (baseline or {}).get("_total_wall_s")
    args._baseline_selection = (baseline or {}).get("_selection")
    analysis = analyze_selection(args, trajectory) if args.config != "baseline" else None
    plan, planner_profile = build_plan(args, trajectory, baseline, analysis)
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    tag = args.config if args.config != "auto" else "auto"
    out = (Path(args.out) if args.out else REPO_ROOT / "runs" / trajectory.folder.name / f"{stamp}_{tag}").resolve()
    (out / "logs").mkdir(parents=True, exist_ok=True)
    save_plan(plan, out / "plan.json")

    manifest = rewrite_trajectory(trajectory, out / "code", plan.rules)
    t_prepared = time.perf_counter()

    cache_dir = Path(args.cache_dir).absolute() if args.cache_dir else REPO_ROOT / ".deai_cache" / trajectory.folder.name
    if cache_dir.exists() and not args.keep_cache:
        shutil.rmtree(cache_dir, ignore_errors=True)  # fair runs start cold
    cache_dir.mkdir(parents=True, exist_ok=True)
    base_by_id = {p["pipeline_id"]: p for p in (baseline or {}).get("pipelines", [])}

    # ---- plan the task graph (interim planner today; the DAG planner plugs in via --planner)
    planner_cls = _load_planner(args.planner) if args.planner else InterimPlanner
    graph = planner_cls(trajectory, scripts={k: v["script"] for k, v in manifest["pipelines"].items()},
                        profile=planner_profile, cores=plan.total_threads,
                        steps=[int(s) for s in _split(args.steps)] if args.steps else None,
                        pipelines=_split(args.pipelines) if args.pipelines else None).plan()
    for tid, task in list(graph.tasks.items()):  # fill RAM estimates from a run-type baseline too
        peak = (base_by_id.get(tid, {}).get("process") or {}).get("peak_tree_rss_bytes")
        if task.expected_peak_bytes is None and peak:
            graph.tasks[tid] = _replace(task, expected_peak_bytes=peak)

    patches = {"state_dir": str(cache_dir), "polars": plan.polars,
               "thread_budget": plan.budget or plan.forest_threads > 1,
               "static_threads": None if plan.budget else (plan.threads or plan.forest_threads or None),
               "default_threads": 1}
    if plan.cache:
        patches["cache"] = {"dir": str(cache_dir), "budget_bytes": read_cache.default_budget(cache_dir),
                            "min_hits": args.cache_min_hits, "min_seconds": args.cache_min_seconds,
                            "expected_reads": expected_file_reads(graph)}
    if plan.memo:
        patches["memo"] = {"dir": str(cache_dir / "memo"), "min_seconds": args.memo_min_seconds}
    use_dag = "dag" in plan.rules
    if use_dag:
        patches["dag"] = {"dir": str(cache_dir), "budget_bytes": read_cache.default_budget(cache_dir),
                          "min_hits": args.cache_min_hits, "min_seconds": args.cache_min_seconds,
                          "reuse": "cse" in args.dag_rules,
                          "parquet_pushdown": "R2" in plan.rules and "fuse" in args.dag_rules}
    worker_config = {"repo_root": str(REPO_ROOT), "trajectory_folder": str(trajectory.folder),
                     "code_dirs": [str(out / "code")], "preimport": plan.preimport if plan.warm else [],
                     "patches": patches, "artifact_dir": str(cache_dir / "artifacts"),
                     "max_jobs": args.max_jobs if plan.warm else 1, "max_rss_mb": args.max_rss_mb}

    if use_dag:
        worker_config["dag_policies"] = analysis["policies"].get(str(trajectory.folder), {})
        _write_json(out / "dag-plan.json", analysis)

    def show(r):
        b = base_by_id.get(r["pipeline_id"], {})
        same = "" if b.get("score") is None or r["score"] is None else (
            "  score=baseline" if abs(r["score"] - b["score"]) <= args.tolerance else "  SCORE DIFFERS")
        print(f"[deai.optimize] {r['pipeline_id']:<16} {r['status']:<7} {r['wall_s']:8.1f}s"
              + (f" (baseline {b['wall_s']:.1f}s)" if b.get("wall_s") else "") + same, flush=True)

    threads_desc = (f"{plan.total_threads} threads shared (water-filling)" if plan.budget
                    else f"{plan.threads or 'default'} threads each")
    print(f"[deai.optimize] {trajectory.folder.name}: {', '.join(plan.enabled) or 'no optimizations'} | "
          f"up to {plan.workers} task(s) at once, {threads_desc} -> {out}", flush=True)
    executor = Executor(graph, worker_config, total_threads=plan.total_threads, max_workers=plan.workers,
                        log_dir=out / "logs", dynamic_threads=not args.no_borrowing,
                        artifact_store=ArtifactStore(cache_dir / "artifacts"))
    report = executor.run(on_result=show)
    results = report.results
    for r in results:
        r["step"] = graph.tasks[r["task_id"]].meta.get("step")

    # ---- validation + rollback: a pipeline whose score changed is re-run unoptimized
    rollbacks = []
    if baseline and not args.no_rollback:
        bad = [r for r in results if r["status"] == "ok" and base_by_id.get(r["pipeline_id"], {}).get("score")
               is not None and abs(r["score"] - base_by_id[r["pipeline_id"]]["score"]) > args.tolerance]
        bad += [r for r in results if r["status"] != "ok"]
        if bad:
            safe = dict(worker_config, preimport=[], max_jobs=1,
                        patches={"state_dir": str(cache_dir), "polars": False})
            redo = TaskGraph()
            for r in bad:
                t = graph.tasks[r["task_id"]]
                redo.add(_replace(t, run=ScriptRun(t.run.original, t.run.original, t.run.cwd, env=t.run.env), dependencies=(),
                                  task_id=f"{t.task_id}.rollback"))
            print(f"[deai.optimize] rollback: re-running {len(bad)} pipeline(s) without optimizations", flush=True)
            redo_report = Executor(redo, safe, total_threads=plan.total_threads, max_workers=1,
                                   log_dir=out / "logs").run(on_result=show)
            fixed = {r["pipeline_id"]: r for r in redo_report.results}
            for r in results:
                if r["pipeline_id"] in fixed:
                    rollbacks.append({"pipeline_id": r["pipeline_id"], "optimized_score": r["score"],
                                      "optimized_status": r["status"], "error": r.get("error")})
                    f = fixed[r["pipeline_id"]]
                    r.update(score=f["score"], status=f["status"], rolled_back=True,
                             rollback_wall_s=f["wall_s"])
    t_end = time.perf_counter()

    order = {ref.pipeline_id: i for i, ref in enumerate(trajectory.pipelines())}
    results.sort(key=lambda r: order[r["pipeline_id"]])
    summary = summarize(trajectory, plan, manifest, results, base_by_id, report, rollbacks,
                        t_start, t_prepared, t_end, args, read_cache_usage=_disk(cache_dir))
    if use_dag:
        from deai.codeopt.dag_visual import write_viewer
        from deai.orchestration.dag import report as report_operators

        operator_report = report_operators(results, trajectory.folder.name)
        _write_json(out / "dag.json", operator_report)
        write_viewer(out / "dag.html", analysis, operator_report, summary)
        summary["dag"] = {key: operator_report[key] for key in (
            "shared_nodes", "cache_hits", "read_dependencies_skipped", "elided_operations", "fused_evaluations", "sample_index_fusions", "parquet_pushdowns", "single_flight_hits", "fuse_bbl_filter", "fuse_date_filter", "cow_filter")}
    payload = {"meta": {"trajectory": trajectory.folder.name, "config": args.config, "command": sys.argv,
                        "created": stamp, "baseline": args.baseline},
               "plan": plan.to_json(), "summary": summary, "results": results,
               "timeline": report.timeline, "worker_setup": report.setup,
               "thread_grants": executor.budget.history,
               "tasks": {tid: {"dependencies": list(t.dependencies), "threads": t.threads.__dict__,
                               "expected_peak_bytes": t.expected_peak_bytes} for tid, t in graph.tasks.items()},
               "rewrites": {k: v["applied"] for k, v in manifest["pipelines"].items()}, "rollbacks": rollbacks}
    (out / "results.json").write_text(json.dumps(payload, indent=1, default=str), encoding="utf-8")
    write_reports(out, payload)
    print((out / "summary.md").read_text(encoding="utf-8"))
    return 0 if all(r["status"] == "ok" for r in results) else 1


def _disk(path: Path) -> int:
    return sum(p.stat().st_size for p in path.glob("*.arrow")) if path.exists() else 0


def _load_planner(spec: str):
    """``package.module:ClassName`` -> planner class (same constructor as InterimPlanner)."""
    import importlib

    module, _, name = spec.partition(":")
    if not name:
        raise SystemExit("--planner expects 'package.module:ClassName'")
    return getattr(importlib.import_module(module), name)


def _replace(task, **changes):
    import dataclasses

    return dataclasses.replace(task, **changes)


def summarize(trajectory, plan, manifest, results, base_by_id, report, rollbacks, t_start, t_prepared,
              t_end, args, read_cache_usage):
    total = t_end - t_start
    cache_hits = sum(r.get("counters", {}).get("cache", {}).get("hits", 0) for r in results)
    cache_miss = sum(r.get("counters", {}).get("cache", {}).get("misses", 0) for r in results)
    memo_hits = sum(r.get("counters", {}).get("memo", {}).get("hits", 0) for r in results)
    memo_saved = sum(r.get("counters", {}).get("memo", {}).get("saved_s_x1000", 0) for r in results) / 1000
    base_ids = [r["pipeline_id"] for r in results if r["pipeline_id"] in base_by_id]
    base_total = sum(base_by_id[i]["wall_s"] for i in base_ids) if base_ids else None
    if base_total and args._baseline_total and set(base_ids) == set(args._baseline_selection or []):
        base_total = args._baseline_total  # baseline run: its end-to-end wall time, same harness
    scored = [r for r in results if r["pipeline_id"] in base_by_id and r["score"] is not None
              and base_by_id[r["pipeline_id"]].get("score") is not None]
    parity = all(abs(r["score"] - base_by_id[r["pipeline_id"]]["score"]) <= args.tolerance for r in scored) \
        if scored else None
    maximize = trajectory.maximize

    def best(pairs):
        vals = [s for s in pairs if s is not None]
        return (max(vals) if maximize else min(vals)) if vals else None

    def ranking(scores):
        return [pid for pid, _ in sorted(scores, key=lambda x: (-x[1] if maximize else x[1], x[0]))]

    ranking_ok = None
    if scored:
        ranking_ok = ranking([(r["pipeline_id"], r["score"]) for r in scored]) == ranking(
            [(r["pipeline_id"], base_by_id[r["pipeline_id"]]["score"]) for r in scored])
    overhead = (t_prepared - t_start) + sum(r.get("rollback_wall_s", 0) for r in results)
    return {
        "total_wall_s": total,
        "pipelines": len(results),
        "failed": sum(1 for r in results if r["status"] != "ok"),
        "baseline_total_wall_s": base_total,
        "speedup": (base_total / total) if base_total else None,
        "best_score": best([r["score"] for r in results]),
        "baseline_best_score": best([base_by_id[i].get("score") for i in base_ids]) if base_ids else None,
        "score_parity": parity,
        "ranking_preserved": ranking_ok,
        "peak_rss_bytes": report.peak_rss_bytes,
        "worker_idle_fraction": report.worker_idle_fraction,
        "thread_utilization": report.thread_utilization,
        "memo_hits": memo_hits,
        "memo_saved_s": memo_saved,
        "cache_hit_ratio": cache_hits / (cache_hits + cache_miss) if cache_hits + cache_miss else None,
        "cache_disk_bytes": read_cache_usage,
        "optimizer_overhead_s": overhead,
        "optimizer_overhead_fraction": overhead / total if total else None,
        "rollbacks": len(rollbacks),
        "rules_applied": {rid: sum(v["applied"].get(rid, 0) for v in manifest["pipelines"].values())
                          for rid in plan.rules},
    }


def write_reports(out: Path, payload: dict) -> None:
    s, plan = payload["summary"], payload["plan"]
    fields = ["pipeline_id", "step", "status", "score", "wall_s", "worker", "start_s", "end_s", "peak_rss_bytes",
              "rolled_back", "error"]
    with open(out / "pipelines.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        w.writerows(payload["results"])

    def f(v, fmt="{:.2f}"):
        return "n/a" if v is None else fmt.format(v)

    lines = [f"# Optimized run: {payload['meta']['trajectory']} ({payload['meta']['config']})", "",
             f"- Enabled: {', '.join(plan['enabled']) or 'none'}; up to {plan['workers']} task(s) at once; "
             + (f"{plan['total_threads']} threads shared by water-filling (thread utilization "
                f"{f(s.get('thread_utilization'), '{:.0%}')})" if plan.get("budget")
                else f"{plan['threads'] or 'default'} threads each"),
             f"- Fit memoization: {s.get('memo_hits', 0)} hits, {s.get('memo_saved_s', 0):.0f} s of fitting skipped",
             f"- Total wall time: **{s['total_wall_s']:.1f} s**"
             + (f" vs baseline {s['baseline_total_wall_s']:.1f} s -> **speedup {s['speedup']:.2f}x**"
                if s.get("speedup") else ""),
             f"- Best score {f(s['best_score'], '{:.6g}')} (baseline {f(s['baseline_best_score'], '{:.6g}')}); "
             f"per-pipeline score parity: {s['score_parity']}; ranking preserved: {s['ranking_preserved']}; "
             f"rollbacks: {s['rollbacks']}",
             f"- Peak RAM (all workers): {s['peak_rss_bytes'] / 1e9:.2f} GB; worker idle fraction "
             f"{f(s['worker_idle_fraction'], '{:.1%}')}; cache hit ratio {f(s['cache_hit_ratio'], '{:.1%}')} "
             f"({s['cache_disk_bytes'] / 1e6:.0f} MB on disk)",
             f"- Optimizer overhead {s['optimizer_overhead_s']:.1f} s ({f(s['optimizer_overhead_fraction'], '{:.1%}')}); "
             f"rewrites applied: {s['rules_applied']}", "",
             "## Decisions", ""] + [f"- **{k}**: {v}" for k, v in plan["reasons"].items()] + [
             "", "## Pipelines (trajectory order)", "",
             "| pipeline | step | status | wall s | worker | score | rolled back |", "|---|---|---|---|---|---|---|"]
    if graph := s.get("dag"):
        lines[2:2] = [f"- DAG: {graph['shared_nodes']} shared nodes, {graph['cache_hits']} cache hits, "
                      f"{graph['read_dependencies_skipped']} upstream evaluations skipped, "
                      f"{graph['elided_operations']} redundant operators removed. See `dag.html`."]
    for r in payload["results"]:
        lines.append(f"| {r['pipeline_id']} | {r['step']} | {r['status']} | {r['wall_s']:.1f} | {r.get('worker')} | "
                     f"{f(r['score'], '{:.6g}')} | {'yes' if r.get('rolled_back') else ''} |")
    (out / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def build_parser():
    parser = argparse.ArgumentParser(prog="python -m deai.optimize", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    from deai.codeopt.dag_analysis import PASSES

    graph = sub.add_parser("dag", help="analyze and visualize preprocessing dependencies without running pipelines")
    graph.add_argument("trajectories", nargs="+")
    graph.add_argument("--out", type=Path)
    graph.add_argument("--html", type=Path, help="write the interactive operator graph")
    graph.add_argument("--kind", choices=("operators", "prefix", "redundancy"), default="operators")
    graph.add_argument("--dag-rules", type=_dag_passes, default=PASSES)
    graph.set_defaults(func=cmd_dag)
    audit = sub.add_parser("dag-audit", help="compile and validate all optimizer rewrites, and export each DAG")
    audit.add_argument("trajectories", nargs="+")
    audit.add_argument("--out", type=Path, required=True)
    audit.add_argument("--smoke", action="store_true", help="compare preprocessing on synthetic inputs")
    audit.set_defaults(func=cmd_dag_audit)
    demo = sub.add_parser("dag-demo", help="benchmark DAG ablations on generated CSV data")
    demo.add_argument("--out", type=Path, required=True, help="directory for a new demo run")
    demo.add_argument("--rows", type=int, default=300_000)
    demo.set_defaults(func=cmd_dag_demo)
    for name, func in (("plan", cmd_plan), ("run", cmd_run)):
        p = sub.add_parser(name)
        p.add_argument("trajectory")
        p.add_argument("--baseline", help="scores/times to compare with: profile.json or results.json of a "
                                          "`--config baseline` run (fairest: same harness, same session)")
        p.add_argument("--profile", help="profile.json used by the planner (default: --baseline if it is one)")
        p.add_argument("--config", choices=("auto", "baseline", "all"), default="auto")
        p.add_argument("--only", help="exactly these options, e.g. 'R1,parallel'")
        p.add_argument("--enable", help="add options to the automatic plan, e.g. 'R7'")
        p.add_argument("--disable", help="remove options from the automatic plan")
        p.add_argument("--workers", type=int)
        p.add_argument("--threads", type=int)
        p.add_argument("--dag-rules", type=_dag_passes, default=PASSES,
                       help="comma-separated DAG passes: " + ",".join(PASSES) + ", or none")
        p.set_defaults(func=func)
        if name == "run":
            p.add_argument("--steps", help="e.g. '1,2'")
            p.add_argument("--pipelines", help="comma-separated pipeline ids")
            p.add_argument("--out")
            p.add_argument("--tolerance", type=float, default=1e-9)
            p.add_argument("--no-rollback", action="store_true")
            p.add_argument("--cache-dir")
            p.add_argument("--keep-cache", action="store_true", help="reuse the cache of a previous run (unfair)")
            p.add_argument("--cache-min-hits", type=int, default=2)
            p.add_argument("--cache-min-seconds", type=float, default=0.5)
            p.add_argument("--max-jobs", type=int, default=25, help="warm worker recycles after N pipelines")
            p.add_argument("--max-rss-mb", type=float, default=3000, help="warm worker recycles above this RSS")
            p.add_argument("--memo-min-seconds", type=float, default=0.5,
                           help="memoize only fits that took at least this long")
            p.add_argument("--planner", help="task-graph planner 'package.module:Class' "
                                             "(default: deai.orchestration.planner:InterimPlanner)")
            p.add_argument("--no-borrowing", action="store_true",
                           help="ablation: grants are set when a task starts, freed threads are not lent out")
            p.add_argument("--env", action="append", metavar="KEY=VALUE", help="workload variable, e.g. TAXI_READ_ROWS=300000")
    return parser


def main(argv=None) -> int:
    import os

    args = build_parser().parse_args(argv)
    for pair in getattr(args, "env", None) or []:
        key, _, value = pair.partition("=")
        os.environ[key] = value
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
