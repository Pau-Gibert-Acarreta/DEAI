"""Aggregate raw profiles into trajectory-level workload and reuse analysis."""

from __future__ import annotations

import heapq
import os
import statistics
from collections import defaultdict

from . import stages as S


def _median(values):
    values = [v for v in values if v is not None]
    return statistics.median(values) if values else None


def _spread(values):
    values = [v for v in values if v is not None]
    if len(values) < 2:
        return 0.0
    return statistics.pstdev(values)


# --------------------------------------------------------------------- pipelines
def summarize_pipelines(repetitions: list[list[dict]]) -> list[dict]:
    """One record per pipeline: median over repetitions + per-repetition values.

    Detailed fields (ops, events, counters) are taken from the repetition whose
    wall time is the median, so they stay internally consistent.
    """
    by_id = defaultdict(list)
    for records in repetitions:
        for record in records:
            by_id[record["pipeline_id"]].append(record)
    summaries = []
    for pid, runs in by_id.items():
        ok = [r for r in runs if r.get("status") == "ok"] or runs
        ok_sorted = sorted(ok, key=lambda r: r.get("wall_s") or 0)
        rep = ok_sorted[len(ok_sorted) // 2]
        summary = dict(rep)
        summary["repetitions"] = len(runs)
        summary["wall_s_runs"] = [r.get("wall_s") for r in runs]
        summary["detail_wall_s"] = rep.get("wall_s")  # wall of the run that ops/events come from
        summary["wall_s"] = _median(summary["wall_s_runs"])
        summary["wall_s_std"] = _spread(summary["wall_s_runs"])
        summary["scores"] = [r.get("score") for r in runs]
        summary["deterministic_score"] = len({s for s in summary["scores"] if s is not None}) <= 1
        if "stage_wall_s" in rep:
            summary["stage_wall_s"] = {
                st: _median([r.get("stage_wall_s", {}).get(st) for r in ok]) or 0.0
                for st in S.ALL_STAGES
            }
        summary["status"] = "ok" if all(r.get("status") == "ok" for r in runs) else "error"
        summaries.append(summary)
    summaries.sort(key=lambda s: (s["step"], s["variant_index"]))
    return summaries


# --------------------------------------------------------------------- trajectory
def stage_breakdown(pipelines: list[dict]) -> dict:
    total = sum(p.get("wall_s") or 0 for p in pipelines)
    wall = defaultdict(float)
    cpu = defaultdict(float)
    calls = defaultdict(int)
    for p in pipelines:
        for st, v in (p.get("stage_wall_s") or {}).items():
            wall[st] += v or 0
        for st, v in (p.get("stage_cpu_s") or {}).items():
            cpu[st] += v or 0
        for st, v in (p.get("stage_calls") or {}).items():
            calls[st] += v or 0
    attributed = sum(wall.values())
    rows = []
    for st in S.ALL_STAGES:
        w = wall.get(st, 0.0)
        rows.append({
            "stage": st, "group": S.STAGE_GROUPS[st], "wall_s": w,
            "share": w / total if total else 0.0,
            "cpu_s": cpu.get(st), "cpu_per_wall": (cpu[st] / w) if (w and st in cpu) else None,
            "traced_calls": calls.get(st, 0),
        })
    groups = defaultdict(float)
    for row in rows:
        groups[row["group"]] += row["wall_s"]
    return {
        "total_wall_s": total,
        "attributed_wall_s": attributed,
        "unattributed_wall_s": total - attributed,
        "stages": rows,
        "groups": [{"group": g, "wall_s": w, "share": w / total if total else 0.0}
                   for g, w in sorted(groups.items(), key=lambda kv: -kv[1])],
    }


def counters_total(pipelines: list[dict]) -> dict:
    totals = defaultdict(lambda: defaultdict(float))
    for p in pipelines:
        for st, counters in (p.get("counters") or {}).items():
            for name, value in counters.items():
                if name.endswith(("_max_bytes", "_peak_seen_bytes", "_max_features")):
                    totals[st][name] = max(totals[st][name], value or 0)
                else:
                    totals[st][name] += value or 0
    return {st: dict(c) for st, c in totals.items()}


def top_ops(pipelines: list[dict], limit: int = 30) -> list[dict]:
    agg = {}
    for p in pipelines:
        for op in p.get("ops") or []:
            key = (op["stage"], op["op"])
            rec = agg.setdefault(key, {"stage": op["stage"], "op": op["op"], "calls": 0,
                                       "excl_s": 0.0, "cpu_excl_s": 0.0, "pipelines": 0})
            rec["calls"] += op["calls"]
            rec["excl_s"] += op["excl_s"]
            rec["cpu_excl_s"] += op["cpu_excl_s"]
            rec["pipelines"] += 1
    # ops come from one representative run per pipeline (with an even number of runs that is
    # not the median wall), so shares are relative to that same run's wall time.
    total = sum(p.get("detail_wall_s") or p.get("wall_s") or 0 for p in pipelines) or 1.0
    rows = sorted(agg.values(), key=lambda r: -r["excl_s"])[:limit]
    for r in rows:
        r["share"] = r["excl_s"] / total
    return rows


def step_totals(pipelines: list[dict]) -> list[dict]:
    steps = defaultdict(list)
    for p in pipelines:
        steps[p["step"]].append(p)
    rows = []
    for step, ps in sorted(steps.items()):
        walls = [p.get("wall_s") or 0 for p in ps]
        rows.append({"step": step, "name": ps[0].get("step_name", ""), "pipelines": len(ps),
                     "sum_wall_s": sum(walls), "max_wall_s": max(walls), "min_wall_s": min(walls)})
    return rows


# --------------------------------------------------------------------- reuse (dynamic)
def dynamic_reuse(pipelines: list[dict]) -> dict:
    """Quantify identical work across pipelines from runtime fingerprints.

    Event kinds: ``read`` (always: path + file size/mtime + reader arguments),
    and with ``--fingerprint-data`` also ``split`` (identical data entering CV),
    ``fit`` and ``fit_transform`` (same estimator params on identical data).
    A duplicate is an event whose key was already seen earlier in trajectory
    order; its time is what a perfect cache would have saved.
    """
    total_wall = sum(p.get("wall_s") or 0 for p in pipelines) or 1.0
    seen: dict[tuple, tuple] = {}
    kinds = defaultdict(lambda: {"events": 0, "keyed": 0, "unique": 0, "duplicates": 0,
                                 "duplicate_s": 0.0, "dup_within_step": 0, "dup_across_steps": 0,
                                 "dup_within_pipeline": 0})
    for p in pipelines:
        for ev in p.get("events") or []:
            k = kinds[ev["kind"]]
            k["events"] += 1
            key = ev.get("key")
            if key is None:
                continue
            k["keyed"] += 1
            full = (ev["kind"], key)
            if full in seen:
                k["duplicates"] += 1
                k["duplicate_s"] += ev.get("wall_s") or 0.0
                first_pid, first_step = seen[full]
                if first_pid == p["pipeline_id"]:
                    k["dup_within_pipeline"] += 1
                elif first_step == p["step"]:
                    k["dup_within_step"] += 1
                else:
                    k["dup_across_steps"] += 1
            else:
                k["unique"] += 1
                seen[full] = (p["pipeline_id"], p["step"])
    for k in kinds.values():
        k["potential_hit_ratio"] = k["duplicates"] / k["keyed"] if k["keyed"] else None
        k["duplicate_share_of_trajectory"] = k["duplicate_s"] / total_wall

    prefix = prefix_reuse(pipelines)
    startup_import = [((p.get("stage_wall_s") or {}).get(S.STARTUP, 0) +
                       (p.get("stage_wall_s") or {}).get(S.IMPORT, 0)) for p in pipelines]
    warm_saving = sum(startup_import) - (max(startup_import) if startup_import else 0)
    keyed = sum(k["keyed"] for k in kinds.values())
    dups = sum(k["duplicates"] for k in kinds.values())
    return {
        "by_kind": dict(kinds),
        "potential_cache_hit_ratio": dups / keyed if keyed else None,
        "prefix_reuse": prefix,
        "warm_worker_saving_s": warm_saving,
        "warm_worker_saving_share": warm_saving / total_wall,
    }


def prefix_reuse(pipelines: list[dict]) -> dict:
    """Upper bound on time saved by caching shared *prefixes* of work.

    Each pipeline is a sequence of fingerprinted events with the script time at
    which they completed. Pipelines are inserted into a trie; a node shared by
    n pipelines is computed once instead of n times, saving (n-1) x the median
    duration of that segment (script time between the parent event and it,
    which includes the pandas code producing the fingerprinted data; import
    time is excluded because warm workers already remove it).
    """
    root = {"children": {}, "segments": []}
    total_wall = sum(p.get("wall_s") or 0 for p in pipelines) or 1.0
    for p in pipelines:
        node, prev_t = root, 0.0
        for ev in p.get("events") or []:
            t_end = ev["t_end"] - ev.get("import_s", 0.0)  # imports are counted as warm-worker saving
            key = ev.get("key")
            if key is None:
                break  # sequence identity is unknown past an unkeyed event
            child = node["children"].setdefault((ev["kind"], key), {"children": {}, "segments": [],
                                                                     "kind": ev["kind"]})
            child["segments"].append(max(0.0, t_end - prev_t))
            node, prev_t = child, t_end
    saved, shared_nodes, deepest = 0.0, 0, 0
    stack = [(root, 0)]
    while stack:
        node, depth = stack.pop()
        segs = node["segments"]
        if len(segs) > 1:
            saved += sum(segs) - statistics.median(segs)
            shared_nodes += 1
            deepest = max(deepest, depth)
        stack.extend((c, depth + 1) for c in node["children"].values())
    return {"saved_s": saved, "share_of_trajectory": saved / total_wall,
            "shared_prefix_nodes": shared_nodes, "deepest_shared_prefix": deepest}


# --------------------------------------------------------------------- parallelism
def lpt_makespan(costs: list[float], workers: int) -> float:
    heap = [0.0] * max(1, workers)
    for cost in sorted(costs, reverse=True):
        heapq.heapreplace(heap, heap[0] + cost)
    return max(heap)


def parallel_projection(pipelines: list[dict], worker_counts=None) -> dict:
    """Projected inter-pipeline parallelism with step barriers (from measured costs).

    Gives the *worker idle fraction* metric of our evaluation plan before any
    parallel runner exists, and the Amdahl-style bound with unlimited workers.
    """
    cpus = os.cpu_count() or 4
    worker_counts = worker_counts or sorted({2, 4, 8, cpus})
    steps = defaultdict(list)
    for p in pipelines:
        steps[p["step"]].append(p.get("wall_s") or 0.0)
    sequential = sum(sum(v) for v in steps.values())
    rows = []
    for w in worker_counts:
        makespan = sum(lpt_makespan(costs, w) for costs in steps.values())
        busy = sequential
        rows.append({"workers": w, "makespan_s": makespan,
                     "projected_speedup": sequential / makespan if makespan else None,
                     "worker_idle_fraction": 1 - busy / (w * makespan) if makespan else None})
    critical = sum(max(v) for v in steps.values()) if steps else 0.0
    return {"sequential_s": sequential, "critical_path_s": critical,
            "max_speedup_unlimited_workers": sequential / critical if critical else None,
            "by_workers": rows,
            "note": "assumes no memory/CPU contention; per-pipeline n_jobs ignored"}


# --------------------------------------------------------------------- quality
def quality(pipelines: list[dict], maximize: bool, baseline: dict | None, tol: float) -> dict:
    scored = [p for p in pipelines if p.get("score") is not None]
    best = (max if maximize else min)(scored, key=lambda p: p["score"]) if scored else None
    ranking = [p["pipeline_id"] for p in sorted(scored, key=lambda p: -p["score"] if maximize else p["score"])]
    out = {
        "best_pipeline": best["pipeline_id"] if best else None,
        "best_score": best["score"] if best else None,
        "ranking": ranking,
        "failed_pipelines": [p["pipeline_id"] for p in pipelines if p.get("status") != "ok"],
        "nondeterministic_pipelines": [p["pipeline_id"] for p in pipelines
                                       if not p.get("deterministic_score", True)],
    }
    if baseline:
        base_scores = {p["pipeline_id"]: p.get("score") for p in baseline.get("pipelines", [])}
        diffs = {}
        for p in scored:
            b = base_scores.get(p["pipeline_id"])
            if b is not None:
                diffs[p["pipeline_id"]] = abs(p["score"] - b)
        base_quality = baseline.get("quality", {})
        base_best = base_quality.get("best_score")
        out.update({
            "baseline_best_score": base_best,
            "best_score_within_tolerance": (abs(out["best_score"] - base_best) <= tol)
            if (base_best is not None and out["best_score"] is not None) else None,
            "max_abs_score_diff": max(diffs.values()) if diffs else None,
            "pipelines_outside_tolerance": sorted(k for k, d in diffs.items() if d > tol),
            "ranking_preserved": ranking == [r for r in base_quality.get("ranking", []) if r in ranking],
            "tolerance": tol,
        })
    return out


# --------------------------------------------------------------------- entry
def analyze(pipelines: list[dict], *, maximize: bool, baseline: dict | None = None,
            tol: float = 1e-9, static: dict | None = None) -> dict:
    breakdown = stage_breakdown(pipelines)
    total = breakdown["total_wall_s"]
    peak_main = [p.get("process", {}).get("peak_rss_bytes") for p in pipelines]
    peak_tree = [p.get("process", {}).get("peak_tree_rss_bytes") for p in pipelines]
    overhead = sum(p.get("profiler_overhead_s") or 0 for p in pipelines)
    reuse = dynamic_reuse(pipelines)
    qual = quality(pipelines, maximize, baseline, tol)
    parallel = parallel_projection(pipelines)
    base_total = baseline.get("summary", {}).get("total_wall_s") if baseline else None
    metrics = {
        # metrics promised in Presentation 1 (pitch slide "Evaluation")
        "trajectory_wall_s": total,
        "trajectory_speedup_vs_baseline": (base_total / total) if (base_total and total) else None,
        "predictive_quality_invariance": qual.get("best_score_within_tolerance"),
        "ranking_preserved": qual.get("ranking_preserved"),
        "peak_memory_bytes": max([v for v in peak_main + peak_tree if v] or [0]) or None,
        "worker_idle_fraction_projected": {r["workers"]: r["worker_idle_fraction"]
                                           for r in parallel["by_workers"]},
        "cache_hit_ratio_potential": reuse["potential_cache_hit_ratio"],
        "optimizer_overhead_fraction": None,  # filled by the optimizer/evaluation harness
        "profiler_overhead_fraction": overhead / total if total else None,
    }
    return {
        "summary": {
            "pipelines": len(pipelines),
            "failed": len(qual["failed_pipelines"]),
            "total_wall_s": total,
            "total_cpu_s": sum(p.get("cpu_s") or 0 for p in pipelines),
            "cpu_utilization": (sum(p.get("cpu_s") or 0 for p in pipelines) / total) if total else None,
            "peak_rss_bytes_max": max([v for v in peak_main if v] or [0]) or None,
            "peak_tree_rss_bytes_max": max([v for v in peak_tree if v] or [0]) or None,
            "profiler_overhead_s": overhead,
        },
        "metrics": metrics,
        "stages": breakdown,
        "steps": step_totals(pipelines),
        "counters": counters_total(pipelines),
        "top_ops": top_ops(pipelines),
        "quality": qual,
        "parallelism": parallel,
        "reuse_dynamic": reuse,
        "reuse_static": static,
    }
