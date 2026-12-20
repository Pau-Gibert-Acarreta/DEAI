"""Workload-aware optimization planner: one rulebook, decisions from measured workload features.

No trajectory-specific logic: every decision is a threshold on features that any trajectory has.

Features (cheap):
1. **Static** (always): AST rule matches (dry-run rewrite), forest constructors, imports, read call
   sites repeated across pipelines, step widths.
2. **Profile** (optional ``profile.json`` from ``deai.profiling``, e.g. of a previous run or of the
   first step): per-pipeline wall, peak RAM, stage times, per-operation time and CPU/wall.

Decisions (each with a human-readable reason, written to ``plan.json``):

| option | selected when |
|---|---|
| R1 forest threads | forest constructors with ``n_jobs`` 1/None; with a profile: forest-fit share ≥ 5 %, CPU/wall < 1.5, mean fit ≥ 0.5 s |
| R2 / R3 / R4 / R6 | static matches; with a profile: the targeted ops' share ≥ the rule's threshold |
| R7 Polars readers | experimental, only on request (``--enable R7``) |
| cache | repeated reads (profile: duplicate-read time ≥ max(5 s, 1 %); static: same read site in ≥ 2 pipelines) |
| warm workers | import+startup share ≥ 5 % (profile) or ≥ 10 pipelines (static) |
| workers × threads | minimizes the projected makespan (LPT per step, barriers) under ``workers × threads ≤ cores`` and ``workers × peak RAM ≤ 85 % of RAM`` |
"""

from __future__ import annotations

import ast
import collections
import json
import os
from dataclasses import asdict, dataclass, field
from pathlib import Path

from deai.common.trajectory import Trajectory

from .rewrite import DEFAULT_ORDER, RULE_ORDER, rewrite_source

FOREST_NAMES = {"RandomForestRegressor", "RandomForestClassifier", "ExtraTreesRegressor", "ExtraTreesClassifier"}
READERS = {"read_csv", "read_parquet", "read_feather", "read_json", "read_excel", "read_pickle"}
OPTIONS = ("R1", "R2", "R3", "R4", "R5", "R6", "R7", "cache", "warm", "parallel", "memo", "budget", "dag")
EXPERIMENTAL = {"R7"}
# Rule -> profile operations it accelerates, minimum share of wall time, expected speedup (benchmarks).
RULE_OPS = {
    "R2": (("pandas.NDFrame.sample", "pandas.read_parquet"), 0.01, 1.7),
    "R3": (("pandas.str.contains", "pandas.str.upper", "pandas.str.lower"), 0.01, 1.6),
    "R4": (("pandas.Series.map",), 0.01, 3.2),
    "R5": (("pandas.str.",), 0.01, 2.0),  # prefix: every traced string method (benchmark 1.4-4x)
}
R1_EFFICIENCY = 0.36  # measured: 4.2x at 10 threads -> 1 + 9 * 0.36
GB = 1024**3


@dataclass
class Plan:
    trajectory: str
    rules: list[str] = field(default_factory=list)  # AST rules
    forest_threads: int = 0  # R1 budget (0 = off)
    polars: bool = False  # R7
    dag: dict = field(default_factory=dict)
    cache: bool = False
    warm: bool = False
    workers: int = 1  # upper bound on concurrent tasks (step width, RAM)
    threads: int | None = None  # fixed per-task threads, only when the live budget is off
    memo: bool = False  # fit memoization (intermediate-result reuse)
    budget: bool = False  # live thread budget (water-filling + borrowing); includes R1
    total_threads: int = 1
    preimport: list[str] = field(default_factory=list)
    reasons: dict = field(default_factory=dict)
    estimates: dict = field(default_factory=dict)

    @property
    def enabled(self) -> list[str]:
        out = (["R1"] if self.forest_threads > 1 or self.budget else []) + list(self.rules)
        out += (["R7"] if self.polars else []) + (["cache"] if self.cache else [])
        out += (["warm"] if self.warm else []) + (["parallel"] if self.workers > 1 else [])
        out += (["memo"] if self.memo else []) + (["budget"] if self.budget else [])
        return out

    def to_json(self) -> dict:
        d = asdict(self)
        d["enabled"] = self.enabled
        return d


# ------------------------------------------------------------------------------------ features
def static_features(trajectory: Trajectory) -> dict:
    imports = collections.Counter()
    read_sites = collections.Counter()
    forests = {"single_job": 0, "parallel": 0}
    matches = collections.Counter()
    for ref in trajectory.pipelines():
        path = trajectory.folder / ref.file
        source = path.read_text(encoding="utf-8")
        tree = ast.parse(source)
        local = {p.stem for p in trajectory.folder.glob("*.py")}
        mods = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                mods |= {a.name for a in node.names}
            elif isinstance(node, ast.ImportFrom) and node.module and not node.level:
                mods.add(node.module)
            elif isinstance(node, ast.Call):
                fn = node.func
                name = fn.attr if isinstance(fn, ast.Attribute) else getattr(fn, "id", "")
                if name in READERS and node.args:
                    read_sites[(name, ast.dump(node.args[0]))] += 1
                if name in FOREST_NAMES:
                    nj = next((k.value for k in node.keywords if k.arg == "n_jobs"), None)
                    single = nj is None or (isinstance(nj, ast.Constant) and nj.value in (None, 1))
                    forests["single_job" if single else "parallel"] += 1
        imports.update(m for m in mods if m.split(".")[0] not in local and m != "__future__")
        _src, applied, _err = rewrite_source(source, path, DEFAULT_ORDER)
        matches.update({rid: len(lines) for rid, lines in applied.items()})
    widths = [len(s["pipelines"]) for s in trajectory.steps]
    return {"pipelines": sum(widths), "steps": len(widths), "max_step_width": max(widths),
            "step_widths": widths, "imports": dict(imports), "rule_matches": dict(matches),
            "forests": forests, "repeated_read_sites": sum(1 for c in read_sites.values() if c >= 2)}


def profile_features(profile: dict) -> dict:
    pipes = profile["pipelines"]
    total = sum(p["wall_s"] for p in pipes) or 1.0
    op_time, op_cpu, op_calls = collections.Counter(), collections.Counter(), collections.Counter()
    for p in pipes:
        for o in p.get("ops") or []:
            op_time[o["op"]] += o["excl_s"]
            op_cpu[o["op"]] += o["cpu_excl_s"]
            op_calls[o["op"]] += o["calls"]
    stage = collections.Counter()
    for p in pipes:
        stage.update(p.get("stage_wall_s") or {})
    reuse = (profile.get("analysis", {}).get("reuse_dynamic") or {}).get("by_kind") or {}
    dup_read_s = (reuse.get("read") or {}).get("duplicate_s") or _duplicate_read_seconds(pipes)
    dup_fit_s = sum((reuse.get(k) or {}).get("duplicate_s") or 0.0 for k in ("fit", "fit_transform"))
    return {
        "total_wall_s": total,
        "pipeline_wall_s": {p["pipeline_id"]: p["wall_s"] for p in pipes},
        "pipeline_peak_bytes": {p["pipeline_id"]: (p.get("process") or {}).get("peak_tree_rss_bytes")
                                or (p.get("process") or {}).get("peak_rss_bytes") or 0 for p in pipes},
        "pipeline_ops": {p["pipeline_id"]: p.get("ops") or [] for p in pipes},
        "op_time": dict(op_time), "op_cpu": dict(op_cpu), "op_calls": dict(op_calls),
        "stage_share": {k: v / total for k, v in stage.items()},
        "duplicate_read_s": dup_read_s,
        "duplicate_fit_s": dup_fit_s,
        "scores": {p["pipeline_id"]: p.get("score") for p in pipes},
    }


def _duplicate_read_seconds(pipes) -> float:
    seen, dup = set(), 0.0
    for p in pipes:
        for e in p.get("events") or []:
            if e.get("kind") == "read" and e.get("key"):
                if e["key"] in seen:
                    dup += e.get("wall_s") or 0.0
                seen.add(e["key"])
    return dup


def _share(pf, ops) -> float:
    """Share of wall time in ``ops``; an entry ending in '.' is a prefix (e.g. 'pandas.str.')."""
    def hit(name):
        return any(name.startswith(o) if o.endswith(".") else name == o for o in ops)

    return sum(t for name, t in pf["op_time"].items() if hit(name)) / pf["total_wall_s"]


# ------------------------------------------------------------------------------------ planning
def _project_pipeline(ops, wall, threads, forest_on) -> float:
    """Projected wall of one pipeline when it gets ``threads`` cores."""
    t = wall
    for o in ops:
        e, cpu = o["excl_s"], o["cpu_excl_s"]
        if e <= 0:
            continue
        par = cpu / e
        if "BaseForest.fit" in o["op"] and par < 1.5 and forest_on:
            t -= e - e / (1 + (threads - 1) * R1_EFFICIENCY)
        elif par > 1.5:  # already multithreaded: needs its cores
            t -= e - (e * par) / min(threads, max(par, 1.0))
    return max(t, 0.05 * wall)


def _lpt(times, workers) -> float:
    loads = [0.0] * workers
    for x in sorted(times, reverse=True):
        loads[loads.index(min(loads))] += x
    return max(loads)


def plan_trajectory(trajectory: Trajectory, profile: dict | None = None, cores: int | None = None,
                    ram_bytes: int | None = None, enable=(), disable=(), only=None,
                    workers: int | None = None, threads: int | None = None, dag_summary=None) -> Plan:
    cores = cores or os.cpu_count() or 1
    if ram_bytes is None:
        try:
            import psutil

            ram_bytes = psutil.virtual_memory().total
        except ImportError:  # pragma: no cover
            ram_bytes = 8 * GB
    sf = static_features(trajectory)
    pf = profile_features(profile) if profile else None
    plan = Plan(trajectory=trajectory.folder.name)
    why = plan.reasons
    want: dict[str, bool] = {}

    # --- AST rules
    for rid in ("R2", "R3", "R4", "R5", "R6"):
        n = sf["rule_matches"].get(rid, 0)
        if not n:
            want[rid], why[rid] = False, "no matching code"
        elif pf and rid in RULE_OPS:
            ops, min_share, speed = RULE_OPS[rid]
            share = _share(pf, ops)
            gain = share * pf["total_wall_s"] * (1 - 1 / speed)
            want[rid] = share >= min_share
            why[rid] = f"{n} sites; target ops {share:.1%} of time (threshold {min_share:.0%}), est. gain {gain:.0f}s"
        else:
            want[rid], why[rid] = True, f"{n} matching sites (rewrite is cheap and validated)"

    # --- R1
    f = sf["forests"]
    if not f["single_job"]:
        want["R1"], why["R1"] = False, "no single-job forest constructors"
    elif pf:
        e = pf["op_time"].get("sklearn:BaseForest.fit", 0.0)
        calls = pf["op_calls"].get("sklearn:BaseForest.fit", 0) or 1
        par = pf["op_cpu"].get("sklearn:BaseForest.fit", 0.0) / e if e else 0.0
        share = e / pf["total_wall_s"]
        want["R1"] = share >= 0.05 and par < 1.5 and e / calls >= 0.5
        why["R1"] = f"forest fit {share:.1%} of time, CPU/wall {par:.2f}, mean fit {e / calls:.2f}s"
    else:
        want["R1"], why["R1"] = True, f"{f['single_job']} single-job forest constructors"

    # --- R7
    want["R7"], why["R7"] = False, "experimental: enable explicitly (verified once per read)"

    # --- cache
    if pf:
        dup = pf["duplicate_read_s"]
        want["cache"] = dup >= max(5.0, 0.01 * pf["total_wall_s"])
        why["cache"] = f"duplicate read time {dup:.0f}s ({dup / pf['total_wall_s']:.1%})"
    else:
        want["cache"] = sf["repeated_read_sites"] > 0
        why["cache"] = f"{sf['repeated_read_sites']} read sites repeated across pipelines"

    # --- warm workers
    if pf:
        share = pf["stage_share"].get("startup", 0) + pf["stage_share"].get("import", 0)
        want["warm"] = share >= 0.05
        why["warm"] = f"import+startup {share:.1%} of time (threshold 5%)"
    else:
        want["warm"] = sf["pipelines"] >= 10
        why["warm"] = f"{sf['pipelines']} pipelines"
    want["parallel"] = sf["max_step_width"] > 1
    why["parallel"] = f"max {sf['max_step_width']} independent pipelines per step"

    # --- fit memoization (intermediate-result reuse)
    if pf:
        dup = pf["duplicate_fit_s"]
        want["memo"] = dup >= max(5.0, 0.01 * pf["total_wall_s"])
        why["memo"] = f"duplicate fit/fit_transform time {dup:.0f}s ({dup / pf['total_wall_s']:.1%})"
    else:
        want["memo"] = sf["forests"]["single_job"] + sf["forests"]["parallel"] > 0
        why["memo"] = "forest fits present (memoized only with a fixed random_state)"

    # --- live thread budget: water-filling over running tasks; also covers R1 (forest fits)
    want["budget"] = True
    why["budget"] = (f"{cores} threads shared by running tasks; scalable work: "
                     + ("forest fits " if sf["forests"]["single_job"] + sf["forests"]["parallel"] else "")
                     + "GBDT/HistGB/CV calls are capped to their grant; BLAS untouched")
    plan.dag = dag_summary or {}
    shared = plan.dag.get("shared_transforms", 0)
    target_share = _share(pf, ("pandas.NDFrame.sample", "pandas.read_csv", "pandas.read_parquet")) if pf else None
    consumers = plan.dag.get("max_transform_consumers", 0)
    want["dag"] = (shared >= 2 or consumers >= 3) and target_share is not None and target_share >= 0.05
    evidence = f"profiled read/sample share {target_share:.1%}" if target_share is not None else "no timing profile"
    why["dag"] = (f"{shared} shared transform candidates, up to {consumers} pipeline consumers, {evidence}; "
                  "auto requires two candidates or three consumers at one candidate, and a 5% share")

    # --- user overrides (ablation)
    if only is not None:
        want = {k: (k in only) for k in OPTIONS}
        for k in OPTIONS:
            why.setdefault(k, "")
            why[k] = f"forced {'on' if k in only else 'off'} (--only); " + why[k]
    for k in enable:
        want[k] = True
        why[k] = "forced on (--enable); " + why.get(k, "")
    for k in disable:
        want[k] = False
        why[k] = "forced off (--disable); " + why.get(k, "")

    plan.rules = [r for r in RULE_ORDER if want.get(r)]
    plan.polars, plan.cache, plan.warm = want.get("R7", False), want.get("cache", False), want.get("warm", False)
    if plan.warm:
        plan.preimport = sorted(m for m, c in sf["imports"].items() if c >= 2)

    # --- workers x threads (inter vs intra pipeline parallelism)
    max_w = sf["max_step_width"] if want.get("parallel") else 1
    peak = max(pf["pipeline_peak_bytes"].values()) if pf and pf["pipeline_peak_bytes"] else 0
    if peak:
        w_mem = max(1, int((0.85 * ram_bytes - GB) // peak))
        max_w = min(max_w, w_mem)
        why["memory"] = f"peak {peak / GB:.1f} GB per pipeline -> at most {w_mem} concurrent on {ram_bytes / GB:.0f} GB"
    max_w = max(1, min(max_w, cores))
    candidates = {}
    if pf:
        by_step = {}
        for ref in trajectory.pipelines():
            by_step.setdefault(ref.step, []).append(ref.pipeline_id)
        for w in range(1, max_w + 1):
            t = max(1, cores // w)
            makespan = 0.0
            for ids in by_step.values():
                times = [_project_pipeline(pf["pipeline_ops"].get(i, []), pf["pipeline_wall_s"].get(i, 0.0), t,
                                           want.get("R1", False)) for i in ids]
                makespan += _lpt(times, w)
            candidates[w] = (t, makespan)
        best_w = min(candidates, key=lambda w: candidates[w][1])
        plan.estimates["makespan_by_workers"] = {w: {"threads": t, "projected_s": round(m, 1)}
                                                 for w, (t, m) in candidates.items()}
        plan.estimates["baseline_s"] = round(pf["total_wall_s"], 1)
    else:
        best_w = min(max_w, max(1, cores // 4)) if max_w > 1 else 1
    plan.memo = want.get("memo", False)
    plan.budget = want.get("budget", False)
    plan.total_threads = threads if (threads and plan.budget) else cores
    if plan.budget:
        # Live budget: run up to the step width / RAM limit and let water-filling split the threads.
        plan.workers = workers or max_w
        plan.threads = None
        plan.forest_threads = 0
        why["workers"] = (f"up to {plan.workers} concurrent tasks; {plan.total_threads} threads re-split by "
                          "water-filling on every task start/finish")
    else:
        plan.workers = workers or best_w
        t = threads or max(1, cores // plan.workers)
        plan.threads = t if plan.workers > 1 or threads else None
        plan.forest_threads = t if want.get("R1") else 0
        why["workers"] = (f"{plan.workers} workers x {t} threads on {cores} logical CPUs (fixed split)"
                          + (" (projected best)" if pf and not workers else ""))
    return plan


def save_plan(plan: Plan, path: Path) -> None:
    path.write_text(json.dumps(plan.to_json(), indent=1, default=str), encoding="utf-8")
