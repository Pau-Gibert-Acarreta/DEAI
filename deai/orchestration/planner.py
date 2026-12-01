"""Interim planner: one :class:`TaskSpec` per pipeline script, step barriers as dependencies.

This is the piece the DAG planner replaces. It shows everything a planner has to provide:

* ``dependencies``: every task of step k depends on every task of step k-1 (the manifests declare a
  barrier between steps); tasks inside a step are independent.
* ``ThreadProfile``: from a baseline profile when available (measured per-operation time and
  CPU/wall: forest fits scale with threads, GBDT fits already use threads, the rest is serial),
  otherwise from static AST features (forest / gradient-boosting / CV usage).
* ``expected_cache_reads``: file reads with a literal path, so the cache knows how many tasks will
  read a file (consumer counts) and can share it from the first read and free it after the last.
* ``expected_peak_bytes``: from the profile, for the memory guard.
"""

from __future__ import annotations

import ast
import os
from pathlib import Path

from deai.common.tasks import DEFAULT_EFFICIENCY, ArtifactRef, ScriptRun, TaskGraph, TaskSpec, ThreadProfile
from deai.common.trajectory import Trajectory

FOREST = {"RandomForestRegressor", "RandomForestClassifier", "ExtraTreesRegressor", "ExtraTreesClassifier"}
GBDT = {"LGBMRegressor", "LGBMClassifier", "XGBRegressor", "XGBClassifier", "CatBoostRegressor",
        "CatBoostClassifier", "HistGradientBoostingRegressor", "HistGradientBoostingClassifier", "train"}
READERS = {"read_csv", "read_parquet", "read_feather", "read_json", "read_excel", "read_pickle"}
THREADED_OPS = ("lightgbm", "xgboost", "catboost", "HistGradientBoosting")


def static_profile(source: str, cores: int) -> ThreadProfile:
    """Rough scaling from code features when no profile exists."""
    tree = ast.parse(source)
    names = {n.func.attr if isinstance(n.func, ast.Attribute) else getattr(n.func, "id", "")
             for n in ast.walk(tree) if isinstance(n, ast.Call)}
    if names & FOREST:
        return ThreadProfile(weight=1.0, parallel_fraction=0.85, max_threads=cores)
    if names & GBDT:
        return ThreadProfile(weight=1.0, parallel_fraction=0.6, max_threads=cores, efficiency=0.6)
    return ThreadProfile(weight=1.0, parallel_fraction=0.0, max_threads=1)


def profile_thread_profile(pipeline: dict, cores: int) -> ThreadProfile:
    """Scaling from measured per-operation times of one pipeline (deai.profiling profile.json)."""
    wall = float(pipeline.get("wall_s") or 0.0) or 1.0
    serial, scalable, eff_weighted = wall, 0.0, 0.0
    for op in pipeline.get("ops") or []:
        excl, cpu = float(op["excl_s"]), float(op["cpu_excl_s"])
        if excl <= 0:
            continue
        par = cpu / excl
        if "BaseForest.fit" in op["op"] and par < 1.5:
            serial -= excl
            scalable += excl
            eff_weighted += excl * DEFAULT_EFFICIENCY
        elif par > 1.5 or any(k in op["op"] for k in THREADED_OPS):
            single = excl * max(par, 1.0)  # time it would take on one thread
            serial -= excl
            scalable += single
            eff_weighted += single * max(0.05, min(1.0, (par - 1) / max(1, cores - 1)))
    serial = max(serial, 0.0)
    single_total = serial + scalable
    if scalable <= 0.02 * single_total:
        return ThreadProfile(weight=wall, parallel_fraction=0.0, max_threads=1)
    return ThreadProfile(weight=single_total, parallel_fraction=scalable / single_total, max_threads=cores,
                         efficiency=eff_weighted / scalable)


def literal_reads(source: str, folder: Path) -> list[str]:
    """Resolved paths of reader calls whose first argument is a string literal."""
    out = []
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.Call):
            fn = node.func
            name = fn.attr if isinstance(fn, ast.Attribute) else getattr(fn, "id", "")
            if name in READERS and node.args and isinstance(node.args[0], ast.Constant) \
                    and isinstance(node.args[0].value, str):
                out.append(str((folder / node.args[0].value).resolve()))
    return out


class InterimPlanner:
    def __init__(self, trajectory: Trajectory, scripts: dict[str, str] | None = None,
                 profile: dict | None = None, cores: int | None = None, steps=None, pipelines=None):
        self.trajectory = trajectory
        self.scripts = scripts or {}
        self.profile = {p["pipeline_id"]: p for p in (profile or {}).get("pipelines", [])}
        self.cores = cores or os.cpu_count() or 1
        self.steps = set(steps) if steps else None
        self.pipelines = set(pipelines) if pipelines else None

    def plan(self) -> TaskGraph:
        graph = TaskGraph()
        previous: list[str] = []
        folder = self.trajectory.folder
        for step, refs in sorted(self.trajectory.pipelines_by_step().items()):
            if self.steps and step not in self.steps:
                continue
            current = []
            for ref in refs:
                if self.pipelines and ref.pipeline_id not in self.pipelines:
                    continue
                original = folder / ref.file
                source = original.read_text(encoding="utf-8")
                prof = self.profile.get(ref.pipeline_id)
                threads = profile_thread_profile(prof, self.cores) if prof else static_profile(source, self.cores)
                peak = (prof or {}).get("process", {}).get("peak_tree_rss_bytes") if prof else None
                graph.add(TaskSpec(
                    task_id=ref.pipeline_id,
                    run=ScriptRun(script=self.scripts.get(ref.pipeline_id, str(original)), original=str(original),
                                  cwd=str(folder)),
                    dependencies=tuple(previous),
                    threads=threads,
                    expected_cache_reads=tuple(ArtifactRef(p, "file") for p in literal_reads(source, folder)),
                    expected_peak_bytes=peak,
                    pipeline_id=ref.pipeline_id,
                    group=f"step {step}",
                    meta={"step": step, "baseline_wall_s": (prof or {}).get("wall_s"),
                          "baseline_score": (prof or {}).get("score")},
                ))
                current.append(ref.pipeline_id)
            if current:
                previous = current
        graph.validate()
        return graph


def expected_file_reads(graph: TaskGraph) -> dict[str, int]:
    """Consumer counts of file artifacts, for the read cache's liveness."""
    return {k: n for k, n in graph.consumer_counts().items()
            if any(r.key == k and r.kind == "file" for t in graph.tasks.values() for r in t.expected_cache_reads)}
