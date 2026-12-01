"""Execution contracts shared by planners and the executor (the DAG integration boundary).

A *planner* turns a trajectory into a :class:`TaskGraph` of :class:`TaskSpec` nodes. The
executor (:mod:`deai.orchestration.executor`) runs any valid graph: it never looks at how the
graph was produced. Two planners exist or are planned:

* :class:`deai.orchestration.planner.InterimPlanner` (today): one task per pipeline script, every
  task depends on all tasks of the previous step, which is how the step barrier is expressed.
* The DAG planner (Samar, later): emits finer tasks (preprocessing branches, CV folds, fits) with
  real data dependencies, lineage cache keys and consumer counts, in the same structures.

Design rules (they keep the executor planner-agnostic):

* Everything in a ``TaskSpec`` is plain data and picklable; workers are separate processes.
* Ordering lives only in ``dependencies``; data hand-over lives only in ``inputs`` / ``outputs``
  (:class:`ArtifactRef` keys). A planner never talks to workers directly.
* ``ThreadProfile`` describes *how a task scales*; the executor decides how many threads it gets.
* Cache keys are planner-provided when possible (lineage keys: hash of the operation and its
  inputs' keys, so data never has to be hashed); the runtime falls back to fingerprints.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, field
from typing import Iterable, Literal, Protocol

# ----------------------------------------------------------------------------------- threads

#: Parallel efficiency per extra thread measured for sklearn forest fits on the dev laptop
#: (4.2x at 10 threads). Planners may pass their own value per task.
DEFAULT_EFFICIENCY = 0.36


@dataclass(frozen=True)
class ThreadProfile:
    """How a task's run time responds to threads: ``T(w) = weight * ((1-p) + p / speedup(w))``.

    * ``weight``: expected run time in seconds with one thread (relative values are enough).
    * ``parallel_fraction`` (p): share of that time that can use more threads.
    * ``min_threads`` / ``max_threads``: bounds the budget manager respects.
    * ``efficiency``: speedup(w) = 1 + (w - 1) * efficiency.
    """

    weight: float = 1.0
    parallel_fraction: float = 0.0
    min_threads: int = 1
    max_threads: int = 1
    efficiency: float = DEFAULT_EFFICIENCY

    def time(self, threads: int) -> float:
        w = max(self.min_threads, min(int(threads), self.max_threads))
        speedup = 1.0 + (w - 1) * self.efficiency
        return self.weight * ((1.0 - self.parallel_fraction) + self.parallel_fraction / speedup)


# ---------------------------------------------------------------------------------- artifacts

@dataclass(frozen=True)
class ArtifactRef:
    """A cacheable value: a file read, an intermediate result or a fitted state.

    ``key`` must be stable across processes. For planner-produced values use
    :func:`lineage_key`; for files use the resolved path (the cache adds size and mtime).
    """

    key: str
    kind: Literal["file", "result", "state"] = "result"
    label: str = ""


def lineage_key(operation: str, config: dict | None = None, input_keys: Iterable[str] = ()) -> str:
    """Merkle-style key: hash of the operation, its plain configuration and its inputs' keys.

    Same idea as lineage-based reuse in ML systems: identical operation + identical inputs means
    an identical result, without hashing the data. ``config`` must be JSON-serializable.
    """
    h = hashlib.blake2b(digest_size=16)
    h.update(operation.encode("utf-8"))
    h.update(json.dumps(config or {}, sort_keys=True, default=str).encode("utf-8"))
    for key in input_keys:
        h.update(b"\x00" + key.encode("utf-8"))
    return h.hexdigest()


def state_key(key: str) -> str:
    """Key of the fitted state produced alongside the output ``key`` (kept separate from it)."""
    return lineage_key("state", None, [key])


# -------------------------------------------------------------------------------------- tasks

@dataclass(frozen=True)
class ScriptRun:
    """Run a whole pipeline script like ``cd <cwd> && python <original>``.

    ``script`` may be a rewritten copy of ``original``; ``env`` adds environment variables.
    """

    script: str
    original: str
    cwd: str
    env: dict = field(default_factory=dict)
    kind: Literal["script"] = "script"


@dataclass(frozen=True)
class CallableRun:
    """Call ``target`` (``"package.module:function"``) with keyword arguments.

    ``inputs`` maps parameter names to artifact keys that the runtime loads from the shared
    store; the function's return value is stored under ``outputs[0]`` (or a tuple across
    several outputs). The DAG planner uses this for sub-pipeline tasks.
    """

    target: str
    kwargs: dict = field(default_factory=dict)
    inputs: dict = field(default_factory=dict)
    outputs: tuple = ()
    cwd: str | None = None
    kind: Literal["callable"] = "callable"


@dataclass(frozen=True)
class TaskSpec:
    task_id: str
    run: ScriptRun | CallableRun
    dependencies: tuple[str, ...] = ()
    threads: ThreadProfile = ThreadProfile()
    expected_cache_reads: tuple[ArtifactRef, ...] = ()
    expected_cache_writes: tuple[ArtifactRef, ...] = ()
    expected_peak_bytes: int | None = None
    #: Ordering-only dependencies (step barriers) do not carry data, so a failed predecessor
    #: does not stop this task. DAG tasks that consume a predecessor's output set this to True.
    requires_success: bool = False
    #: Reporting: which pipeline / step this task belongs to (the DAG may split one pipeline).
    pipeline_id: str = ""
    group: str = ""
    #: Planner-provided score / result identity for validation (e.g. the script's score line).
    reports_score: bool = True
    meta: dict = field(default_factory=dict)

    def to_job(self) -> dict:
        """Plain-dict form sent to worker processes."""
        d = asdict(self)
        d["run"] = asdict(self.run)
        return d


class GraphError(ValueError):
    pass


@dataclass
class TaskGraph:
    tasks: dict[str, TaskSpec] = field(default_factory=dict)

    def add(self, task: TaskSpec) -> TaskSpec:
        if task.task_id in self.tasks:
            raise GraphError(f"duplicate task id {task.task_id!r}")
        self.tasks[task.task_id] = task
        return task

    def validate(self) -> None:
        for t in self.tasks.values():
            missing = [d for d in t.dependencies if d not in self.tasks]
            if missing:
                raise GraphError(f"{t.task_id} depends on unknown tasks {missing}")
        self.topological_order()  # raises on cycles

    def topological_order(self) -> list[str]:
        indeg = {tid: len(t.dependencies) for tid, t in self.tasks.items()}
        children = self.children()
        ready = [tid for tid, d in indeg.items() if d == 0]
        order = []
        while ready:
            tid = ready.pop(0)
            order.append(tid)
            for c in children[tid]:
                indeg[c] -= 1
                if indeg[c] == 0:
                    ready.append(c)
        if len(order) != len(self.tasks):
            raise GraphError("the task graph has a cycle")
        return order

    def children(self) -> dict[str, list[str]]:
        out: dict[str, list[str]] = {tid: [] for tid in self.tasks}
        for t in self.tasks.values():
            for d in t.dependencies:
                out[d].append(t.task_id)
        return out

    def critical_path(self) -> dict[str, float]:
        """Longest expected remaining time from each task to the end (single-thread weights)."""
        children = self.children()
        rank: dict[str, float] = {}
        for tid in reversed(self.topological_order()):
            rank[tid] = self.tasks[tid].threads.weight + max((rank[c] for c in children[tid]), default=0.0)
        return rank

    def consumer_counts(self) -> dict[str, int]:
        """How many tasks are expected to read each artifact (drives cache liveness)."""
        counts: dict[str, int] = {}
        for t in self.tasks.values():
            for ref in t.expected_cache_reads:
                counts[ref.key] = counts.get(ref.key, 0) + 1
        return counts


class Planner(Protocol):
    """Anything that turns a trajectory into a task graph. Implementations: InterimPlanner, DAG."""

    def plan(self) -> TaskGraph: ...
