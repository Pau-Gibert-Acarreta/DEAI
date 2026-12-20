"""Executor: runs any :class:`deai.common.tasks.TaskGraph` on persistent worker processes.

The executor is planner-agnostic: the interim planner's step barriers and a future DAG planner's
fine-grained data dependencies are both just ``TaskSpec.dependencies``.

* **Dispatch:** a task becomes ready when all its dependencies have finished. Ready tasks are
  started longest-remaining-path first (critical path over ``ThreadProfile.weight``), which is
  LPT scheduling inside a step and critical-path scheduling in a DAG.
* **Admission:** a task starts only if a worker is free, the thread budget can cover its
  ``min_threads`` and the available RAM covers its expected peak (otherwise it waits; with nothing
  running it always starts, so the run degrades to sequential and never stalls).
* **Threads:** :class:`deai.orchestration.budget.ThreadBudgetManager` re-runs the water-filling on
  every start and finish and publishes the grants to the workers (dynamic borrowing).
* **Failures:** ordering-only dependencies (step barriers) do not block successors; a task with
  ``requires_success`` is skipped if a predecessor failed. A dying worker fails only its task.
* **Liveness:** artifacts produced for other tasks are deleted after their last expected consumer.
"""

from __future__ import annotations

import multiprocessing as mp
import time
from dataclasses import dataclass, field
from multiprocessing.connection import wait

try:
    import psutil
except ImportError:  # pragma: no cover
    psutil = None

from deai.common.tasks import TaskGraph, TaskSpec

from .budget import ThreadBudgetManager
from .worker import worker_main

GB = 1024**3


class _Worker:
    def __init__(self, ctx, config, slot, grants):
        self.slot = slot
        self.conn, child = ctx.Pipe()
        self.proc = ctx.Process(target=worker_main, args=(child, config, grants, slot), daemon=True)
        self.proc.start()
        child.close()
        self.ready = False
        self.task: TaskSpec | None = None
        self.started = 0.0
        self.peak = 0
        self.ps = psutil.Process(self.proc.pid) if psutil else None

    def rss_tree(self) -> int:
        if self.ps is None:
            return 0
        unavailable = (psutil.NoSuchProcess, psutil.AccessDenied, PermissionError)
        try:
            rss = self.ps.memory_info().rss
        except unavailable:
            return 0
        try:
            children = self.ps.children(recursive=True)
        except unavailable:
            return rss
        for child in children:
            try:
                rss += child.memory_info().rss
            except unavailable:
                continue
        return rss

    def stop(self):
        try:
            if self.proc.is_alive():
                self.conn.send(None)
                self.proc.join(5)
        except (OSError, EOFError, BrokenPipeError):
            pass
        if self.proc.is_alive():
            self.proc.kill()


@dataclass
class ExecutionReport:
    results: list[dict] = field(default_factory=list)
    timeline: list[dict] = field(default_factory=list)
    setup: list[dict] = field(default_factory=list)
    peak_rss_bytes: int = 0
    makespan_s: float = 0.0
    thread_utilization: float | None = None
    worker_idle_fraction: float | None = None


class Executor:
    def __init__(self, graph: TaskGraph, worker_config: dict, total_threads: int, max_workers: int,
                 log_dir, memory_reserve_bytes: int = GB, dynamic_threads: bool = True,
                 sample_interval: float = 0.2, artifact_store=None):
        graph.validate()
        self.graph = graph
        self.ctx = mp.get_context("spawn")
        self.config = worker_config
        self.max_workers = max(1, int(max_workers))
        self.budget = ThreadBudgetManager(total_threads, self.max_workers, self.ctx, dynamic=dynamic_threads)
        self.log_dir = log_dir
        self.reserve = memory_reserve_bytes
        self.interval = sample_interval
        self.store = artifact_store
        self.workers: list[_Worker] = []
        self.setup_failures = 0
        self.max_seen_peak = 0
        self.t0 = 0.0

    # ------------------------------------------------------------------ workers
    def _ensure_workers(self, wanted: int):
        alive = []
        for w in self.workers:
            if w.proc.is_alive() or w.task is not None:
                alive.append(w)
            elif not w.ready:
                self.setup_failures += 1
                if self.setup_failures > 3 * self.max_workers:
                    raise RuntimeError(f"workers keep dying during setup (exit code {w.proc.exitcode})")
        self.workers = alive
        used = {w.slot for w in self.workers}
        for slot in range(self.max_workers):
            if len(self.workers) >= wanted:
                break
            if slot not in used:
                self.workers.append(_Worker(self.ctx, self.config, slot, self.budget.grants))

    def _close(self):
        for w in self.workers:
            w.stop()
        self.workers = []

    # ------------------------------------------------------------------ memory guard
    def _expected_peak(self, task: TaskSpec) -> int:
        return task.expected_peak_bytes or self.max_seen_peak or 0

    def _memory_allows(self, task: TaskSpec) -> bool:
        running = [w for w in self.workers if w.task]
        if not running or psutil is None:
            return True
        need = self._expected_peak(task)
        if need == 0:  # nothing known yet: learn from the first task before going parallel
            return False
        growth = sum(max(0, self._expected_peak(w.task) - w.rss_tree()) for w in running)
        return psutil.virtual_memory().available - growth - self.reserve >= need

    # ------------------------------------------------------------------ main loop
    def run(self, on_result=None) -> ExecutionReport:
        report = ExecutionReport()
        tasks = self.graph.tasks
        rank = self.graph.critical_path()
        consumers = self.graph.consumer_counts()
        status: dict[str, str] = {}
        pending = set(tasks)
        self.t0 = time.perf_counter()
        try:
            while pending or any(w.task for w in self.workers):
                # skip tasks whose required predecessors failed
                for tid in sorted(pending):
                    t = tasks[tid]
                    if t.requires_success and any(status.get(d) not in (None, "ok") for d in t.dependencies
                                                  if d in status):
                        pending.discard(tid)
                        status[tid] = "skipped"
                        res = {"task_id": tid, "pipeline_id": t.pipeline_id or tid, "status": "skipped",
                               "error": "a required predecessor failed", "score": None, "wall_s": 0.0,
                               "group": t.group}
                        report.results.append(res)
                        if on_result:
                            on_result(res)
                ready = sorted((tid for tid in pending if all(d in status for d in tasks[tid].dependencies)),
                               key=lambda tid: -rank[tid])
                self._ensure_workers(min(self.max_workers, max(1, len(ready) + sum(1 for w in self.workers if w.task))))
                for tid in ready:
                    task = tasks[tid]
                    idle = next((w for w in self.workers if w.task is None and w.ready and w.proc.is_alive()), None)
                    if idle is None:
                        break
                    if not self.budget.can_admit(task.threads) and any(w.task for w in self.workers):
                        break
                    if not self._memory_allows(task):
                        break
                    now = time.perf_counter() - self.t0
                    self.budget.acquire(tid, task.threads, idle.slot, now)
                    job = task.to_job()
                    job["log"] = str(self.log_dir / f"{tid}.log")
                    idle.task, idle.started, idle.peak = task, time.perf_counter(), 0
                    idle.conn.send(job)
                    pending.discard(tid)
                ready_conns = wait([w.conn for w in self.workers] + [w.proc.sentinel for w in self.workers],
                                   timeout=self.interval)
                total = 0
                for w in self.workers:
                    rss = w.rss_tree()
                    total += rss
                    if w.task:
                        w.peak = max(w.peak, rss)
                report.peak_rss_bytes = max(report.peak_rss_bytes, total)
                for w in list(self.workers):
                    if w.conn in ready_conns or w.proc.sentinel in ready_conns:
                        res = self._handle(w, report)
                        if res is None:
                            continue
                        status[res["task_id"]] = res["status"]
                        self._release_artifacts(tasks[res["task_id"]], consumers)
                        if on_result:
                            on_result(res)
        finally:
            self._close()
        report.makespan_s = time.perf_counter() - self.t0
        report.thread_utilization = self._thread_utilization(report.makespan_s)
        report.worker_idle_fraction = _idle_fraction(report.timeline, self.max_workers)
        return report

    def _handle(self, w: _Worker, report: ExecutionReport):
        try:
            msg = w.conn.recv() if w.conn.poll() else None
        except (EOFError, OSError):
            msg = None
        if msg and msg.get("ready"):
            w.ready = True
            report.setup.append(msg)
            return None
        if msg is None and w.proc.is_alive():
            return None
        task = w.task
        if task is None:
            return None
        end = time.perf_counter()
        if msg is None:  # the worker died while running the task (e.g. killed by the OS)
            msg = {"task_id": task.task_id, "pipeline_id": task.pipeline_id or task.task_id, "status": "crashed",
                   "error": f"worker exited with code {w.proc.exitcode}", "score": None,
                   "wall_s": end - w.started, "cpu_s": None, "counters": {}, "recycle": True}
        grant = self.budget.grant_of(task.task_id)
        self.budget.release(task.task_id, end - self.t0)
        msg.update({"group": task.group, "worker": w.slot, "start_s": w.started - self.t0, "end_s": end - self.t0,
                    "peak_rss_bytes": w.peak, "threads_at_end": grant, "log": str(self.log_dir / f"{task.task_id}.log")})
        self.max_seen_peak = max(self.max_seen_peak, w.peak)
        report.timeline.append({k: msg[k] for k in ("task_id", "group", "worker", "start_s", "end_s")})
        report.results.append(msg)
        w.task = None
        if msg.get("recycle"):
            w.stop()
            self.workers.remove(w)
        return msg

    def _release_artifacts(self, task: TaskSpec, consumers: dict):
        if self.store is None:
            return
        for ref in task.expected_cache_reads:
            if ref.kind == "file" or ref.key not in consumers:
                continue
            consumers[ref.key] -= 1
            if consumers[ref.key] <= 0:
                self.store.delete(ref.key)

    def _thread_utilization(self, makespan: float) -> float | None:
        hist = self.budget.history
        if not hist or makespan <= 0:
            return None
        area = 0.0
        for (t, alloc), nxt in zip(hist, hist[1:] + [(makespan, {})]):
            area += sum(alloc.values()) * max(0.0, nxt[0] - t)
        return area / (self.budget.total * makespan)


def _idle_fraction(timeline: list[dict], workers: int) -> float | None:
    if not timeline:
        return None
    start = min(t["start_s"] for t in timeline)
    end = max(t["end_s"] for t in timeline)
    busy = sum(t["end_s"] - t["start_s"] for t in timeline)
    span = (end - start) * workers
    return max(0.0, 1 - busy / span) if span > 0 else None
