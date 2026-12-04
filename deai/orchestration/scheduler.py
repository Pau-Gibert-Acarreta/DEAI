"""Inter-pipeline parallelism: run a trajectory's steps in order, pipelines of a step concurrently.

* **Barriers:** steps run in ascending order with a barrier between them, and pipelines inside a
  step run concurrently (the manifests allow "any order or concurrent").
* **Workers × threads:** ``workers`` processes run at most ``workers`` pipelines at a time. Each
  pipeline gets ``threads`` cores for its internal parallelism (native thread caps and the R1
  forest budget). The analyzer picks ``workers × threads ≤ cores``, the trade-off between inter-
  and intra-pipeline parallelism.
* **Memory guard (no OOM):** a pipeline only starts if the available RAM covers its expected peak
  (from the baseline profile, otherwise the largest peak seen so far in this run) plus a reserve.
  If nothing else is running it always starts, so the run degrades to sequential and never stalls.
* **Order inside a step:** longest expected pipeline first (LPT) when estimates exist.
* A worker that dies (e.g. killed by the OS) only fails its own pipeline; a new worker replaces it.
"""

from __future__ import annotations

import multiprocessing as mp
import os
import time
from dataclasses import dataclass, field
from multiprocessing.connection import wait
from pathlib import Path

try:
    import psutil
except ImportError:  # pragma: no cover
    psutil = None

from .worker import worker_main

GB = 1024**3


@dataclass
class Job:
    pipeline_id: str
    step: int
    script: str
    original: str
    log: str
    expected_wall_s: float | None = None
    expected_peak_bytes: int | None = None
    env: dict = field(default_factory=dict)


class _Worker:
    def __init__(self, ctx, config, index):
        self.index = index
        self.conn, child = ctx.Pipe()
        self.proc = ctx.Process(target=worker_main, args=(child, config), daemon=True)
        self.proc.start()
        child.close()
        self.ready = False
        self.setup = None
        self.job: Job | None = None
        self.started = 0.0
        self.peak = 0
        self.ps = psutil.Process(self.proc.pid) if psutil else None

    def rss_tree(self) -> int:
        if self.ps is None:
            return 0
        try:
            rss = self.ps.memory_info().rss
        except (psutil.NoSuchProcess, psutil.AccessDenied, PermissionError):
            return 0
        try:
            children = self.ps.children(recursive=True)
        except (psutil.NoSuchProcess, psutil.AccessDenied, PermissionError):
            return rss
        for child in children:
            try:
                rss += child.memory_info().rss
            except (psutil.NoSuchProcess, psutil.AccessDenied, PermissionError):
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


class Scheduler:
    def __init__(self, worker_config: dict, workers: int, memory_reserve_bytes: int = 1 * GB,
                 sample_interval: float = 0.2, log=print):
        self.ctx = mp.get_context("spawn")
        self.config = worker_config
        self.n = max(1, int(workers))
        self.reserve = memory_reserve_bytes
        self.interval = sample_interval
        self.log = log
        self.workers: list[_Worker] = []
        self.timeline: list[dict] = []
        self.setup_infos: list[dict] = []
        self.max_seen_peak = 0
        self.setup_failures = 0
        self.t0 = time.perf_counter()
        self.peak_total_rss = 0

    # ---------------------------------------------------------------- workers
    def _spawn(self, index) -> _Worker:
        w = _Worker(self.ctx, self.config, index)
        self.workers.append(w)
        return w

    def _ensure_workers(self):
        alive = []
        for w in self.workers:
            if w.proc.is_alive() or w.job is not None:
                alive.append(w)
            elif not w.ready:  # died during setup (bad pre-import, ...)
                self.setup_failures += 1
                if self.setup_failures > 3 * self.n:
                    raise RuntimeError(f"workers keep dying during setup (exit code {w.proc.exitcode})")
        self.workers = alive
        used = {w.index for w in self.workers}
        for i in range(self.n):
            if i not in used:
                self._spawn(i)

    def close(self):
        for w in self.workers:
            w.stop()
        self.workers = []

    # ---------------------------------------------------------------- memory guard
    def _expected_peak(self, job: Job) -> int:
        return job.expected_peak_bytes or self.max_seen_peak or 0

    def _memory_allows(self, job: Job, running: int) -> bool:
        if running == 0 or psutil is None:
            return True
        need = self._expected_peak(job)
        if need == 0:  # nothing known yet: learn from the first pipeline before going parallel
            return False
        busy_growth = sum(max(0, self._expected_peak(w.job) - w.rss_tree()) for w in self.workers if w.job)
        return psutil.virtual_memory().available - busy_growth - self.reserve >= need

    # ---------------------------------------------------------------- main loop
    def run_steps(self, steps: list[list[Job]], on_result=None) -> list[dict]:
        results = []
        try:
            for jobs in steps:
                results += self._run_step(jobs, on_result)
        finally:
            self.close()
        return results

    def _run_step(self, jobs: list[Job], on_result) -> list[dict]:
        queue = sorted(jobs, key=lambda j: -(j.expected_wall_s or 0)) if all(
            j.expected_wall_s for j in jobs) else list(jobs)
        done: list[dict] = []
        self._ensure_workers()
        while queue or any(w.job for w in self.workers):
            running = sum(1 for w in self.workers if w.job)
            for w in self.workers:
                if not queue:
                    break
                if w.job is None and w.ready and w.proc.is_alive() and self._memory_allows(queue[0], running):
                    job = queue.pop(0)
                    w.job, w.started, w.peak = job, time.perf_counter(), 0
                    w.conn.send(job.__dict__)
                    running += 1
            ready = wait([w.conn for w in self.workers] + [w.proc.sentinel for w in self.workers],
                         timeout=self.interval)
            total = 0
            for w in self.workers:
                if w.job:
                    w.peak = max(w.peak, w.rss_tree())
                total += w.rss_tree()
            self.peak_total_rss = max(self.peak_total_rss, total)
            for w in list(self.workers):
                if w.conn in ready or w.proc.sentinel in ready:
                    self._handle(w, done, on_result)
            self._ensure_workers()
        return done

    def _handle(self, w: _Worker, done: list, on_result):
        try:
            msg = w.conn.recv() if w.conn.poll() else None
        except (EOFError, OSError):
            msg = None
        if msg and msg.get("ready"):
            w.ready, w.setup = True, msg
            self.setup_infos.append(msg)
            return
        if msg is None and w.proc.is_alive():
            return
        job = w.job
        if job is None:
            return
        end = time.perf_counter()
        if msg is None:  # worker died while running the job
            msg = {"pipeline_id": job.pipeline_id, "status": "crashed",
                   "error": f"worker exited with code {w.proc.exitcode}", "score": None,
                   "wall_s": end - w.started, "cpu_s": None, "counters": {}, "recycle": True}
        msg.update({"step": job.step, "worker": w.index, "start_s": w.started - self.t0,
                    "end_s": end - self.t0, "peak_rss_bytes": w.peak, "log": job.log})
        self.max_seen_peak = max(self.max_seen_peak, w.peak)
        self.timeline.append({k: msg[k] for k in ("pipeline_id", "step", "worker", "start_s", "end_s")})
        w.job = None
        done.append(msg)
        if on_result:
            on_result(msg)
        if msg.get("recycle"):
            w.stop()
            self.workers.remove(w)


def idle_fraction(timeline: list[dict], workers: int) -> float | None:
    """1 − busy / (workers × makespan) over the whole run (barrier waits count as idle)."""
    if not timeline:
        return None
    start = min(t["start_s"] for t in timeline)
    end = max(t["end_s"] for t in timeline)
    busy = sum(t["end_s"] - t["start_s"] for t in timeline)
    span = (end - start) * workers
    return max(0.0, 1 - busy / span) if span > 0 else None


def available_memory() -> int:
    return psutil.virtual_memory().available if psutil else 8 * GB


def cpu_count() -> int:
    return os.cpu_count() or 1


__all__ = ["Job", "Scheduler", "idle_fraction", "available_memory", "cpu_count", "Path"]
