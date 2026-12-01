"""Thread budget: weighted water-filling across running tasks, with dynamic borrowing.

Allocation minimizes the projected makespan of the running set, ``min max_i T_i(w_i)`` subject to
``sum(w_i) <= total`` and each task's ``[min_threads, max_threads]``: every task starts at its
minimum, then each spare thread goes to the task that is currently projected to finish last, as
long as that thread still shortens it. Threads that help nobody stay unassigned (a pure-pandas
script never receives cores it cannot use).

The grants live in a shared-memory array (one slot per worker process). Workers read their slot
whenever a patched heavy call starts (``fit``, ``train``, CV helpers), so a running task picks up
threads freed by tasks that finished early ("borrowing"); a call that is already running keeps
the threads it started with. Only libraries whose results do not depend on the thread count are
steered by the grant (see :mod:`deai.codeopt.patches`); BLAS keeps its default thread count.
"""

from __future__ import annotations

import multiprocessing as mp
from dataclasses import dataclass

from deai.common.tasks import ThreadProfile


def water_fill(profiles: dict[str, ThreadProfile], total: int) -> dict[str, int]:
    """Threads per task minimizing the slowest projected task time."""
    if not profiles:
        return {}
    grant = {tid: max(1, p.min_threads) for tid, p in profiles.items()}
    spare = total - sum(grant.values())
    while spare > 0:
        best_tid, best_time = None, -1.0
        for tid, p in profiles.items():
            w = grant[tid]
            if w >= p.max_threads:
                continue
            now = p.time(w)
            if p.time(w + 1) >= now - 1e-12:  # one more thread would not help this task
                continue
            if now > best_time:
                best_tid, best_time = tid, now
        if best_tid is None:
            break
        grant[best_tid] += 1
        spare -= 1
    return grant


def makespan(profiles: dict[str, ThreadProfile], grant: dict[str, int]) -> float:
    return max((p.time(grant[t]) for t, p in profiles.items()), default=0.0)


@dataclass
class _Running:
    slot: int
    profile: ThreadProfile


class ThreadBudgetManager:
    """Parent-side owner of the thread budget.

    ``acquire(task_id, profile, slot)`` admits a task (False if even its minimum does not fit),
    ``release(task_id)`` returns its threads, and every change re-runs the water-filling and
    publishes new grants to the shared array that worker slot ``i`` reads as ``grants[i]``.
    ``try_expand`` is implicit: a running task's grant grows whenever threads are freed.
    """

    def __init__(self, total_threads: int, slots: int, ctx=None, dynamic: bool = True):
        self.total = max(1, int(total_threads))
        ctx = ctx or mp.get_context("spawn")
        self.grants = ctx.Array("i", max(1, slots), lock=False)
        self.dynamic = dynamic
        self.running: dict[str, _Running] = {}
        self.history: list[tuple[float, dict]] = []

    # -- admission ------------------------------------------------------------------------
    def can_admit(self, profile: ThreadProfile) -> bool:
        used = sum(max(1, r.profile.min_threads) for r in self.running.values())
        return used + max(1, profile.min_threads) <= self.total

    def acquire(self, task_id: str, profile: ThreadProfile, slot: int, now: float = 0.0) -> int:
        if not self.can_admit(profile) and self.running:
            raise RuntimeError(f"no threads left for {task_id}")
        self.running[task_id] = _Running(slot, profile)
        self._rebalance(now, force=True)
        return self.grants[slot]

    def release(self, task_id: str, now: float = 0.0) -> None:
        r = self.running.pop(task_id, None)
        if r is not None:
            self.grants[r.slot] = 0
            self._rebalance(now, force=self.dynamic)

    def grant_of(self, task_id: str) -> int:
        r = self.running.get(task_id)
        return self.grants[r.slot] if r else 0

    def assigned(self) -> int:
        return sum(self.grants[r.slot] for r in self.running.values())

    # -- allocation -----------------------------------------------------------------------
    def _rebalance(self, now: float, force: bool) -> None:
        if not force:
            return
        alloc = water_fill({tid: r.profile for tid, r in self.running.items()}, self.total)
        for tid, r in self.running.items():
            self.grants[r.slot] = alloc[tid]
        self.history.append((now, dict(alloc)))
