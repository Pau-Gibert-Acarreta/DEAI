"""Cross-process single-flight: the first process to need a value computes it, the rest wait.

Workers are separate processes, so the "Future + lock per key" pattern is built on lock files:
``os.open(O_CREAT | O_EXCL)`` succeeds for exactly one process. Waiters poll until the producer
publishes the value (``ready()`` becomes true) or gives up (lock removed without a value), then
compute it themselves. A lock whose owner process died is broken after the owner is gone.
"""

from __future__ import annotations

import os
import time
from pathlib import Path

try:
    import psutil
except ImportError:  # pragma: no cover
    psutil = None


class SingleFlight:
    """``with SingleFlight(lock_path, ready) as producer:`` → True: compute and publish; False: ready."""

    def __init__(self, lock_path: Path, ready, timeout: float = 3600.0, poll: float = 0.05):
        self.lock_path, self.ready, self.timeout, self.poll = Path(lock_path), ready, timeout, poll
        self.owner = False
        self.waited_s = 0.0

    def __enter__(self) -> bool:
        t0 = time.perf_counter()
        while True:
            if self.ready():
                self.waited_s = time.perf_counter() - t0
                return False
            try:
                fd = os.open(self.lock_path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o644)
                os.write(fd, str(os.getpid()).encode())
                os.close(fd)
                self.owner = True
                if self.ready():  # published between our check and the lock: nothing to do
                    self._unlock()
                    self.waited_s = time.perf_counter() - t0
                    return False
                return True
            except FileExistsError:
                if self._stale():
                    self._unlock(force=True)
                    continue
                if time.perf_counter() - t0 > self.timeout:  # never block forever: compute ourselves
                    return True
                time.sleep(self.poll)

    def __exit__(self, *exc) -> None:
        if self.owner:
            self._unlock()

    def _stale(self) -> bool:
        try:
            pid = int(self.lock_path.read_text(encoding="utf-8") or 0)
        except (OSError, ValueError):
            return False  # being written right now
        if not pid or psutil is None:
            return False
        return not psutil.pid_exists(pid)

    def _unlock(self, force: bool = False) -> None:
        """Remove the lock file (``force``: break a lock whose owner process has died)."""
        try:
            self.lock_path.unlink()
        except OSError:
            pass
        if not force:
            self.owner = False
