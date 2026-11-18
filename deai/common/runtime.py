"""Cross-platform runtime helpers for executing pipelines.

Salvaged from the old ``fast_trajectory_runner.py`` and made side-effect free:
nothing here runs at import time.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

THREAD_ENV_VARS = (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",  # macOS Accelerate
    "NUMEXPR_NUM_THREADS",
)

# Environment variables that change pipeline workloads; recorded in reports.
WORKLOAD_ENV_PREFIXES = ("NYC_", "TAXI_", "HOUSE_", "SPACESHIP_", "DEAI_")


def thread_env(threads: int | None) -> dict[str, str]:
    """Environment overrides that cap native thread pools (OpenMP/BLAS).

    Must be applied *before* numpy/sklearn are imported, so pass the result as
    the ``env`` of a child process (or set it before the first import).
    Returns an empty dict when ``threads`` is None (leave defaults alone).
    """
    if threads is None:
        return {}
    return {name: str(int(threads)) for name in THREAD_ENV_VARS}


def clamp_threads(threads: int) -> None:
    """Cap thread pools in the current process.

    Sets the env vars (effective for libraries not imported yet) and uses
    threadpoolctl for already-loaded BLAS/OpenMP runtimes. Pipeline-level
    ``n_jobs`` arguments are not affected.
    """
    os.environ.update(thread_env(threads))
    try:
        from threadpoolctl import threadpool_limits
    except ImportError:  # pragma: no cover - threadpoolctl ships with sklearn
        return
    threadpool_limits(limits=int(threads))


def prepare_pipeline_env(trajectory_folder: str | Path) -> None:
    """Make a process behave like ``cd <folder> && python pipeline.py``.

    Pipelines read ``./input`` relative to their folder and some do
    ``from settings import ...``. Worker processes started with the *spawn*
    method (Windows, macOS) do not inherit the parent's cwd/sys.path changes,
    so call this in every worker initializer.
    """
    folder = str(Path(trajectory_folder).resolve())
    os.chdir(folder)
    if folder not in sys.path:
        sys.path.insert(0, folder)


def workload_env() -> dict[str, str]:
    """Workload-relevant environment variables currently set."""
    keys = [k for k in os.environ if k.startswith(WORKLOAD_ENV_PREFIXES)] + list(THREAD_ENV_VARS)
    return {k: os.environ[k] for k in sorted(set(keys)) if k in os.environ}
