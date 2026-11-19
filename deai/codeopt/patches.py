"""Runtime patches installed in a worker before a pipeline runs (no pipeline file is edited).

* **R1 intra-pipeline parallelism (thread budget):** ``fit`` of tree ensembles whose trees are
  built independently (RandomForest/ExtraTrees, classifier and regressor) runs with
  ``n_jobs = budget`` when the pipeline asked for a single job. ``n_jobs`` is restored right after
  ``fit``, so ``predict`` keeps the pipeline's own setting. Parallel *fit* gives bit-identical
  trees, while parallel *predict* changes the floating-point summation order (≈1e-15); keeping
  predict serial keeps scores identical.
* **R7 pandas → Polars readers (experimental):** ``pd.read_csv`` / ``pd.read_parquet`` are served
  by Polars and converted to pandas. Each distinct read is verified once against pandas (result
  must be identical); a mismatch disables Polars for that read permanently (marker file), so the
  rule can never change results, only cost a one-time double read.
"""

from __future__ import annotations

import collections
import functools
import time

STATS: collections.Counter = collections.Counter()


# --------------------------------------------------------------------------------------------
# R1
# --------------------------------------------------------------------------------------------

def install_thread_budget(threads: int) -> bool:
    """Patch ensemble ``fit`` to use ``threads`` jobs when the pipeline asked for one job."""
    if threads <= 1:
        return False
    from sklearn.ensemble import _forest

    base = _forest.BaseForest
    if getattr(base.fit, "_deai_budget", None) is not None:
        base.fit._deai_budget = threads
        return True
    original = base.fit

    @functools.wraps(original)
    def fit(self, *args, **kwargs):
        budget = fit._deai_budget
        requested = self.n_jobs
        if requested in (None, 1) and budget > 1:
            STATS["forest_fit.parallel"] += 1
            self.n_jobs = budget
            try:
                return original(self, *args, **kwargs)
            finally:
                self.n_jobs = requested  # predict keeps the pipeline's own (serial) setting
        return original(self, *args, **kwargs)

    fit._deai_budget = threads
    fit.__wrapped__ = original
    base.fit = fit
    return True


# --------------------------------------------------------------------------------------------
# R7
# --------------------------------------------------------------------------------------------

def install_polars_readers() -> bool:
    try:
        import polars  # noqa: F401
    except ImportError:
        return False
    import pandas as pd

    from deai.codeopt import helpers
    from deai.orchestration import cache

    def wrap(func, name, polars_impl):
        if getattr(func, "_deai_polars", False):
            return func

        @functools.wraps(func)
        def reader(path, *args, **kwargs):
            if args or cache.CONFIG.directory is None:
                return func(path, *args, **kwargs)
            key = cache.make_key("polars:" + name, path, kwargs)
            if key is None:
                return func(path, **kwargs)
            ok = cache.CONFIG.directory / f"{key}.polars_ok"
            bad = cache.CONFIG.directory / f"{key}.polars_bad"
            if bad.exists():
                STATS[f"{name}.pandas"] += 1
                return func(path, **kwargs)
            t0 = time.perf_counter()
            fast = polars_impl(path, **kwargs)
            t_polars = time.perf_counter() - t0
            if fast is None:
                bad.touch()
                return func(path, **kwargs)
            if ok.exists():
                STATS[f"{name}.polars"] += 1
                return fast
            t0 = time.perf_counter()
            reference = func(path, **kwargs)
            t_pandas = time.perf_counter() - t0
            same = cache.frames_identical(fast, reference)
            (ok if same else bad).write_text(f"polars {t_polars:.3f}s pandas {t_pandas:.3f}s\n", encoding="utf-8")
            STATS[f"{name}.verified_{'ok' if same else 'mismatch'}"] += 1
            return reference

        reader._deai_polars = True
        reader.__wrapped__ = func
        return reader

    pd.read_csv = wrap(pd.read_csv, "read_csv", helpers.polars_read_csv)
    pd.read_parquet = wrap(pd.read_parquet, "read_parquet", helpers.polars_read_parquet)
    return True
