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
    """Fixed budget (older entry point): same as :func:`install_budget_enforcement` with a constant."""
    if threads <= 1:
        return False
    return bool(install_budget_enforcement(lambda: threads))


# --------------------------------------------------------------------------------------------
# Live thread budget: every heavy call reads the worker's current grant when it starts.
# Only calls whose results do not depend on the thread count are steered
# (tests/codeopt/test_thread_invariance.py; any remaining difference is caught by the rollback):
#   * RandomForest/ExtraTrees fit (trees are independent): n_jobs 1/None -> grant, -1 -> grant,
#     k -> min(k, grant)
#   * HistGradientBoosting: OpenMP limited to the grant (per-feature histograms)
#   * LightGBM: only a single-threaded call (num_threads/n_jobs=1, or default with
#     OMP_NUM_THREADS=1) is raised to the grant, together with force_col_wise=True and
#     deterministic=True. Column-wise histograms are built per feature in row order, so they are
#     the same at any thread count; the default row-wise mode merges per-thread partial histograms
#     and changed a tps_dec score (0.8733 -> 0.8785 at 12 threads). Multi-threaded calls and calls
#     with force_row_wise are left exactly as written (their result already depends on the count).
#   * XGBoost, CatBoost: never (per-thread histogram reduction / sampling RNG; trees change)
#   * BLAS (OpenBLAS/MKL): never (results change in the last bits with the thread count)
# --------------------------------------------------------------------------------------------

_LGB_THREAD_KEYS = ("num_threads", "num_thread", "nthread", "nthreads", "n_jobs")


def _capped(requested, grant: int) -> int:
    """Threads to use for a call whose pipeline asked for ``requested`` (-1/None = all cores)."""
    if requested is None or requested == 0:
        return grant
    requested = int(requested)
    if requested < 0:  # joblib convention: -1 = all cores, -2 = all but one, ...
        return grant
    return min(requested, grant)


def _swap_attr(obj, name, value):
    old = getattr(obj, name)
    setattr(obj, name, value)
    return old


def install_budget_enforcement(get_grant) -> list[str]:
    """Install grant-aware wrappers for every library that is importable; return their names."""
    installed = []
    for name, installer in (("sklearn_forest", _forest), ("sklearn_hgb", _hgb), ("sklearn_cv", _cv),
                            ("lightgbm", _lightgbm)):
        try:
            if installer(get_grant):
                installed.append(name)
        except (ImportError, AttributeError):  # library absent, or an internal API changed
            continue
    return installed


# Installing eagerly would import sklearn, LightGBM and XGBoost in every fresh worker: 5-7 s per
# pipeline, even if the pipeline never uses them. The lazy variant waits for the library's import.
def install_budget_enforcement_lazy(get_grant) -> list[str]:
    """Like :func:`install_budget_enforcement`, but each wrapper is installed right after its
    library is first imported (inside the import statement, so even ``from lightgbm import train``
    binds the wrapped function). Returns the wrappers that were installable immediately."""
    import builtins
    import sys

    pending = {name: (trigger, installer) for name, trigger, installer in _lazy_targets()}
    installed = []

    def try_install():
        for name in [n for n, (trigger, _) in pending.items() if trigger in sys.modules]:
            _trigger, installer = pending[name]
            try:
                if installer(get_grant):
                    installed.append(name)
                del pending[name]
            except (ImportError, AttributeError):  # e.g. partially initialized package: retry later
                continue

    try_install()
    if not pending:
        return installed
    original_import = builtins.__import__
    state = {"depth": 0}

    def hooked_import(name, globals=None, locals=None, fromlist=(), level=0):
        state["depth"] += 1
        try:
            module = original_import(name, globals, locals, fromlist, level)
        finally:
            state["depth"] -= 1
        # only after the outermost import statement: the library is fully initialized by then
        if pending and state["depth"] == 0:
            state["depth"] += 1  # imports done by the installers do not re-enter
            try:
                try_install()
            finally:
                state["depth"] -= 1
            if not pending:
                builtins.__import__ = original_import  # everything installed: drop the hook
        return module

    builtins.__import__ = hooked_import
    return installed


def _lazy_targets():
    """(name, module whose import makes the installer applicable, installer)."""
    return (("sklearn_forest", "sklearn.ensemble._forest", _forest),
            ("sklearn_hgb", "sklearn.ensemble._hist_gradient_boosting.gradient_boosting", _hgb),
            ("sklearn_cv", "sklearn.model_selection._validation", _cv),
            ("lightgbm", "lightgbm.engine", _lightgbm))


def _wrap_once(owner, attr, make):
    current = getattr(owner, attr)
    if getattr(current, "_deai_budget_wrapper", False):
        current._deai_get_grant = make.get_grant  # re-install: just update the grant source
        return False
    wrapper = make(current)
    wrapper._deai_budget_wrapper = True
    wrapper.__wrapped__ = current
    setattr(owner, attr, wrapper)
    return True


class _Maker:
    def __init__(self, get_grant, body):
        self.get_grant, self.body = get_grant, body

    def __call__(self, original):
        maker = self

        @functools.wraps(original)
        def wrapper(*args, **kwargs):
            get = getattr(wrapper, "_deai_get_grant", maker.get_grant)
            grant = max(1, int(get() or 1))
            return maker.body(original, grant, args, kwargs)

        wrapper._deai_get_grant = self.get_grant
        return wrapper


def _forest(get_grant) -> bool:
    from sklearn.ensemble import _forest as forest

    def body(original, grant, args, kwargs):
        self = args[0]
        requested = self.n_jobs
        threads = grant if requested in (None, 1) else _capped(requested, grant)  # 1 -> budget (R1)
        if threads == requested:
            return original(*args, **kwargs)
        STATS["forest_fit.threads"] += 1
        self.n_jobs = threads
        try:
            return original(*args, **kwargs)
        finally:
            self.n_jobs = requested  # predict keeps the pipeline's own setting

    return _wrap_once(forest.BaseForest, "fit", _Maker(get_grant, body))


def _hgb(get_grant) -> bool:
    from sklearn.ensemble._hist_gradient_boosting import gradient_boosting as hgb
    from threadpoolctl import threadpool_limits

    def body(original, grant, args, kwargs):
        STATS["hgb_fit.threads"] += 1
        with threadpool_limits(limits=grant, user_api="openmp"):
            return original(*args, **kwargs)

    return _wrap_once(hgb.BaseHistGradientBoosting, "fit", _Maker(get_grant, body))


def _cv(get_grant) -> bool:
    from sklearn.model_selection import _search, _validation

    def func_body(original, grant, args, kwargs):
        if kwargs.get("n_jobs") not in (None, 1):
            kwargs["n_jobs"] = _capped(kwargs["n_jobs"], grant)
            STATS["cv.capped"] += 1
        return original(*args, **kwargs)

    def search_body(original, grant, args, kwargs):
        self = args[0]
        if self.n_jobs in (None, 1):
            return original(*args, **kwargs)
        old = _swap_attr(self, "n_jobs", _capped(self.n_jobs, grant))
        STATS["search.capped"] += 1
        try:
            return original(*args, **kwargs)
        finally:
            self.n_jobs = old

    a = _wrap_once(_validation, "cross_validate", _Maker(get_grant, func_body))
    b = _wrap_once(_search.BaseSearchCV, "fit", _Maker(get_grant, search_body))
    return a or b


def _params_with_threads(params, keys, target_key, grant):
    """Thread setting for a train() call: the pipeline's request capped to the grant."""
    params = dict(params or {})
    requested = next((params[k] for k in keys if k in params), None)
    for k in keys:
        params.pop(k, None)
    params[target_key] = _capped(requested, grant)
    return params


def _lgb_single_threaded(params) -> bool:
    """True if this LightGBM call would run on one thread as written."""
    import os

    requested = next((params[k] for k in _LGB_THREAD_KEYS if k in params), None)
    if requested is None or int(requested) == 0:  # LightGBM default: OpenMP's thread count
        return os.environ.get("OMP_NUM_THREADS", "").strip() == "1"
    return int(requested) == 1


def _lgb_raised(params, grant):
    """Single-threaded call -> grant threads with column-wise histograms (same trees), else None."""
    params = dict(params or {})
    if grant <= 1 or not _lgb_single_threaded(params) or params.get("force_row_wise"):
        return None
    for k in _LGB_THREAD_KEYS:
        params.pop(k, None)
    params.update(num_threads=grant, force_col_wise=True, deterministic=True)
    return params


def _lightgbm(get_grant) -> bool:
    import lightgbm
    from lightgbm import engine, sklearn as lgb_sklearn

    def body(original, grant, args, kwargs):
        raised = _lgb_raised(args[0] if args else kwargs.get("params"), grant)
        if raised is None:
            STATS["lightgbm_train.untouched"] += 1
            return original(*args, **kwargs)
        if args:
            args = (raised,) + tuple(args[1:])
        else:
            kwargs["params"] = raised
        STATS["lightgbm_train.threads"] += 1
        return original(*args, **kwargs)

    maker = _Maker(get_grant, body)
    changed = _wrap_once(engine, "train", maker)
    lightgbm.train = engine.train
    lgb_sklearn.train = engine.train  # the sklearn API calls train() through its own import
    return changed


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
