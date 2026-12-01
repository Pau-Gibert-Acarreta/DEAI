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
# Only libraries verified to give identical results at any thread count are steered (forests,
# LightGBM, XGBoost, CatBoost, HistGradientBoosting, joblib CV helpers). BLAS is left alone:
# OpenBLAS/MKL results change in the last bits with the thread count.
# --------------------------------------------------------------------------------------------

_LGB_THREAD_KEYS = ("num_threads", "num_thread", "nthread", "nthreads", "n_jobs")
_XGB_THREAD_KEYS = ("nthread", "n_jobs")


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
                            ("lightgbm", _lightgbm), ("xgboost", _xgboost), ("catboost", _catboost)):
        try:
            if installer(get_grant):
                installed.append(name)
        except (ImportError, AttributeError):  # library absent, or an internal API changed
            continue
    return installed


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
    params = dict(params or {})
    requested = next((params[k] for k in keys if k in params), None)
    for k in keys:
        params.pop(k, None)
    params[target_key] = _capped(requested, grant)
    return params


def _lightgbm(get_grant) -> bool:
    import lightgbm
    from lightgbm import engine, sklearn as lgb_sklearn

    def body(original, grant, args, kwargs):
        if args:
            args = (_params_with_threads(args[0], _LGB_THREAD_KEYS, "num_threads", grant),) + tuple(args[1:])
        else:
            kwargs["params"] = _params_with_threads(kwargs.get("params"), _LGB_THREAD_KEYS, "num_threads", grant)
        STATS["lightgbm_train.threads"] += 1
        return original(*args, **kwargs)

    maker = _Maker(get_grant, body)
    changed = _wrap_once(engine, "train", maker)
    lightgbm.train = engine.train
    lgb_sklearn.train = engine.train  # the sklearn API calls train() through its own import
    return changed


def _xgboost(get_grant) -> bool:
    import xgboost
    from xgboost import sklearn as xgb_sklearn, training

    def body(original, grant, args, kwargs):
        if args:
            args = (_params_with_threads(args[0], _XGB_THREAD_KEYS, "nthread", grant),) + tuple(args[1:])
        else:
            kwargs["params"] = _params_with_threads(kwargs.get("params"), _XGB_THREAD_KEYS, "nthread", grant)
        STATS["xgboost_train.threads"] += 1
        return original(*args, **kwargs)

    changed = _wrap_once(training, "train", _Maker(get_grant, body))
    xgboost.train = training.train
    xgb_sklearn.train = training.train
    return changed


def _catboost(get_grant) -> bool:
    from catboost import core

    def body(original, grant, args, kwargs):
        self = args[0]
        params = self._init_params
        had, old = "thread_count" in params, params.get("thread_count")
        params["thread_count"] = _capped(old, grant)
        STATS["catboost_fit.threads"] += 1
        try:
            return original(*args, **kwargs)
        finally:
            if had:
                params["thread_count"] = old
            else:
                params.pop("thread_count", None)

    return _wrap_once(core.CatBoost, "_fit", _Maker(get_grant, body))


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
