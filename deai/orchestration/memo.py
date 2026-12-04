"""Memoize deterministic ``fit`` / ``fit_transform`` calls across tasks (intermediate-result reuse).

At the script level the runtime cannot see the data flow, so it intercepts expensive library calls:
an estimator whose class, parameters, library versions and input data are identical to an earlier
call produces an identical fitted state, so the state is loaded instead of refitted.

* **Key:** class + parameters (thread/verbosity settings excluded, nested estimators by their own
  parameters) + library versions + a fingerprint of every argument (``pd.util.hash_pandas_object``
  for frames, raw bytes for arrays). A planner that knows the lineage of the inputs (the DAG) can
  supply the key directly and skip data hashing.
* **Determinism guard:** calls whose ``random_state`` is ``None`` or a ``RandomState`` object are
  never memoized (they depend on global or mutable random state). Unknown argument types are not
  fingerprinted, so such calls are not memoized either.
* **No shared mutable state:** a hit unpickles a fresh copy into the caller's estimator.
* **Single-flight:** concurrent tasks fitting the same key wait for the first one.
* **Admission:** only fits that took at least ``min_seconds`` are stored.
"""

from __future__ import annotations

import collections
import functools
import hashlib
import os
import pickle
import time
from pathlib import Path

from .flight import SingleFlight

STATS: collections.Counter = collections.Counter()
EXCLUDED_PARAMS = {"n_jobs", "nthread", "num_threads", "thread_count", "verbose", "verbosity", "silent",
                   "memory", "logging_level", "train_dir", "allow_writing_files"}


class Uncacheable(Exception):
    pass


class _Config:
    directory: Path | None = None
    min_seconds = 0.5
    max_bytes = 2 * 1024**3


CONFIG = _Config()


def configure(directory, min_seconds: float = 0.5) -> None:
    CONFIG.directory = Path(directory)
    CONFIG.directory.mkdir(parents=True, exist_ok=True)
    CONFIG.min_seconds = float(min_seconds)


# ---------------------------------------------------------------------------------- hashing
def _update(h, obj, depth=0) -> None:
    import numpy as np
    import pandas as pd

    if depth > 6:
        raise Uncacheable("nesting too deep")
    if obj is None or isinstance(obj, (bool, int, float, str, bytes)):
        h.update(repr((type(obj).__name__, obj)).encode())
    elif isinstance(obj, pd.DataFrame):
        h.update(b"df" + repr((list(map(str, obj.columns)), [str(d) for d in obj.dtypes], obj.shape)).encode())
        h.update(pd.util.hash_pandas_object(obj, index=True).to_numpy().tobytes())
    elif isinstance(obj, (pd.Series, pd.Index)):
        h.update(b"s" + repr((str(obj.dtype), len(obj), getattr(obj, "name", None))).encode())
        h.update(pd.util.hash_pandas_object(obj, index=isinstance(obj, pd.Series)).to_numpy().tobytes())
    elif isinstance(obj, np.ndarray):
        if obj.dtype == object:
            _update(h, pd.Series(obj.ravel()), depth + 1)
            h.update(repr(obj.shape).encode())
        else:
            h.update(b"nd" + repr((str(obj.dtype), obj.shape)).encode())
            h.update(np.ascontiguousarray(obj).tobytes())
    elif hasattr(obj, "tocsr") and hasattr(obj, "indptr"):  # scipy sparse
        h.update(b"sp" + repr((obj.shape, str(obj.dtype))).encode())
        for part in (obj.data, obj.indices, obj.indptr):
            h.update(np.ascontiguousarray(part).tobytes())
    elif isinstance(obj, (list, tuple)):
        h.update(f"seq{len(obj)}".encode())
        for item in obj:
            _update(h, item, depth + 1)
    elif isinstance(obj, dict):
        h.update(f"map{len(obj)}".encode())
        for k in sorted(obj, key=repr):
            _update(h, k, depth + 1)
            _update(h, obj[k], depth + 1)
    elif hasattr(obj, "get_params"):  # nested estimator: identity = class + params
        _update(h, _params_identity(obj), depth + 1)
    else:
        raise Uncacheable(f"cannot fingerprint {type(obj).__name__}")


def _thread_dependent(module: str, params: dict) -> bool:
    """CatBoost always, XGBoost with row/column subsampling: trees change with the thread count."""
    root = module.split(".")[0]
    if root == "catboost":
        return True
    if root == "xgboost":
        return any(params.get(k) is not None and float(params[k]) < 1.0
                   for k in ("subsample", "colsample_bytree", "colsample_bylevel", "colsample_bynode"))
    return False


def _params_identity(est) -> tuple:
    params = est.get_params(deep=False)
    rs = params.get("random_state", 0)
    if "random_state" in params and (rs is None or not isinstance(rs, (int,))):
        raise Uncacheable("random_state is not a fixed integer")
    cls = type(est)
    excluded = EXCLUDED_PARAMS
    if _thread_dependent(cls.__module__, params):  # the thread count is part of the result
        excluded = EXCLUDED_PARAMS - {"n_jobs", "nthread", "num_threads", "thread_count"}
    items = tuple(sorted((k, v) for k, v in params.items() if k not in excluded))
    return (f"{cls.__module__}.{cls.__qualname__}", items)


def _versions(est) -> str:
    import importlib

    root = type(est).__module__.split(".")[0]
    mods = {root, "sklearn", "numpy", "pandas"}
    out = []
    for m in sorted(mods):
        try:
            out.append(f"{m}={importlib.import_module(m).__version__}")
        except Exception:  # noqa: BLE001
            pass
    return ",".join(out)


def memo_key(est, method: str, args, kwargs) -> str:
    h = hashlib.blake2b(digest_size=20)
    h.update(method.encode())
    h.update(_versions(est).encode())
    _update(h, _params_identity(est))
    _update(h, list(args))
    _update(h, {k: v for k, v in kwargs.items()})
    return h.hexdigest()


# ---------------------------------------------------------------------------------- storage
def _entry(key):
    return CONFIG.directory / f"{key}.pkl"


def _load(key):
    try:
        with open(_entry(key), "rb") as fh:
            return pickle.load(fh)
    except (OSError, EOFError, pickle.UnpicklingError):
        return None


def _store(key, payload) -> bool:
    data = pickle.dumps(payload, protocol=pickle.HIGHEST_PROTOCOL)
    if len(data) > CONFIG.max_bytes:
        return False
    tmp = _entry(key).with_suffix(f".tmp{os.getpid()}")
    tmp.write_bytes(data)
    os.replace(tmp, _entry(key))
    return True


def _memoized(original, method):
    @functools.wraps(original)
    def wrapper(self, *args, **kwargs):
        if CONFIG.directory is None:
            return original(self, *args, **kwargs)
        try:
            key = memo_key(self, method, args, kwargs)
        except Uncacheable:
            STATS["uncacheable"] += 1
            return original(self, *args, **kwargs)
        skip = CONFIG.directory / f"{key}.skip"
        flight = SingleFlight(CONFIG.directory / f"{key}.lock", lambda: _entry(key).exists() or skip.exists())
        with flight as producer:
            if producer:
                t0 = time.perf_counter()
                result = original(self, *args, **kwargs)
                elapsed = time.perf_counter() - t0
                stored = False
                if elapsed >= CONFIG.min_seconds:
                    state = self.__dict__
                    output = None if method == "fit" else result
                    try:
                        stored = _store(key, {"state": state, "output": output, "fit_s": elapsed})
                    except Exception:  # noqa: BLE001 - unpicklable state: just don't memoize
                        stored = False
                if not stored:
                    skip.touch()
                STATS["fits_stored" if stored else "fits_not_stored"] += 1
                return result
        payload = _load(key) if _entry(key).exists() else None
        if payload is None:  # producer decided not to store, or the entry vanished
            return original(self, *args, **kwargs)
        self.__dict__.update(payload["state"])
        STATS["hits"] += 1
        STATS["saved_s_x1000"] += int(payload.get("fit_s", 0) * 1000)
        return self if method == "fit" else payload["output"]

    wrapper._deai_memo = True
    wrapper.__wrapped__ = original
    return wrapper


#: (module, class, method) of expensive, deterministic-given-seed estimators worth memoizing.
TARGETS = (
    ("sklearn.ensemble._forest", "BaseForest", "fit"),
    ("sklearn.ensemble._hist_gradient_boosting.gradient_boosting", "BaseHistGradientBoosting", "fit"),
    ("lightgbm.sklearn", "LGBMModel", "fit"),
    ("xgboost.sklearn", "XGBModel", "fit"),
    ("catboost.core", "CatBoost", "_fit"),
    ("skrub._table_vectorizer", "TableVectorizer", "fit_transform"),
)


def install(directory, min_seconds: float = 0.5) -> list[str]:
    import importlib

    configure(directory, min_seconds)
    installed = []
    for module, cls_name, method in TARGETS:
        try:
            cls = getattr(importlib.import_module(module), cls_name)
            current = getattr(cls, method)
        except (ImportError, AttributeError):
            continue
        if not getattr(current, "_deai_memo", False):
            # memo outermost: the thread-budget wrapper only runs on a miss
            setattr(cls, method, _memoized(current, "fit" if method in ("fit", "_fit") else method))
        installed.append(f"{cls_name}.{method}")
    return installed
