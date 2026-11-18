"""Runtime instrumentation installed inside a pipeline process.

No pipeline file is edited. Instead, library entry points are wrapped as soon
as their module is imported (a post-import hook driven by ``__import__``):

* pandas / polars / numpy readers and writers  -> io_read / io_write
* sklearn / skrub transformer methods          -> preprocess
* splitter ``split`` iterations, cross_val_*   -> split
* estimator fit / predict* (sklearn, lgbm, xgb, catboost) -> train / predict
* sklearn.metrics functions                    -> evaluate
* selected pandas DataFrame/Series/GroupBy/str ops -> op-level statistics
  (they inherit the enclosing stage, default preprocess)

Times are *exclusive*: a nested frame pauses its parent, so ``fit`` called by
``cross_val_score`` counts as train and only the orchestration counts as split.
Script time that no frame claims is attributed to ``preprocess`` (residual).
Only the main thread is traced; worker threads (n_jobs) are covered by the
enclosing main-thread frame (wall) and show up as CPU time > wall time.
"""

from __future__ import annotations

import builtins
import functools
import hashlib
import inspect
import os
import re
import sys
import threading
import time
from collections import defaultdict

from . import stages as S

try:  # psutil is a project dependency, but keep the hooks usable without it
    import psutil
except ImportError:  # pragma: no cover
    psutil = None

_perf = time.perf_counter
_cpu = time.process_time

READERS_PANDAS = ("read_csv", "read_table", "read_fwf", "read_parquet", "read_feather",
                  "read_json", "read_excel", "read_pickle", "read_hdf", "read_orc",
                  "read_sql", "read_sql_query", "read_sql_table", "read_xml", "read_stata")
WRITERS_PANDAS = ("to_csv", "to_parquet", "to_feather", "to_json", "to_excel",
                  "to_pickle", "to_hdf")
READERS_POLARS = ("read_csv", "read_parquet", "read_ipc", "read_json", "read_ndjson",
                  "read_excel", "read_avro", "read_database")
READERS_NUMPY = ("load", "loadtxt", "genfromtxt", "fromfile")
WRITERS_NUMPY = ("save", "savez", "savez_compressed", "savetxt")

PANDAS_FUNCS = ("concat", "merge", "merge_asof", "to_datetime", "to_numeric", "get_dummies",
                "cut", "qcut", "pivot_table", "crosstab", "factorize", "melt", "unique")
FRAME_METHODS = ("apply", "map", "applymap", "agg", "aggregate", "transform", "merge", "join",
                 "groupby", "pivot_table", "pivot", "melt", "sort_values", "sort_index",
                 "drop_duplicates", "duplicated", "fillna", "dropna", "astype", "copy",
                 "replace", "value_counts", "isin", "rank", "sample", "query", "eval",
                 "describe", "explode", "interpolate", "corr", "nunique", "drop", "rename",
                 "reset_index", "set_index", "where", "mask", "rolling", "shift", "diff",
                 "cumsum", "clip")
GROUPBY_METHODS = ("agg", "aggregate", "apply", "transform", "filter", "mean", "sum", "count",
                   "size", "nunique", "first", "last", "max", "min", "std", "var", "median",
                   "cumcount", "cumsum", "rank", "shift", "quantile", "value_counts", "diff",
                   "ngroup")
STR_METHODS = ("split", "extract", "contains", "replace", "len", "get", "lower", "upper",
               "strip", "startswith", "endswith", "cat", "slice", "findall", "match")

EST_PREFIXES = ("sklearn.", "lightgbm", "xgboost", "catboost", "skrub", "imblearn")
TRAIN_METHODS = ("fit", "partial_fit")
PREDICT_METHODS = ("predict", "predict_proba", "predict_log_proba", "decision_function", "score")
TRANSFORM_METHODS = ("transform", "fit_transform", "inverse_transform")
CV_FUNCS = ("train_test_split", "cross_val_score", "cross_validate", "cross_val_predict")

AUTO_FIT = object()  # sentinel: fit stage depends on the estimator object
_ADDR_RE = re.compile(r" at 0x[0-9a-fA-F]+")
_WRAPPED = "__deai_wrapped__"


# --------------------------------------------------------------------------- tracer
class _Frame:
    __slots__ = ("stage", "op", "t0", "c0", "child_wall", "child_cpu", "snap", "outer_op")

    def __init__(self, stage, op, t0, c0, snap, outer_op):
        self.stage, self.op, self.t0, self.c0 = stage, op, t0, c0
        self.child_wall = self.child_cpu = 0.0
        self.snap, self.outer_op = snap, outer_op


class Tracer:
    """Collects exclusive time per stage and per operation for one script."""

    def __init__(self, fingerprint_data: bool = False, sys_metrics: bool = True):
        self.fingerprint_data = fingerprint_data
        self.main_ident = threading.get_ident()
        self.proc = psutil.Process() if (psutil and sys_metrics) else None
        self.active = False
        self.paused = 0
        self.reset()

    # -- lifecycle ---------------------------------------------------------
    def reset(self):
        self.stack: list[_Frame] = []
        self.stage_wall = defaultdict(float)
        self.stage_cpu = defaultdict(float)
        self.stage_calls = defaultdict(int)
        self.counters = defaultdict(lambda: defaultdict(float))
        self.ops: dict[tuple, list] = {}  # (stage, op) -> [calls, excl, incl, cpu_excl]
        self.op_depth = defaultdict(int)
        self.events: list[dict] = []
        self.overhead = 0.0  # measured profiler work (metadata, hashing, scanning)
        self.frames = 0
        self.top_incl_wall = 0.0
        self.top_incl_cpu = 0.0
        self.t_start = _perf()

    def _snapshot(self):
        """(rss, io counters) for explicit top-level frames; None if unavailable."""
        if self.proc is None:
            return None
        try:
            rss = self.proc.memory_info().rss
        except Exception:
            return None
        io = None
        try:
            c = self.proc.io_counters()  # not available on macOS
            io = (getattr(c, "read_chars", c.read_bytes), c.read_bytes,
                  getattr(c, "write_chars", c.write_bytes), c.read_count, c.write_count)
        except Exception:
            pass
        return rss, io

    # -- frames --------------------------------------------------------------
    def enter(self, stage, op, sys_snap=False):
        if stage is None:  # inherit the enclosing stage
            stage = self.stack[-1].stage if self.stack else S.PREPROCESS
        snap = self._snapshot() if (sys_snap and not self.stack) else None
        outer = self.op_depth[op] == 0
        self.op_depth[op] += 1
        frame = _Frame(stage, op, _perf(), _cpu(), snap, outer)
        self.stack.append(frame)
        self.frames += 1
        return frame

    def exit(self, frame):
        t1, c1 = _perf(), _cpu()
        # tolerate frames abandoned by exceptions/generators
        while self.stack and self.stack[-1] is not frame:
            self.stack.pop()
        if self.stack:
            self.stack.pop()
        self.op_depth[frame.op] -= 1
        incl, cincl = t1 - frame.t0, c1 - frame.c0
        excl, cexcl = incl - frame.child_wall, cincl - frame.child_cpu
        self.stage_wall[frame.stage] += excl
        self.stage_cpu[frame.stage] += cexcl
        self.stage_calls[frame.stage] += 1
        rec = self.ops.get((frame.stage, frame.op))
        if rec is None:
            rec = self.ops[(frame.stage, frame.op)] = [0, 0.0, 0.0, 0.0]
        rec[0] += 1
        rec[1] += excl
        rec[3] += cexcl
        if frame.outer_op:
            rec[2] += incl
        if self.stack:
            parent = self.stack[-1]
            parent.child_wall += incl
            parent.child_cpu += cincl
        else:
            self.top_incl_wall += incl
            self.top_incl_cpu += cincl
            if frame.snap is not None:
                self._record_snapshot_delta(frame.stage, frame.snap)
        return incl

    def _record_snapshot_delta(self, stage, before):
        t0 = _perf()
        after = self._snapshot()
        if after is not None:
            c = self.counters[stage]
            delta = after[0] - before[0]
            c["rss_delta_max_bytes"] = max(c["rss_delta_max_bytes"], delta)
            c["rss_peak_seen_bytes"] = max(c["rss_peak_seen_bytes"], after[0])
            if before[1] and after[1]:
                names = ("logical_read_bytes", "disk_read_bytes", "logical_write_bytes",
                         "read_syscalls", "write_syscalls")
                for name, b, a in zip(names, before[1], after[1]):
                    c[name] += max(0, a - b)
        self.overhead += _perf() - t0

    def now(self):
        return _perf() - self.t_start

    def import_so_far(self):
        return self.stage_wall.get(S.IMPORT, 0.0)

    # -- results -------------------------------------------------------------
    def finalize(self, script_wall: float, script_cpu: float) -> dict:
        # Residual script time (pandas/python code outside explicit frames) is
        # preprocessing. Measured profiler work is reported separately.
        residual = max(0.0, script_wall - self.top_incl_wall - self.overhead)
        residual_cpu = max(0.0, script_cpu - self.top_incl_cpu)
        stage_wall = dict(self.stage_wall)
        stage_cpu = dict(self.stage_cpu)
        stage_wall[S.PREPROCESS] = stage_wall.get(S.PREPROCESS, 0.0) + residual
        stage_cpu[S.PREPROCESS] = stage_cpu.get(S.PREPROCESS, 0.0) + residual_cpu
        explicit_pre = self.stage_wall.get(S.PREPROCESS, 0.0)
        ops = [
            {"stage": st, "op": op, "calls": r[0], "excl_s": r[1], "incl_s": r[2], "cpu_excl_s": r[3]}
            for (st, op), r in self.ops.items()
        ]
        ops.sort(key=lambda o: -o["excl_s"])
        counters = {st: dict(c) for st, c in self.counters.items()}
        counters.setdefault(S.PREPROCESS, {})["residual_s"] = residual
        counters[S.PREPROCESS]["explicit_ops_s"] = explicit_pre
        return {
            "stage_wall_s": stage_wall,
            "stage_cpu_s": stage_cpu,
            "stage_calls": dict(self.stage_calls),
            "counters": counters,
            "ops": ops,
            "events": self.events,
            "profiler_overhead_s": self.overhead,
            "frames": self.frames,
        }


TRACER: Tracer | None = None


# --------------------------------------------------------------------------- helpers
def _traceable() -> Tracer | None:
    t = TRACER
    if t is None or not t.active or t.paused or threading.get_ident() != t.main_ident:
        return None
    return t


def _path_of(args, kwargs):
    for key in ("filepath_or_buffer", "path", "path_or_buf", "source", "io", "file", "fname", "con"):
        if key in kwargs:
            return kwargs[key]
    return args[0] if args else None


_SIZE_CACHE: dict = {}


def _disk_info(path_obj):
    """(abs path, bytes on disk, mtime_ns) of a path-like; directories are summed."""
    if not isinstance(path_obj, (str, os.PathLike)):
        return None, None, None
    p = os.fspath(path_obj)
    if "://" in p:
        return p, None, None
    p = os.path.abspath(p)
    try:
        st = os.stat(p)
    except OSError:
        return p, None, None
    if not os.path.isdir(p):
        return p, st.st_size, st.st_mtime_ns
    key = (p, st.st_mtime_ns)
    if key not in _SIZE_CACHE:
        total = 0
        for root, _dirs, files in os.walk(p):
            for f in files:
                try:
                    total += os.path.getsize(os.path.join(root, f))
                except OSError:
                    pass
        _SIZE_CACHE[key] = total
    return p, _SIZE_CACHE[key], st.st_mtime_ns


def _short_repr(value, limit=200):
    try:
        text = repr(value)
    except Exception:
        text = f"<{type(value).__name__}>"
    text = _ADDR_RE.sub("", text)
    return text if len(text) <= limit else text[:limit] + f"...len{len(text)}"


def _digest(*parts) -> str:
    h = hashlib.blake2b(digest_size=10)
    for part in parts:
        h.update(part if isinstance(part, bytes) else str(part).encode("utf-8", "replace"))
        h.update(b"\x1f")
    return h.hexdigest()


def _hash_data(obj, h, depth=0):
    """Content hash of DataFrames/Series/arrays (for reuse detection)."""
    if depth > 3:
        h.update(b"<deep>")
        return
    if obj is None:
        h.update(b"None")
        return
    mod = type(obj).__module__ or ""
    try:
        if mod.startswith("pandas"):
            import pandas as pd

            if isinstance(obj, (pd.DataFrame, pd.Series)):
                h.update(_short_repr(getattr(obj, "columns", obj.name), 10_000).encode())
                h.update(str(list(obj.dtypes) if hasattr(obj, "columns") else obj.dtype).encode())
                h.update(pd.util.hash_pandas_object(obj, index=True).to_numpy().tobytes())
                return
        if mod.startswith("numpy"):
            import numpy as np

            if isinstance(obj, np.ndarray):
                h.update(f"{obj.shape}{obj.dtype}".encode())
                if obj.dtype == object:
                    import pandas as pd

                    h.update(pd.util.hash_array(obj.ravel()).tobytes())
                else:
                    h.update(np.ascontiguousarray(obj).view(np.uint8).tobytes())
                return
        if mod.startswith("scipy.sparse"):
            for part in ("data", "indices", "indptr"):
                _hash_data(getattr(obj, part, None), h, depth + 1)
            return
        if isinstance(obj, (list, tuple)) and len(obj) <= 64:
            for item in obj:
                _hash_data(item, h, depth + 1)
            return
    except Exception as exc:  # unhashable content: fall back to a shape signature
        h.update(f"<unhashable {type(obj).__name__} {exc.__class__.__name__}>".encode())
        h.update(str(getattr(obj, "shape", len(obj) if hasattr(obj, "__len__") else "")).encode())
        return
    h.update(_short_repr(obj, 500).encode())


def _data_key(*objs) -> str:
    h = hashlib.blake2b(digest_size=10)
    for obj in objs:
        _hash_data(obj, h)
        h.update(b"\x1e")
    return h.hexdigest()


def _shape(obj):
    shape = getattr(obj, "shape", None)
    if isinstance(shape, tuple):
        rows = shape[0] if len(shape) > 0 else None
        cols = shape[1] if len(shape) > 1 else 1
        return rows, cols
    try:
        return len(obj), None
    except Exception:
        return None, None


def _params_key(est) -> str:
    try:
        params = est.get_params(deep=False)
        items = sorted((k, _short_repr(v, 400)) for k, v in params.items())
    except Exception:
        items = []
    return f"{type(est).__module__}.{type(est).__qualname__}{items}"


# --------------------------------------------------------------------------- wrappers
def _mark(wrapper, func):
    setattr(wrapper, _WRAPPED, func)
    return wrapper


def _is_wrapped(func) -> bool:
    return getattr(func, _WRAPPED, None) is not None


def wrap_plain(func, stage, op, sys_snap=False):
    """Time a callable under ``stage`` (None = inherit enclosing stage)."""
    if _is_wrapped(func):
        return func

    @functools.wraps(func)
    def wrapper(*args, **kwargs):
        t = _traceable()
        if t is None:
            return func(*args, **kwargs)
        frame = t.enter(stage, op, sys_snap)
        try:
            return func(*args, **kwargs)
        finally:
            t.exit(frame)

    return _mark(wrapper, func)


def wrap_reader(func, op):
    if _is_wrapped(func):
        return func

    @functools.wraps(func)
    def wrapper(*args, **kwargs):
        t = _traceable()
        if t is None:
            return func(*args, **kwargs)
        nested_io = any(f.stage == S.IO_READ for f in t.stack)
        frame = t.enter(S.IO_READ, op, sys_snap=True)
        try:
            result = func(*args, **kwargs)
        finally:
            wall = t.exit(frame)
        if not nested_io:
            _after_read(t, op, args, kwargs, result, wall)
        return result

    return _mark(wrapper, func)


def _after_read(t, op, args, kwargs, result, wall):
    t0 = _perf()
    t.paused += 1
    try:
        path, size, mtime = _disk_info(_path_of(args, kwargs))
        rows, cols = _shape(result)
        mem = None
        try:
            mem = int(result.memory_usage(deep=False).sum())
        except Exception:
            mem = getattr(result, "nbytes", None)
        other = [_short_repr(a) for a in args[1:]]
        other += [f"{k}={_short_repr(v)}" for k, v in sorted(kwargs.items())
                  if k not in ("filepath_or_buffer", "path", "source")]
        key = _digest(op, path, size, mtime, *other)
        c = t.counters[S.IO_READ]
        c["files_read"] += 1
        c["bytes_on_disk"] += size or 0
        c["rows_read"] += rows or 0
        c["in_memory_bytes"] += mem or 0
        event = {"kind": "read", "op": op, "key": key, "t_end": t.now(), "import_s": t.import_so_far(), "wall_s": wall,
                 "path": os.path.basename(path) if isinstance(path, str) else None,
                 "bytes_on_disk": size, "rows": rows, "cols": cols, "in_memory_bytes": mem}
        if t.fingerprint_data:
            event["data_key"] = _data_key(result)
        t.events.append(event)
    except Exception:
        pass
    finally:
        t.paused -= 1
        t.overhead += _perf() - t0


def wrap_writer(func, op):
    if _is_wrapped(func):
        return func

    @functools.wraps(func)
    def wrapper(*args, **kwargs):
        t = _traceable()
        if t is None:
            return func(*args, **kwargs)
        frame = t.enter(S.IO_WRITE, op, sys_snap=True)
        try:
            return func(*args, **kwargs)
        finally:
            t.exit(frame)
            t0 = _perf()
            try:
                c = t.counters[S.IO_WRITE]
                c["files_written"] += 1
                target = kwargs.get("path_or_buf", kwargs.get("path", args[1] if len(args) > 1 else None))
                _p, size, _m = _disk_info(target)
                c["bytes_written_on_disk"] += size or 0
            except Exception:
                pass
            t.overhead += _perf() - t0

    return _mark(wrapper, func)


def wrap_estimator_method(func, stage, op, kind):
    """fit/predict/transform of an estimator class (``self`` is args[0])."""
    if _is_wrapped(func):
        return func

    @functools.wraps(func)
    def wrapper(*args, **kwargs):
        t = _traceable()
        if t is None:
            return func(*args, **kwargs)
        top = not t.stack
        st = stage
        if args and type(args[0]).__name__.startswith("_"):
            st = None  # private helper object: inherit the enclosing stage
        elif st is AUTO_FIT:  # decided per object: inherited fit() of BaseForest etc.
            st = S.TRAIN if _is_predictor(type(args[0])) else S.PREPROCESS
        frame = t.enter(st, op, sys_snap=top)
        try:
            return func(*args, **kwargs)
        finally:
            wall = t.exit(frame)
            if len(args) > 1 and frame.outer_op and frame.stage in (S.TRAIN, S.PREDICT, S.PREPROCESS) \
                    and st is not None:
                _after_estimator(t, frame.stage, op, kind, args, kwargs, wall)

    return _mark(wrapper, func)


def _after_estimator(t, stage, op, kind, args, kwargs, wall):
    t0 = _perf()
    t.paused += 1
    try:
        est, X = args[0], args[1]
        y = args[2] if len(args) > 2 else kwargs.get("y")
        rows, cols = _shape(X)
        c = t.counters[stage]
        c[f"{kind}_calls"] += 1
        c[f"{kind}_rows"] += rows or 0
        if cols:
            c[f"{kind}_max_features"] = max(c[f"{kind}_max_features"], cols)
        if kind in ("fit", "fit_transform"):
            event = {"kind": kind, "op": op, "t_end": t.now(), "import_s": t.import_so_far(), "wall_s": wall,
                     "rows": rows, "cols": cols, "params": _short_repr(_params_key(est), 300)}
            if t.fingerprint_data:
                event["key"] = _digest(_params_key(est), _data_key(X, y))
            t.events.append(event)
    except Exception:
        pass
    finally:
        t.paused -= 1
        t.overhead += _perf() - t0


_split_depth = 0


class _TimedSplit:
    """Iterator wrapper: each ``next`` of a CV splitter is split time."""

    def __init__(self, gen, op):
        self.gen, self.op = gen, op

    def __iter__(self):
        return self

    def __next__(self):
        t = _traceable()
        if t is None:
            return next(self.gen)
        frame = t.enter(S.SPLIT, self.op)
        try:
            return next(self.gen)
        finally:
            t.exit(frame)


def wrap_split(func, op):
    if _is_wrapped(func):
        return func

    @functools.wraps(func)
    def wrapper(*args, **kwargs):
        global _split_depth
        t = _traceable()
        nested = _split_depth > 0 or bool(t and t.stack and t.stack[-1].stage == S.SPLIT)
        _split_depth += 1
        try:
            gen = func(*args, **kwargs)
        finally:
            _split_depth -= 1
        # base-class split() chained from a subclass (eagerly or inside the
        # outer splitter's timed iteration) must not be counted twice
        if t is None or nested:
            return gen
        t0 = _perf()
        t.paused += 1
        try:
            X = args[1] if len(args) > 1 else kwargs.get("X")
            rows, cols = _shape(X)
            splitter = args[0]
            c = t.counters[S.SPLIT]
            c["splits_created"] += 1
            c["n_folds"] += int(getattr(splitter, "n_splits", 0) or 0)
            event = {"kind": "split", "op": op, "t_end": t.now(), "import_s": t.import_so_far(), "wall_s": 0.0,
                     "rows": rows, "cols": cols, "params": _short_repr(_params_key(splitter), 300)}
            if t.fingerprint_data:
                y = args[2] if len(args) > 2 else kwargs.get("y")
                event["key"] = _digest(_params_key(splitter), _data_key(X, y))
            t.events.append(event)
        except Exception:
            pass
        finally:
            t.paused -= 1
            t.overhead += _perf() - t0
        return _TimedSplit(gen, op)

    return _mark(wrapper, func)


# --------------------------------------------------------------------------- patching
def _set(owner, name, new):
    try:
        setattr(owner, name, new)
    except (AttributeError, TypeError):
        pass


def _patch_funcs(module, names, factory):
    for name in names:
        func = getattr(module, name, None)
        if callable(func) and not _is_wrapped(func):
            _set(module, name, factory(func, name))


def _patch_methods(cls, names, factory):
    for name in names:
        func = cls.__dict__.get(name)
        if inspect.isfunction(func) and not _is_wrapped(func):
            _set(cls, name, factory(func, name))


def _patch_pandas(pd):
    _patch_funcs(pd, READERS_PANDAS, lambda f, n: wrap_reader(f, f"pandas.{n}"))
    _patch_funcs(pd, PANDAS_FUNCS, lambda f, n: wrap_plain(f, None, f"pandas.{n}"))
    from pandas.core import generic

    for cls in (generic.NDFrame, pd.DataFrame, pd.Series):
        _patch_methods(cls, WRITERS_PANDAS, lambda f, n: wrap_writer(f, f"pandas.{n}"))
        _patch_methods(cls, FRAME_METHODS,
                       lambda f, n, c=cls.__name__: wrap_plain(f, None, f"pandas.{c}.{n}"))
    try:
        from pandas.core.groupby import generic as gb_generic, groupby as gb

        for cls in (gb.GroupBy, gb_generic.DataFrameGroupBy, gb_generic.SeriesGroupBy):
            _patch_methods(cls, GROUPBY_METHODS,
                           lambda f, n: wrap_plain(f, None, f"pandas.groupby.{n}"))
    except Exception:
        pass
    try:
        from pandas.core.strings.accessor import StringMethods

        _patch_methods(StringMethods, STR_METHODS, lambda f, n: wrap_plain(f, None, f"pandas.str.{n}"))
    except Exception:
        pass


def _patch_polars(pl):
    _patch_funcs(pl, READERS_POLARS, lambda f, n: wrap_reader(f, f"polars.{n}"))
    _patch_methods(pl.DataFrame, ("write_csv", "write_parquet"),
                   lambda f, n: wrap_writer(f, f"polars.{n}"))


def _patch_numpy(np):
    _patch_funcs(np, READERS_NUMPY, lambda f, n: wrap_reader(f, f"numpy.{n}"))
    _patch_funcs(np, WRITERS_NUMPY, lambda f, n: wrap_writer(f, f"numpy.{n}"))


def _is_predictor(cls) -> bool:
    return any(hasattr(cls, m) for m in ("predict", "predict_proba", "decision_function"))


def _lib(modname: str) -> str:
    return modname.split(".", 1)[0]


def _patch_estimator_module(module):
    modname = module.__name__
    if modname == "sklearn.metrics":
        names = [n for n in getattr(module, "__all__", []) if not n[0].isupper()]
        _patch_funcs(module, names, lambda f, n: wrap_plain(f, S.EVALUATE, f"sklearn.metrics.{n}")
                     if inspect.isfunction(f) else f)
    if modname == "sklearn.model_selection":
        _patch_funcs(module, CV_FUNCS, lambda f, n: wrap_plain(f, S.SPLIT, f"sklearn.{n}", sys_snap=True))
    if modname in ("lightgbm", "xgboost"):
        _patch_funcs(module, ("train", "cv"), lambda f, n: wrap_plain(f, S.TRAIN, f"{modname}.{n}", True))
    for obj in list(vars(module).values()):
        if not inspect.isclass(obj) or obj.__module__ != modname:
            continue
        lib = _lib(modname)
        if "split" in obj.__dict__ and modname.startswith("sklearn.model_selection"):
            _patch_methods(obj, ("split",), lambda f, n, c=obj.__name__: wrap_split(f, f"{lib}:{c}.split"))
        # private helpers (e.g. HistGradientBoosting's _BinMapper) inherit the enclosing stage
        private = obj.__name__.startswith("_")
        fit_stage = None if private else AUTO_FIT
        transform_stage = None if private else S.PREPROCESS
        predict_stage = None if private else S.PREDICT
        _patch_methods(obj, TRAIN_METHODS, lambda f, n, c=obj.__name__, st=fit_stage:
                       wrap_estimator_method(f, st, f"{lib}:{c}.{n}", "fit"))
        _patch_methods(obj, PREDICT_METHODS, lambda f, n, c=obj.__name__, st=predict_stage:
                       wrap_estimator_method(f, st, f"{lib}:{c}.{n}", "predict"))
        _patch_methods(obj, TRANSFORM_METHODS, lambda f, n, c=obj.__name__, st=transform_stage:
                       wrap_estimator_method(f, st, f"{lib}:{c}.{n}",
                                             "fit_transform" if n == "fit_transform" else "transform"))


_SEEN: set = set()


def scan_modules():
    """Patch newly imported modules we know how to instrument."""
    for name in [n for n in list(sys.modules) if n not in _SEEN]:
        _SEEN.add(name)
        module = sys.modules.get(name)
        if module is None:
            continue
        try:
            if name == "pandas":
                _patch_pandas(module)
            elif name == "polars":
                _patch_polars(module)
            elif name == "numpy":
                _patch_numpy(module)
            elif name.startswith(EST_PREFIXES) or name in ("lightgbm", "xgboost", "catboost", "skrub"):
                _patch_estimator_module(module)
        except Exception:
            pass  # instrumentation must never break a pipeline


_ORIG_IMPORT = builtins.__import__
_import_depth = 0
_known_modules = 0


def _already_loaded(name, globals, fromlist, level) -> bool:
    """True for imports that only look up sys.modules (e.g. lazy imports inside
    pandas functions called per row): they cost ~1us and must not be charged
    to the import stage."""
    if level:
        package = (globals or {}).get("__package__")
        if not package:
            return False
        base = package.rsplit(".", level - 1)[0] if level > 1 else package
        name = f"{base}.{name}" if name else base
    module = sys.modules.get(name)
    if module is None:
        return False
    spec = getattr(module, "__spec__", None)
    if getattr(spec, "_initializing", False):
        return False
    if fromlist and hasattr(module, "__path__"):
        return all(hasattr(module, item) or item == "*" for item in fromlist)
    return True


def _traced_import(name, globals=None, locals=None, fromlist=(), level=0):
    global _import_depth, _known_modules
    t = _traceable()
    if t is None or _import_depth or _already_loaded(name, globals, fromlist, level):
        return _ORIG_IMPORT(name, globals, locals, fromlist, level)
    _import_depth += 1
    frame = t.enter(S.IMPORT, "import")
    try:
        module = _ORIG_IMPORT(name, globals, locals, fromlist, level)
    finally:
        _import_depth -= 1
        t.exit(frame)
    if len(sys.modules) != _known_modules:  # post-import hook (timed as overhead)
        t0 = _perf()
        t.paused += 1
        try:
            scan_modules()
        finally:
            t.paused -= 1
            _known_modules = len(sys.modules)
            t.overhead += _perf() - t0
    return module


def install(fingerprint_data: bool = False, sys_metrics: bool = True) -> Tracer:
    """Create the global tracer, hook ``__import__`` and patch loaded modules."""
    global TRACER, _known_modules
    TRACER = Tracer(fingerprint_data=fingerprint_data, sys_metrics=sys_metrics)
    builtins.__import__ = _traced_import
    scan_modules()
    _known_modules = len(sys.modules)
    return TRACER


def calibrate_frame_cost(n: int = 5000) -> float:
    """Seconds of profiler overhead per traced frame (enter+exit)."""
    t = Tracer(sys_metrics=False)
    start = _perf()
    for _ in range(n):
        t.exit(t.enter(S.PREPROCESS, "calibration"))
    return (_perf() - start) / n
