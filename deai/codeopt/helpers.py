"""Runtime functions that rewritten pipelines call (``import deai.codeopt.helpers as _deai_opt``).

Every helper has the **same result** as the code it replaces (same values, dtypes, index, column
names) and falls back to the original pandas call whenever its fast path's preconditions do not
hold. The AST rules in :mod:`deai.codeopt.rules` only swap call sites; all semantic care lives
here, so it can be unit-tested in isolation.

Statistics about fast-path use are kept in :data:`STATS` and reported by the worker.
"""

from __future__ import annotations

import collections
import os

STATS: collections.Counter = collections.Counter()

# Below this many rows the vectorized map is not worth the factorize overhead.
MAP_FAST_MIN_ROWS = 10_000


def _pd():
    import pandas as pd  # imported lazily: helpers must not import pandas at rewrite time

    return pd


# --------------------------------------------------------------------------------------------
# R2: fused read + sample (parquet)
# --------------------------------------------------------------------------------------------

def _sample_positions(n_rows: int, n, frac, random_state):
    """Positions ``DataFrame.sample(n=, frac=, random_state=)`` would take (no weights/replace)."""
    from pandas.core import common, sample

    rs = common.random_state(random_state)
    size = sample.process_sampling_size(n, frac, False)
    if size is None:
        size = round(frac * n_rows)
    return sample.sample(n_rows, size, False, None, rs)


def sorted_sample_positions(n_rows, frac, random_state):
    import numpy as np

    rng = np.random.default_rng(random_state)
    return np.sort(rng.choice(n_rows, size=round(n_rows * frac), replace=False))


def read_parquet_sample(path, *args, sample=None, _fallback_reader=None, _ignore_index=False,
                        _sorted=False, **kwargs):
    """``pd.read_parquet(path, *args, **kwargs).sample(**sample)`` without converting unsampled rows.

    Reads the Arrow table, takes the sampled positions in Arrow and converts only those rows to
    pandas. Falls back to the original two calls when anything unusual is involved.
    """
    pd = _pd()
    sample = dict(sample or {})
    simple_sample = set(sample) <= {"n", "frac", "random_state"} and (
        sample.get("random_state") is None or isinstance(sample.get("random_state"), int))
    simple_read = not args and set(kwargs) <= {"columns", "engine"} and kwargs.get("engine", "pyarrow") in (
        "pyarrow", "auto")
    reader = _fallback_reader or pd.read_parquet
    fallback_sample = {**sample, "ignore_index": True} if _ignore_index else sample

    def select(frame):
        if _sorted:
            return frame.iloc[sorted_sample_positions(len(frame), **sample)].reset_index(drop=True)
        return frame.sample(**fallback_sample)

    if not (simple_sample and simple_read and isinstance(path, (str, os.PathLike))):
        STATS["read_parquet_sample.fallback"] += 1
        return select(reader(path, *args, **kwargs))

    from deai.orchestration import cache as read_cache

    def compute():
        return _fused_read_sample(path, kwargs, sample, reader, select, _ignore_index, _sorted)

    if _fallback_reader is not None:
        return compute()
    return read_cache.cached_call("read_parquet_sample", path, kwargs, compute, extra={"sample": sample, "ignore_index": _ignore_index, "sorted": _sorted})


def _fused_read_sample(path, kwargs, sample, reader, select, ignore_index, sorted_choice):
    pd = _pd()
    import pyarrow.parquet as pq

    try:
        table = pq.read_table(path, columns=kwargs.get("columns"))
        meta = (table.schema.pandas_metadata or {}).get("index_columns") or []
        if any(not isinstance(c, dict) or c.get("kind") != "range" for c in meta):
            raise ValueError("stored index")  # let pandas handle it
        if sorted_choice:
            positions = sorted_sample_positions(table.num_rows, **sample)
        else:
            positions = _sample_positions(table.num_rows, sample.get("n"), sample.get("frac"),
                                          sample.get("random_state"))
        result = _null_consistent(_take_chunked(table, positions, sorted_positions=sorted_choice).to_pandas(), table)
    except Exception:  # noqa: BLE001 - e.g. Arrow offset overflow on huge string columns
        STATS["read_parquet_sample.fallback"] += 1
        return select(reader(path, **kwargs))
    if ignore_index:
        result.index = pd.RangeIndex(len(result))
    elif meta:  # RangeIndex metadata: pandas would have used start/step labels
        rng = meta[0]
        result.index = pd.Index(rng["start"] + positions.astype("int64") * rng["step"], name=rng.get("name"))
    else:
        result.index = pd.Index(positions.astype("int64"))
    STATS["read_parquet_sample.fast"] += 1
    return result


def _take_chunked(table, positions, *, sorted_positions=False):
    """``table.take(positions)`` without concatenating the full table first.

    Arrow's take on a chunked table concatenates all chunks, which overflows 32-bit string offsets
    for columns above 2 GB. Taking from each record batch first only concatenates the sample.
    """
    import numpy as np
    import pyarrow as pa

    order = None if sorted_positions else np.argsort(positions, kind="stable")
    sorted_pos = positions if order is None else positions[order]
    pieces, start = [], 0
    for batch in table.to_batches():
        end = start + batch.num_rows
        lo, hi = np.searchsorted(sorted_pos, [start, end])
        if hi > lo:
            pieces.append(batch.take(pa.array(sorted_pos[lo:hi] - start)))
        start = end
    picked = pa.Table.from_batches(pieces, schema=table.schema) if pieces else table.slice(0, 0)
    if order is None:
        return picked
    inverse = np.empty_like(order)
    inverse[order] = np.arange(len(order))
    return picked.take(pa.array(inverse))


def _null_consistent(frame, full_table):
    """Apply pandas' null-dependent dtypes as if the *full* table had been converted.

    ``to_pandas`` turns an integer column into float64 (bool into object) only if that column has
    nulls. The sample may contain none even though the full column does.
    """
    import pyarrow.types as pat

    for name in full_table.column_names:
        col = full_table.column(name)
        if col.null_count == 0 or name not in frame.columns:
            continue
        if pat.is_integer(col.type) and frame[name].dtype.kind in "iu":
            frame[name] = frame[name].astype("float64")
        elif pat.is_boolean(col.type) and frame[name].dtype.kind == "b":
            frame[name] = frame[name].astype(object)
    return frame


# --------------------------------------------------------------------------------------------
# R4: dict map through factorize
# --------------------------------------------------------------------------------------------

def map_values(obj, mapping, *args, **kwargs):
    """``obj.map(mapping)``. Series + plain dict + many rows: factorize, map the uniques, gather.

    Identical to ``Series.map(dict)`` because every output value comes from mapping a unique key
    exactly as pandas would (including NaN keys, kept as their own unique).
    """
    pd = _pd()
    if (args or kwargs or type(mapping) is not dict or not isinstance(obj, pd.Series)
            or len(obj) < MAP_FAST_MIN_ROWS or isinstance(obj.dtype, pd.CategoricalDtype)):
        return obj.map(mapping, *args, **kwargs)
    codes, uniques = pd.factorize(obj, use_na_sentinel=False)
    if len(uniques) * 4 > len(obj):  # mostly unique keys: nothing to gain
        STATS["map.fallback"] += 1
        return obj.map(mapping)
    mapped = pd.Series(uniques).map(mapping)
    result = pd.Series(mapped.take(codes).to_numpy(), index=obj.index, name=obj.name, dtype=mapped.dtype)
    STATS["map.fast"] += 1
    return result


# --------------------------------------------------------------------------------------------
# R5: element-wise string methods once per distinct value
# --------------------------------------------------------------------------------------------

def str_method(obj, method, *args, **kwargs):
    """``getattr(obj.str, method)(*args, **kwargs)``, computed once per distinct value.

    Fast path only for a long object-dtype Series without missing values (None and NaN would be
    merged by factorize but give different outputs) and with mostly repeated values. Each output
    element is the method applied to an equal input string, so values, dtype, index and name are
    identical to pandas. Callable arguments (e.g. ``replace(repl=func)``) always use pandas, so a
    callable is invoked exactly as often as in the original.
    """
    pd = _pd()
    if (not isinstance(obj, pd.Series) or obj.dtype != object or len(obj) < MAP_FAST_MIN_ROWS
            or any(callable(a) for a in args) or any(callable(v) for v in kwargs.values())):
        return getattr(obj.str, method)(*args, **kwargs)
    codes, uniques = pd.factorize(obj)
    if len(uniques) * 4 > len(obj) or (codes < 0).any():
        STATS["str_method.fallback"] += 1
        return getattr(obj.str, method)(*args, **kwargs)
    small = getattr(pd.Series(uniques, dtype=object).str, method)(*args, **kwargs)
    if not isinstance(small, pd.Series):
        STATS["str_method.fallback"] += 1
        return getattr(obj.str, method)(*args, **kwargs)
    STATS["str_method.fast"] += 1
    return pd.Series(small.to_numpy()[codes], index=obj.index, name=obj.name, dtype=small.dtype)


# --------------------------------------------------------------------------------------------
# R7: pandas readers backed by Polars (experimental, validated)
# --------------------------------------------------------------------------------------------

_CSV_KW = {"usecols": "columns", "nrows": "n_rows", "sep": "separator", "delimiter": "separator"}


def polars_read_csv(path, **kwargs):
    """``pd.read_csv`` implemented with ``polars.read_csv(...).to_pandas()`` for simple calls.

    Returns ``None`` when the call uses options Polars cannot reproduce; the caller then uses pandas.
    """
    if not isinstance(path, (str, os.PathLike)) or set(kwargs) - set(_CSV_KW):
        return None
    import polars as pl

    opts = {_CSV_KW[k]: v for k, v in kwargs.items() if v is not None}
    if "columns" in opts and not all(isinstance(c, str) for c in opts["columns"]):
        return None
    try:
        frame = pl.read_csv(path, infer_schema_length=None, try_parse_dates=False, **opts)
    except Exception:  # noqa: BLE001 - any polars parse problem -> pandas
        return None
    return frame.to_pandas()


def polars_read_parquet(path, **kwargs):
    if not isinstance(path, (str, os.PathLike)) or set(kwargs) - {"columns", "engine"}:
        return None
    import polars as pl

    try:
        target = str(path)
        if os.path.isdir(target):
            target = os.path.join(target, "**", "*.parquet")
        frame = pl.read_parquet(target, columns=kwargs.get("columns"))
    except Exception:  # noqa: BLE001
        return None
    return frame.to_pandas()


def dag_read_sample(reader, name, path, read_kwargs, sample_kwargs):
    from deai.orchestration.dag import read_sample

    return read_sample(reader, name, path, read_kwargs, sample_kwargs)


def dag_region(reader, name, path, read_kwargs, operators, site, sample_helper=None, bbl_helper=None):
    from deai.orchestration.dag import run_region

    return run_region(reader, name, path, read_kwargs, operators, site, sample_helper, bbl_helper)
