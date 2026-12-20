"""Demand-driven graph of reusable pandas reads and deterministic samples."""

from __future__ import annotations

import functools
import hashlib
import json
import time
from contextlib import contextmanager
from pathlib import Path

from . import cache

# A worker runs one pipeline at a time. Only metadata survives each node evaluation.
NODES: dict[str, dict] = {}
POLICY: dict[str, dict] = {}
REUSE = True
PARQUET_PUSHDOWN = False
COUNTERS = ("hits", "computations", "stores", "fused", "elided", "pruned", "sample_index_fusions", "parquet_pushdowns", "single_flight_hits", "fuse_bbl_filter", "fuse_date_filter", "cow_filter", "compute_s", "load_s")


def begin_pipeline(policy):
    NODES.clear()
    POLICY.clear()
    POLICY.update(policy)
    return NODES
READ_OPTIONS = {
    "read_csv": {"usecols", "nrows", "sep", "delimiter", "encoding", "parse_dates", "low_memory"},
    "read_parquet": {"columns", "engine"},
}


def _literal(value):
    return type(value) in (str, int, float, bool, type(None)) or (
        type(value) is list and all(type(item) in (str, int, bool) for item in value)
    )


def _read_node(name, path, kwargs, backend):
    import numpy as np
    import pandas as pd
    import pyarrow as pa

    if set(kwargs) - READ_OPTIONS[name] or not all(_literal(v) for v in kwargs.values()):
        return None
    if not isinstance(path, (str, Path)) or "://" in str(path):
        return None
    context = {"backend": backend, "pandas": pd.__version__, "arrow": pa.__version__,
               "numpy": np.__version__, "suffixes": Path(path).suffixes}
    for option in ("future.infer_string", "mode.string_storage"):
        try:
            context[option] = pd.get_option(option)
        except KeyError:
            pass  # Pandas versions can remove options once the behavior becomes unconditional.
    try:
        key = cache.make_key(f"dag:v1:{name}", path, kwargs, context)
        resolved = str(Path(path).resolve())
    except (OSError, ValueError, RuntimeError):
        return None
    if key is None:
        return None
    return {"id": key, "operation": name, "parents": [], "path": resolved,
            "arguments": kwargs}


def _observe(node):
    return NODES.setdefault(node["id"], {**node, **dict.fromkeys(COUNTERS, 0)})


@contextmanager
def _producer_lock(key):
    """Serialize production for one cache key; closing the file releases the lock."""
    try:
        import fcntl
    except ImportError:
        yield False  # The ordinary cache path remains available on other platforms.
        return
    try:
        handle = (cache.CONFIG.directory / f"{key}.lock").open("ab")
    except OSError:
        yield False
        return
    with handle:
        try:
            fcntl.flock(handle, fcntl.LOCK_EX)
        except OSError:
            yield False
            return
        yield True


def _evaluate(node, compute, source_is_current, *, materialize=True, prunable=False, single_flight=False):
    observed = _observe(node)
    key = node["id"]

    def reuse(load, coalesced=False):
        started = time.perf_counter()
        cached = load(key)
        if cached is not None:
            observed["hits"] += 1
            observed["pruned"] += prunable
            observed["single_flight_hits"] += coalesced
            observed["load_s"] += time.perf_counter() - started
        return cached

    def produce():
        observed["computations"] += 1
        started = time.perf_counter()
        frame = compute()
        seconds = time.perf_counter() - started
        observed["compute_s"] += seconds
        if materialize and seconds >= cache.CONFIG.min_seconds and source_is_current():
            observed["stores"] += cache.store_key(key, frame, seconds)
        return frame

    if not materialize:
        observed["fused"] += REUSE
        return produce()
    cached = reuse(cache.lookup_key)
    if cached is not None:
        return cached
    if single_flight and not cache._paths(key)[2].exists():
        with _producer_lock(key) as locked:
            cached = reuse(cache.load_key, coalesced=True) if locked else None
            return cached if cached is not None else produce()
    return produce()


def _wrap_reader(reader, name):
    original = reader.__wrapped__ if getattr(reader, "_deai_cached", False) else reader
    backend = "pandas"
    if getattr(original, "_deai_polars", False):
        import polars

        backend = f"polars:{polars.__version__}"

    @functools.wraps(reader)
    def wrapped(*args, **kwargs):
        if len(args) != 1:
            return reader(*args, **kwargs)
        path = args[0]
        node = _read_node(name, path, kwargs, backend)
        if node is None:
            return reader(path, **kwargs)
        return _evaluate(node, lambda: (original if REUSE else reader)(path, **kwargs),
                         lambda: _read_node(name, path, kwargs, backend) == node, materialize=REUSE)

    wrapped._deai_dag_original = original
    wrapped._deai_dag_fallback = reader
    wrapped._deai_dag_reader = name
    wrapped._deai_dag_backend = backend
    return wrapped


def patch_pandas(reuse=True, parquet_pushdown=False):
    import pandas as pd

    global REUSE, PARQUET_PUSHDOWN
    REUSE = reuse
    PARQUET_PUSHDOWN = parquet_pushdown
    for name in READ_OPTIONS:
        setattr(pd, name, _wrap_reader(getattr(pd, name), name))


def _supported_operator(operation, arguments):
    if operation == "normalize_column_names":
        return not arguments
    if operation in {"filter_positive", "filter_notna"}:
        return set(arguments) == {"column"} and type(arguments["column"]) is str
    if operation == "normalize_utc_date":
        return set(arguments) == {"column", "source"} and all(type(v) is str for v in arguments.values())
    if operation == "normalize_bbl":
        return set(arguments) == {"column", "implementation"} and arguments["column"] == "bbl_int"
    if operation in {"sample_if_fraction", "sample_sorted_if_fraction"}:
        return (set(arguments) == {"frac", "random_state"}
                and type(arguments["frac"]) in (int, float)
                and 0 < arguments["frac"] <= 1
                and type(arguments["random_state"]) is int)
    if operation == "sample":
        return (type(arguments.get("random_state")) is int
                and set(arguments) <= {"n", "frac", "random_state"}
                and all(_literal(v) for v in arguments.values()))
    if operation == "reset_index":
        return arguments == {"drop": True}
    if operation == "rename":
        columns = arguments.get("columns")
        return (set(arguments) == {"columns"} and type(columns) is dict
                and all(type(k) is str and type(v) is str for k, v in columns.items()))
    if operation in {"drop", "dropna"}:
        key = "columns" if operation == "drop" else "subset"
        values = arguments.get(key)
        return set(arguments) == {key} and type(values) is list and all(type(v) is str for v in values)
    return False


def apply_operator(frame, operation, arguments, sample_helper=None, bbl_helper=None):
    if operation == "normalize_column_names":
        frame.columns = [column.lower().replace(" ", "_") for column in frame.columns]
        return frame
    if operation == "sample_if_fraction":
        if arguments["frac"] < 1:
            return frame.sample(**arguments).reset_index(drop=True)
        return frame
    if operation == "sample_sorted_if_fraction":
        from deai.codeopt.helpers import sorted_sample_positions

        if arguments["frac"] < 1:
            return frame.iloc[sorted_sample_positions(len(frame), **arguments)].reset_index(drop=True)
        return frame
    if operation == "sample_rows":
        return sample_helper(frame)
    if operation == "normalize_bbl":
        frame[arguments["column"]] = bbl_helper(frame)
        return frame
    if operation == "normalize_utc_date":
        import pandas as pd

        frame[arguments["column"]] = pd.to_datetime(
            frame[arguments["source"]], errors="coerce", utc=True).dt.tz_localize(None)
        return frame
    if operation == "filter_positive":
        return frame[frame[arguments["column"]] > 0].copy()
    if operation == "filter_notna":
        return frame[frame[arguments["column"]].notna()].copy()
    return getattr(frame, operation)(**arguments)


def _select_rows(frame, mask, copy_on_write=False):
    selected = frame[mask]
    return selected if copy_on_write else selected.copy()


def _apply_filter_fusion(frame, rule, before, after, bbl_helper, copy_on_write):
    """Compute the mask first and attach the derived column only to retained rows."""
    import pandas as pd

    operation, arguments = before
    column = arguments["column"]
    if not frame.columns.is_unique or column in frame.columns:
        intermediate = apply_operator(frame, operation, arguments, bbl_helper=bbl_helper)
        return apply_operator(intermediate, *after), False
    if rule == "fuse_bbl_filter":
        identifiers = bbl_helper(frame)
        keep = identifiers > 0
        result = _select_rows(frame, keep, copy_on_write)
        result[column] = identifiers[keep]
    else:
        dates = pd.to_datetime(frame[arguments["source"]], errors="coerce", utc=True).dt.tz_localize(None)
        keep = dates.notna()
        result = _select_rows(frame, keep, copy_on_write)
        result[column] = dates[keep]
    return result, True


def run_region(reader, name, path, read_kwargs, operators, site, sample_helper=None, bbl_helper=None):
    def eager():
        frame = reader(path, **read_kwargs)
        for operation, arguments in operators:
            frame = apply_operator(frame, operation, arguments, sample_helper, bbl_helper)
        return frame

    if bbl_helper is not None:
        from deai.codeopt.dag_helpers import bbl_arguments

        configuration = bbl_arguments(bbl_helper)
        if configuration is None:
            return eager()
        operators = [(op, {**args, **configuration} if op == "normalize_bbl" else args)
                     for op, args in operators]

    if sample_helper is not None:
        from deai.codeopt.dag_helpers import helper_arguments

        configuration = helper_arguments(sample_helper)
        if configuration is None:
            return eager()
        operators = [("sample_rows", configuration)]

    if (getattr(reader, "_deai_dag_reader", None) != name
            or not all(op == "sample_rows" or _supported_operator(op, args) for op, args in operators)):
        return eager()
    backend = reader._deai_dag_backend
    root = _read_node(name, path, read_kwargs, backend)
    if root is None:
        return eager()

    chain = [root]
    for operation, arguments in operators:
        parent = chain[-1]["id"]
        # Dict order is kept for mappings whose order could be observable.
        identity = json.dumps([parent, operation, list(sorted(arguments.items()))])
        key = hashlib.sha256(identity.encode()).hexdigest()[:32]
        chain.append({"id": key, "operation": operation, "parents": [parent], "arguments": arguments})
    for node in chain:
        _observe(node)

    policy = POLICY.get(site, {})
    materialize = policy.get("materialize", [True] * len(chain))
    elide = set(policy.get("elide", ()))
    prune = policy.get("prune", True)
    sample_index = set(policy.get("sample_index", ()))
    coalesce = set(policy.get("single_flight", ()))
    filter_fusions = policy.get("filter_fusions", {})
    cow_filter = set(policy.get("cow_filter", ()))
    if cow_filter:
        import pandas as pd

        major_version = pd.__version__.split(".", 1)[0]
        if not major_version.isdigit() or int(major_version) < 3:
            cow_filter.clear()
    if len(materialize) != len(chain):
        return eager()  # A source edit between analysis and rewrite invalidated the site plan.

    def source_is_current():
        return _read_node(name, path, read_kwargs, backend) == root

    def demand(index):
        node = chain[index]
        if index in elide:
            _observe(node)["elided"] += 1
            return demand(index - 1)
        if index == 0:
            read = reader._deai_dag_original if REUSE else reader._deai_dag_fallback
            return _evaluate(node, lambda: read(path, **read_kwargs),
                             source_is_current, materialize=materialize[index], single_flight=index in coalesce)
        operation, arguments = operators[index - 1]
        combine_index = (index in sample_index and operation == "reset_index"
                         and operators[index - 2][0] == "sample")
        filter_fusion = filter_fusions.get(str(index))
        upstream = index - (2 if combine_index or filter_fusion else 1)
        sorted_choice = operation == "sample_sorted_if_fraction"
        conditional_sample = operation in {"sample_if_fraction", "sample_sorted_if_fraction"} and arguments["frac"] < 1
        pushdown = (PARQUET_PUSHDOWN and backend == "pandas" and name == "read_parquet"
                    and upstream == 0 and not materialize[0]
                    and (operation == "sample" or combine_index or conditional_sample))
        parent = None if prune or pushdown else demand(upstream)

        def compute():
            if combine_index:
                _observe(node)["sample_index_fusions"] += 1
            if pushdown:
                from deai.codeopt.helpers import STATS, read_parquet_sample

                before = STATS["read_parquet_sample.fast"]
                frame = read_parquet_sample(path, sample=operators[0][1], _ignore_index=combine_index or conditional_sample,
                                            _fallback_reader=reader._deai_dag_original, _sorted=sorted_choice, **read_kwargs)
                _observe(node)["parquet_pushdowns"] += STATS["read_parquet_sample.fast"] - before
                return frame
            frame = demand(upstream) if prune else parent
            if combine_index:
                return frame.sample(**operators[index - 2][1], ignore_index=True)
            use_cow = index in cow_filter and frame.columns.is_unique and type(frame) is pd.DataFrame
            if filter_fusion:
                result, fused = _apply_filter_fusion(
                    frame, filter_fusion, operators[index - 2], operators[index - 1], bbl_helper, use_cow)
                _observe(node)[filter_fusion] += fused
                _observe(node)["cow_filter"] += fused and use_cow
                return result
            if use_cow:
                column = frame[arguments["column"]]
                mask = column > 0 if operation == "filter_positive" else column.notna()
                _observe(node)["cow_filter"] += 1
                return _select_rows(frame, mask, copy_on_write=True)
            return apply_operator(frame, operation, arguments, sample_helper, bbl_helper)

        return _evaluate(node, compute, source_is_current, materialize=materialize[index], prunable=prune or pushdown,
                         single_flight=index in coalesce)

    return demand(len(chain) - 1)


def read_sample(reader, name, path, read_kwargs, sample_kwargs):
    return run_region(reader, name, path, read_kwargs, [("sample", sample_kwargs)], "")


def report(results, trajectory):
    """Merge matching nodes from workers and attach the pipeline consumers."""
    nodes = {}
    for result in results:
        for record in result.get("dag_nodes", []):
            node = nodes.setdefault(record["id"], {
                **record, "pipelines": [], **dict.fromkeys(COUNTERS, 0),
            })
            node["pipelines"].append(result["pipeline_id"])
            for counter in COUNTERS:
                node[counter] += record[counter]
    ordered = sorted(nodes.values(), key=lambda node: (-len(node["pipelines"]), node["id"]))
    return {"trajectory": trajectory, "nodes": ordered,
            "shared_nodes": sum(len(node["pipelines"]) > 1 for node in ordered),
            "cache_hits": sum(node["hits"] for node in ordered),
            "elided_operations": sum(node["elided"] for node in ordered),
            "fused_evaluations": sum(node["fused"] for node in ordered),
            "sample_index_fusions": sum(node["sample_index_fusions"] for node in ordered),
            "parquet_pushdowns": sum(node["parquet_pushdowns"] for node in ordered),
            "single_flight_hits": sum(node["single_flight_hits"] for node in ordered),
            "fuse_bbl_filter": sum(node["fuse_bbl_filter"] for node in ordered),
            "fuse_date_filter": sum(node["fuse_date_filter"] for node in ordered),
            "cow_filter": sum(node["cow_filter"] for node in ordered),
            "read_dependencies_skipped": sum(node["pruned"] for node in ordered)}
