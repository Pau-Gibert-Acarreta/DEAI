"""Run extracted preprocessing regions against deterministic local fixtures."""

from __future__ import annotations

import ast
import importlib.util
import tempfile
from pathlib import Path
from unittest.mock import patch

from deai.orchestration import cache, dag


def _arguments(operator):
    values = {}
    for keyword in operator.keywords:
        if isinstance(keyword.value, ast.Name):
            values[keyword.arg] = {"n": 17, "frac": 0.5, "random_state": 42}[keyword.arg]
        else:
            values[keyword.arg] = ast.literal_eval(keyword.value)
    return values


def _settings(path):
    if not path.exists():
        return None
    spec = importlib.util.spec_from_file_location("settings", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return getattr(module, "sample_rows", None)


def _housing_helper(script, pd):
    import numpy as np

    from deai.codeopt.dag_helpers import bbl_fingerprint

    tree = ast.parse(script.read_text(encoding="utf-8"))
    definition = next(node for node in tree.body
                      if isinstance(node, ast.FunctionDef)
                      and node.name in {"clean_bbl_to_int", "_canonical_bbl"}
                      and bbl_fingerprint(node))
    scope = {"pd": pd, "np": np}
    exec(compile(ast.Module(body=[definition], type_ignores=[]), str(script), "exec"), scope)
    return scope[definition.name]


def _reference(frame, operation, arguments, helper, bbl_helper, pd):
    if operation == "normalize_column_names":
        frame.columns = [column.lower().replace(" ", "_") for column in frame.columns]
        return frame
    if operation == "sample_sorted_if_fraction":
        import numpy as np

        if arguments["frac"] >= 1:
            return frame
        rng = np.random.default_rng(arguments["random_state"])
        positions = sorted(rng.choice(len(frame), round(len(frame) * arguments["frac"]), replace=False))
        return frame.iloc[positions].reset_index(drop=True)
    if operation == "sample_if_fraction":
        if arguments["frac"] < 1:
            frame = frame.sample(frac=arguments["frac"], random_state=arguments["random_state"])
            frame = frame.reset_index(drop=True)
        return frame
    if operation == "sample_rows":
        return helper(frame)
    if operation == "normalize_bbl":
        frame[arguments["column"]] = bbl_helper(frame)
        return frame
    if operation == "normalize_utc_date":
        frame[arguments["column"]] = pd.to_datetime(
            frame[arguments["source"]], errors="coerce", utc=True).dt.tz_localize(None)
        return frame
    if operation in {"filter_positive", "filter_notna"}:
        column = frame[arguments["column"]]
        mask = column > 0 if operation == "filter_positive" else column.notna()
        return frame.loc[mask].copy()
    return getattr(frame, operation)(**arguments)


def _fixture(pd, operators):
    # Work backward through renames to find the required source column names.
    columns = {"Cover_Type", "value"}
    for operation, arguments in reversed(operators):
        if operation in {"drop", "dropna"}:
            columns.update(arguments.get("columns", arguments.get("subset", [])))
        if operation == "rename":
            reverse = {to: original for original, to in arguments["columns"].items()}
            columns = {reverse.get(name, name) for name in columns} | set(arguments["columns"])
    rows = 256
    values = {name: [None if index % 17 == 0 else index % 101 for index in range(rows)]
              for name in sorted(columns)}
    values["Cover_Type"] = [index % 5 + 1 if index != rows - 1 else 7 for index in range(rows)]
    for operation, arguments in operators:
        if operation == "normalize_bbl":
            values["bbl"] = [("1000010001", None, "invalid")[index % 3] for index in range(rows)]
            values["boroid"] = [1 if index % 3 == 1 else None for index in range(rows)]
            values["block"] = [10] * rows
            values["lot"] = list(range(rows))
        if operation == "normalize_utc_date":
            values[arguments["source"]] = [
                ("2020-03-01T04:30:00+02:00", "bad date", None)[index % 3] for index in range(rows)]
    frame = pd.DataFrame(values)
    if any(operation == "normalize_column_names" for operation, _ in operators):
        frame.columns = [column.upper().replace("_", " ") for column in frame.columns]
    return frame


def _fixture_operators(calls):
    operators = [(op.func.attr, _arguments(op)) for op in calls]
    yield operators
    conditional = {"sample_if_fraction", "sample_sorted_if_fraction"}
    if any(name in conditional for name, _ in operators):
        yield [(name, {**args, "frac": 1.0} if name in conditional else args)
               for name, args in operators]


def compare_regions(trajectory, cases):
    """Compare every distinct transform chain with direct pandas evaluation."""
    import pandas as pd

    validated, fixture_failures, seen = 0, [], set()
    scripts = {ref.pipeline_id: trajectory.folder / ref.file for ref in trajectory.pipelines()}
    helper = _settings(trajectory.folder / "settings.py") if any(
        op.func.attr == "sample_rows" for _, _, ops, _ in cases for op in ops) else None

    with (tempfile.TemporaryDirectory() as directory,
          patch.object(cache, "CONFIG", cache._Config()), patch.object(dag, "NODES", {}),
          patch.object(dag, "POLICY", {}), patch.object(dag, "PARQUET_PUSHDOWN", True)):
        root = Path(directory)
        cache.configure(root / "cache", min_hits=1, min_seconds=0)
        cache.CONFIG.min_gain_ratio = float("inf")  # Check correctness independently of fixture size.
        fixtures = ((pipeline, read, operators, policy)
                    for pipeline, read, calls, policy in cases
                    for operators in _fixture_operators(calls))
        for pipeline, read, operators, policy in fixtures:
            name = read.func.attr
            key = repr((name, operators, policy))
            if key in seen:
                continue
            seen.add(key)
            try:
                names = {name for name, _ in operators}
                bbl_helper = _housing_helper(scripts[pipeline], pd) if "normalize_bbl" in names else None
                frame = _fixture(pd, operators)
                file = root / (f"{len(seen)}.csv" if name == "read_csv" else f"{len(seen)}.parquet")
                raw_reader = getattr(pd, name)
                if name == "read_csv":
                    frame.to_csv(file, index=False)
                else:
                    if names & {"sample_if_fraction", "sample_sorted_if_fraction"}:
                        frame.index = pd.Index(range(100, 100 + len(frame)), name="source_row")
                        frame.to_parquet(file, index=True)
                    else:
                        frame.to_parquet(file, index=False)
                expected = raw_reader(file)
                for operation, arguments in operators:
                    expected = _reference(expected, operation, arguments, helper, bbl_helper, pd)
                reader = dag._wrap_reader(raw_reader, name)
                dag.begin_pipeline({"fixture": policy})
                for _ in range(2):
                    actual = dag.run_region(reader, name, file, {}, operators, "fixture",
                                            helper if "sample_rows" in names else None, bbl_helper)
                    pd.testing.assert_frame_equal(actual, expected, check_exact=True)
                observed = {node["operation"] for node in dag.NODES.values()}
                if not names <= observed:
                    raise AssertionError(f"operators missing from the DAG runtime: {sorted(names - observed)}")
                if any(policy.get("materialize", [])) and not any(node["hits"] for node in dag.NODES.values()):
                    raise AssertionError("the repeated fixture did not reuse a cache result")
                validated += 1
            except Exception as error:
                fixture_failures.append({"pipeline": pipeline, "line": read.lineno,
                                         "error": f"{type(error).__name__}: {error}"})
    return {"validated": validated, "errors": fixture_failures,
            "scope": "exact DataFrame parity on synthetic local reads and recognized operators"}
