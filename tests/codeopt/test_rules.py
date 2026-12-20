"""Every code-level rule must give results identical to the original code."""

from __future__ import annotations

import collections
import textwrap
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from deai.codeopt import helpers
from deai.codeopt.rewrite import rewrite_source


def _frame(n=5000, seed=0):
    rng = np.random.RandomState(seed)
    return pd.DataFrame({
        "s": rng.choice(["heat", "Paint", "LEAK x", None, "rat problem"], n),
        "i": rng.randint(0, 100, n),
        "f": np.where(rng.rand(n) < 0.1, np.nan, rng.rand(n)),
        "d": pd.Timestamp("2020-01-01") + pd.to_timedelta(rng.randint(0, 1000, n), unit="D"),
    })


def _identical(a, b):
    from deai.orchestration.cache import frames_identical

    if isinstance(a, pd.Series):
        return a.equals(b) and a.dtype == b.dtype and a.index.equals(b.index) and a.name == b.name
    return frames_identical(a, b)


@pytest.mark.parametrize("fraction", [0.001, 0.2, 0.95])
def test_sorted_parquet_sample_matches_numpy_across_row_groups(tmp_path, fraction):
    path = tmp_path / "cards.parquet"
    frame = _frame(n=701)
    frame.to_parquet(path, row_group_size=47, index=False)
    full = pd.read_parquet(path)
    positions = np.sort(np.random.default_rng(42).choice(
        len(full), size=round(len(full) * fraction), replace=False))
    expected = full.iloc[positions].reset_index(drop=True)
    actual = helpers.read_parquet_sample(
        path, sample={"frac": fraction, "random_state": 42}, _ignore_index=True, _sorted=True,
    )
    pd.testing.assert_frame_equal(actual, expected, check_exact=True)


@pytest.mark.parametrize("sample", [{"frac": 0.2, "random_state": 42}, {"n": 777, "random_state": 7},
                                    {"frac": 0.5, "random_state": 0}])
@pytest.mark.parametrize("stored_index", [False, True])
def test_read_parquet_sample_identical(tmp_path, sample, stored_index):
    path = tmp_path / "t.parquet"
    _frame().to_parquet(path, index=stored_index)
    expected = pd.read_parquet(path, columns=["s", "f", "d"]).sample(**sample)
    got = helpers.read_parquet_sample(str(path), columns=["s", "f", "d"], sample=sample)
    assert _identical(expected, got)


def test_read_parquet_sample_nulls_outside_sample(tmp_path):
    """Integer/bool columns with a null somewhere: pandas gives float64/object even if the sample has none."""
    import pyarrow as pa
    import pyarrow.parquet as pq

    n = 10_000
    ints = pa.array([None if i == n - 1 else i for i in range(n)], type=pa.int64())
    bools = pa.array([None if i == n - 1 else bool(i % 2) for i in range(n)], type=pa.bool_())
    path = tmp_path / "nulls.parquet"
    pq.write_table(pa.table({"bbl": ints, "flag": bools}), path)
    for sample in ({"n": 5, "random_state": 0}, {"frac": 0.5, "random_state": 1}):
        expected = pd.read_parquet(path).sample(**sample)
        assert _identical(expected, helpers.read_parquet_sample(str(path), sample=sample))


def test_read_parquet_sample_partitioned_dir(tmp_path):
    folder = tmp_path / "lake"
    folder.mkdir()
    for k in range(3):
        _frame(1000, k).to_parquet(folder / f"part-{k}.parquet", index=False)
    expected = pd.read_parquet(folder).sample(frac=0.3, random_state=1)
    assert _identical(expected, helpers.read_parquet_sample(str(folder), sample={"frac": 0.3, "random_state": 1}))


def test_map_values_identical():
    s = pd.Series(np.random.RandomState(0).choice(["a", "b", "c", "zz", None], 50_000), name="k")
    for mapping in ({"a": 1, "b": 2}, {"a": 1.5, "b": None, "c": 3}, {"a": "x", "zz": "y"}, {}):
        assert _identical(s.map(mapping), helpers.map_values(s, mapping))
    ints = pd.Series(np.random.RandomState(1).randint(0, 50, 30_000))
    assert _identical(ints.map({1: "one", 2: "two"}), helpers.map_values(ints, {1: "one", 2: "two"}))
    d = collections.defaultdict(lambda: -1, {"a": 1})  # __missing__ semantics: must fall back
    assert _identical(s.map(d), helpers.map_values(s, d))
    assert _identical(s.map(str.upper, na_action="ignore"), helpers.map_values(s, str.upper, na_action="ignore"))


def _run(source: str, tmp_path: Path, name: str):
    ns = {"__name__": "__main__"}
    exec(compile(source, str(tmp_path / name), "exec"), ns)  # noqa: S102 - test-only
    return ns


def test_rewritten_pipeline_matches_original(tmp_path):
    data = tmp_path / "t.parquet"
    _frame(20_000).to_parquet(data, index=False)
    source = textwrap.dedent(f"""
        import pandas as pd
        import scipy.stats
        from sklearn.experimental import enable_iterative_imputer
        df = pd.read_parquet({str(data)!r}, columns=['s', 'i', 'f'])
        df = df.sample(frac=0.25, random_state=3)
        lookup = {{'heat': 1, 'Paint': 2}}
        df['m'] = df['s'].map(lookup)
        df['heat'] = df['s'].astype(str).str.lower().str.contains('heat|rat')
        df['up'] = df['s'].astype(str).str.upper().str.contains('LEAK')
        df['keep'] = df['s'].astype(str).str.lower().str.contains('Paint')  # pattern not lower-case: keep
        result = df
    """)
    original = tmp_path / "pipeline_1_1.py"
    original.write_text(source, encoding="utf-8")
    new, applied, errors = rewrite_source(source, original)
    assert not errors
    assert set(applied) == {"R2", "R3", "R4", "R5", "R6"}
    assert len(applied["R3"]) == 2  # the mixed-case pattern was left alone
    assert "enable_iterative_imputer" in new and "scipy" not in new  # side-effect import kept
    expected = _run(source, tmp_path, "orig.py")["result"]
    got = _run(new, tmp_path, "new.py")["result"]
    assert _identical(expected, got)
    assert _run(new, tmp_path, "new2.py")["__file__"] == str(original.resolve())


def test_forest_thread_budget_identical_and_restores_n_jobs():
    from sklearn.ensemble import RandomForestRegressor, _forest

    from deai.codeopt import patches

    rng = np.random.RandomState(0)
    X, y = rng.rand(3000, 8), rng.rand(3000)
    ref = RandomForestRegressor(n_estimators=16, random_state=1, n_jobs=1).fit(X, y).predict(X)
    original_fit = _forest.BaseForest.fit
    try:
        patches.install_thread_budget(4)
        model = RandomForestRegressor(n_estimators=16, random_state=1, n_jobs=1)
        model.fit(X, y)
        assert model.n_jobs == 1  # predict stays serial -> bit-identical
        assert np.array_equal(ref, model.predict(X))
    finally:
        _forest.BaseForest.fit = original_fit


# ------------------------------------------------------------------------------------------ R5
def _str_series(n=30000, seed=1, na=False):
    rng = np.random.RandomState(seed)
    pool = [" Heat ", "HOT WATER", "paint/plaster", "Open", "open ", "Fail rat", "ß straße", "Ünïcode", "", "x1"]
    values = rng.choice(pool, n).astype(object)
    if na:
        values[rng.rand(n) < 0.05] = None
    return pd.Series(values, index=pd.RangeIndex(5, 5 + n), name="col")


@pytest.mark.parametrize("method,args,kwargs", [
    ("contains", ("heat|HOT WATER|rat",), {}), ("contains", ("open",), {"case": False}),
    ("contains", ("(o)pen",), {"regex": True}), ("contains", ("a/p",), {"regex": False}),
    ("startswith", ("Op",), {}), ("endswith", (" ",), {}), ("match", (r"\s*[A-Z]",), {}),
    ("upper", (), {}), ("lower", (), {}), ("casefold", (), {}), ("strip", (), {}), ("title", (), {}),
    ("replace", ("a", "A"), {"regex": False}), ("replace", (r"\s+", "_"), {"regex": True}),
    ("len", (), {}), ("slice", (0, 3), {}), ("isdigit", (), {}), ("count", ("e",), {}),
])
@pytest.mark.parametrize("na", [False, True])
def test_str_method_identical(method, args, kwargs, na):
    s = _str_series(na=na)
    expected = getattr(s.str, method)(*args, **kwargs)
    assert _identical(helpers.str_method(s, method, *args, **kwargs), expected)


def test_str_method_fallbacks_are_exact():
    s = _str_series()
    idx = pd.Index(s.to_numpy())  # Index.str: not a Series -> pandas path
    assert helpers.str_method(idx, "upper").equals(idx.str.upper())
    small = s.iloc[:100]
    assert _identical(helpers.str_method(small, "upper"), small.str.upper())
    unique = pd.Series([f"v{i}" for i in range(20000)])  # mostly unique -> pandas path
    assert _identical(helpers.str_method(unique, "upper"), unique.str.upper())
    calls = []
    repl = lambda m: calls.append(1) or m.group(0).upper()  # noqa: E731 - callable: pandas path
    assert _identical(helpers.str_method(s, "replace", "a", repl, regex=True), s.str.replace("a", repl, regex=True))
    assert len(calls) == 2 * int(s.str.count("a").sum())  # invoked once per match in both calls


def test_r5_rewrite_wraps_chains_after_r3(tmp_path):
    src = textwrap.dedent("""
        import pandas as pd
        df = pd.DataFrame({"c": ["a"]})
        x = df["c"].astype(str).str.strip().str.upper()
        y = df["c"].str.lower().str.contains("heat")
        z = df.columns.str.lower()
        parts = df["c"].str.split(",")
    """)
    new, applied, errors = rewrite_source(src, tmp_path / "p.py", ("R3", "R5"))
    assert not errors and len(applied["R5"]) == 4 and applied["R3"]  # strip, upper, contains, Index.lower
    assert "str_method(_deai_opt.str_method(df['c'].astype(str), 'strip'), 'upper')" in new
    assert "str_method(df['c'], 'contains', 'heat', case=False)" in new  # R3 first, then R5
    assert "split" in new and "'split'" not in new  # list-returning methods are never wrapped
