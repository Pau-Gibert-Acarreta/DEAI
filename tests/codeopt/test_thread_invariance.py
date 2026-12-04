"""Thread budget only steers calls whose results do not depend on the thread count."""

from __future__ import annotations

import numpy as np
import pytest

from deai.codeopt import patches


def _data(n=3000, seed=0):
    rng = np.random.RandomState(seed)
    X = rng.rand(n, 8)
    y = (X[:, 0] + 0.5 * X[:, 1] + 0.2 * rng.rand(n) > 0.9).astype(int)
    return X, y


def test_lightgbm_single_thread_raised_colwise_and_identical():
    lgb = pytest.importorskip("lightgbm")
    params = {"objective": "binary", "bagging_fraction": 0.8, "bagging_freq": 2, "feature_fraction": 0.8,
              "seed": 1, "verbose": -1, "n_jobs": 1}
    raised = patches._lgb_raised(params, 6)
    assert raised["num_threads"] == 6 and raised["force_col_wise"] and raised["deterministic"]
    assert "n_jobs" not in raised
    X, y = _data()
    ref = lgb.train(params, lgb.Dataset(X, y), 30).predict(X)  # the call as the pipeline wrote it
    for t in (1, 2, 4):
        assert np.array_equal(ref, lgb.train(patches._lgb_raised(params, 12) | {"num_threads": t},
                                             lgb.Dataset(X, y), 30).predict(X))


def test_lightgbm_multithreaded_or_row_wise_left_untouched(monkeypatch):
    monkeypatch.delenv("OMP_NUM_THREADS", raising=False)
    assert patches._lgb_raised({"n_jobs": -1}, 6) is None
    assert patches._lgb_raised({"num_threads": 4}, 6) is None
    assert patches._lgb_raised({}, 6) is None  # default = all cores
    assert patches._lgb_raised({"n_jobs": 1, "force_row_wise": True}, 6) is None
    assert patches._lgb_raised({"n_jobs": 1}, 1) is None
    monkeypatch.setenv("OMP_NUM_THREADS", "1")  # pipeline pinned OpenMP to one thread
    assert patches._lgb_raised({}, 6)["num_threads"] == 6


def test_xgboost_never_rethreaded():
    xgb = pytest.importorskip("xgboost")
    installed = patches.install_budget_enforcement(lambda: 4)
    assert "xgboost" not in installed and not getattr(xgb.train, "_deai_budget_wrapper", False)


def test_catboost_never_rethreaded():
    pytest.importorskip("catboost")
    installed = patches.install_budget_enforcement(lambda: 4)
    assert "catboost" not in installed and not hasattr(patches, "_catboost")


def test_lazy_install_imports_nothing_and_wraps_every_import_style():
    import subprocess
    import sys
    from pathlib import Path

    code = """
import sys, time
from deai.codeopt import patches
t = time.perf_counter()
patches.install_budget_enforcement_lazy(lambda: 3)
assert time.perf_counter() - t < 0.5
assert 'sklearn' not in sys.modules and 'lightgbm' not in sys.modules, 'eager import'
from lightgbm import train                         # from-import binds the wrapped function
import xgboost as xgb
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import cross_validate
from sklearn.ensemble._forest import BaseForest
assert getattr(train, '_deai_budget_wrapper', False)
assert not getattr(xgb.train, '_deai_budget_wrapper', False)
assert getattr(BaseForest.fit, '_deai_budget_wrapper', False)
import builtins
assert builtins.__import__ is getattr(builtins, '__import__')
print('ok')
"""
    root = Path(__file__).resolve().parents[2]
    out = subprocess.run([sys.executable, "-c", code], cwd=root, capture_output=True, text=True, timeout=120)
    assert out.returncode == 0 and "ok" in out.stdout, out.stderr
