"""Contracts for reviewed deterministic preprocessing helpers."""

from __future__ import annotations

import ast
import inspect
import textwrap

_CONTRACTS = {
    "seeded_fraction": (("SAMPLE_FRACTION", "SAMPLE_SEED"), '''
def sample_rows(df):
    if SAMPLE_FRACTION >= 1:
        return df
    return df.sample(frac=SAMPLE_FRACTION, random_state=SAMPLE_SEED).reset_index(drop=True)
'''),
    "seeded_fraction_min_class": (("SAMPLE_FRACTION", "SAMPLE_SEED", "MIN_CLASS_ROWS"), '''
def sample_rows(df):
    if SAMPLE_FRACTION < 1:
        df = df.sample(frac=SAMPLE_FRACTION, random_state=SAMPLE_SEED).reset_index(drop=True)
    counts = df["Cover_Type"].value_counts()
    keep = counts[counts >= MIN_CLASS_ROWS].index
    return df[df["Cover_Type"].isin(keep)]
'''),
}


def _signature(function):
    body = function.body
    if ast.get_docstring(function, clean=False) is not None:
        body = body[1:]
    return ast.dump(ast.Module(body=body, type_ignores=[])), ast.dump(function.args)


_SIGNATURES = {_signature(ast.parse(source).body[0]): (kind, parameters)
               for kind, (parameters, source) in _CONTRACTS.items()}


def helper_arguments(function):
    """Return a cacheable configuration only for reviewed, unchanged implementations."""
    if not inspect.isfunction(function) or function.__module__ != "settings" or function.__closure__:
        return None
    try:
        tree = ast.parse(textwrap.dedent(inspect.getsource(function)))
        definition = tree.body[0]
        if not isinstance(definition, ast.FunctionDef) or definition.decorator_list:
            return None
        kind, parameters = _SIGNATURES[_signature(definition)]
        arguments = {name: function.__globals__[name] for name in parameters}
    except (OSError, TypeError, SyntaxError, KeyError, IndexError):
        return None
    if (type(arguments["SAMPLE_FRACTION"]) is not float or not 0 < arguments["SAMPLE_FRACTION"] <= 1
            or type(arguments["SAMPLE_SEED"]) is not int
            or ("MIN_CLASS_ROWS" in arguments and type(arguments["MIN_CLASS_ROWS"]) is not int)):
        return None
    return {"contract": kind, **arguments}


# The two reviewed implementations are the original and the existing R4 rewrite.
_BBL_R4 = "49f3caba1551436a206ff052aeb27441062423922579d61e423581aa17227bb0"
_BBL_IMPLEMENTATIONS = {
    "8a8a9b2ced48915eec3ff56f660d8185ca3d2674d22f43175c6c58d63f5ad2c1",
    _BBL_R4,
}


def bbl_fingerprint(definition):
    """Recognize the reviewed tax-lot normalization body under either local name."""
    import copy
    import hashlib

    if not isinstance(definition, ast.FunctionDef) or definition.decorator_list:
        return None
    normalized = copy.copy(definition)
    normalized.name = "normalize_bbl"
    if ast.get_docstring(normalized, clean=False) is not None:
        normalized.body = normalized.body[1:]
    fingerprint = hashlib.sha256(ast.unparse(normalized).encode()).hexdigest()
    return fingerprint if fingerprint in _BBL_IMPLEMENTATIONS else None


def bbl_arguments(function):
    import numpy as np
    import pandas as pd

    if (not inspect.isfunction(function) or function.__closure__
            or function.__defaults__ != ("bbl", "boroid", "block", "lot")
            or function.__globals__.get("np") is not np
            or function.__globals__.get("pd") is not pd):
        return None
    try:
        definition = ast.parse(textwrap.dedent(inspect.getsource(function))).body[0]
    except (OSError, TypeError, SyntaxError, IndexError):
        return None
    fingerprint = bbl_fingerprint(definition)
    if fingerprint is None:
        return None
    if fingerprint == _BBL_R4:
        from . import helpers

        if function.__globals__.get("_deai_opt") is not helpers:
            return None
    return {"implementation": fingerprint}
