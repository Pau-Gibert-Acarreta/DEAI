"""Deterministic AST rewrite rules (generic patterns, never trajectory-specific).

Each rule is a ``NodeTransformer`` that records where it fired. Rules only replace call sites
with helpers from :mod:`deai.codeopt.helpers` (which fall back to the original call when their
preconditions fail at run time) or remove provably unused imports.

| id | name | pattern |
|----|------|---------|
| R2 | ``fuse_read_sample`` | ``X = pd.read_parquet(...)`` directly followed by ``X = X.sample(n/frac, random_state)`` (or the chained form) |
| R3 | ``case_insensitive_contains`` | ``E.str.lower().str.contains(P)`` → ``E.str.contains(P, case=False)`` (P already lower-case; same for upper) |
| R4 | ``map_dict`` | ``E.map(A)`` with one non-lambda argument → ``helpers.map_values(E, A)`` |
| R5 | ``dedup_str_methods`` | ``E.str.<m>(...)`` for element-wise string methods → ``helpers.str_method(E, "<m>", ...)`` (computed once per distinct value) |
| R6 | ``drop_unused_imports`` | heavy library imports whose bound name is never used |
"""

from __future__ import annotations

import ast
from dataclasses import dataclass, field

HELPERS_ALIAS = "_deai_opt"
SAMPLE_KEYS = {"n", "frac", "random_state"}
# Libraries whose import has no side effect a pipeline could rely on (safe to drop if unused).
SIDE_EFFECT_FREE = {"scipy", "sklearn", "lightgbm", "xgboost", "catboost", "skrub", "statsmodels"}
SIDE_EFFECT_MODULES = ("sklearn.experimental",)


@dataclass
class Applied:
    rule: str
    lines: list[int] = field(default_factory=list)

    @property
    def count(self) -> int:
        return len(self.lines)


def _helper(name: str) -> ast.Attribute:
    return ast.Attribute(value=ast.Name(id=HELPERS_ALIAS, ctx=ast.Load()), attr=name, ctx=ast.Load())


def pandas_aliases(tree: ast.AST) -> set[str]:
    names = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for a in node.names:
                if a.name == "pandas":
                    names.add(a.asname or "pandas")
    return names


def _is_attr_call(node, attr: str) -> bool:
    return isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == attr


class Rule(ast.NodeTransformer):
    id = "R?"
    name = "rule"
    uses_helpers = True

    def __init__(self, tree: ast.Module):
        self.applied = Applied(self.name)
        self.pd = pandas_aliases(tree)

    def apply(self, tree: ast.Module) -> ast.Module:
        return ast.fix_missing_locations(self.visit(tree))


class FuseReadSample(Rule):
    id, name = "R2", "fuse_read_sample"

    def _is_read_parquet(self, node) -> bool:
        return (_is_attr_call(node, "read_parquet") and isinstance(node.func.value, ast.Name)
                and node.func.value.id in self.pd)

    @staticmethod
    def _sample_ok(call: ast.Call) -> bool:
        return not call.args and all(k.arg in SAMPLE_KEYS for k in call.keywords) and call.keywords

    def _fused(self, read: ast.Call, sample: ast.Call, line: int) -> ast.Call:
        self.applied.lines.append(line)
        sample_dict = ast.Call(func=ast.Name(id="dict", ctx=ast.Load()), args=[], keywords=sample.keywords)
        return ast.Call(func=_helper("read_parquet_sample"), args=read.args,
                        keywords=read.keywords + [ast.keyword(arg="sample", value=sample_dict)])

    def _rewrite_body(self, body: list) -> list:
        out, i = [], 0
        while i < len(body):
            s1 = body[i]
            s2 = body[i + 1] if i + 1 < len(body) else None
            if (isinstance(s1, ast.Assign) and len(s1.targets) == 1 and isinstance(s1.targets[0], ast.Name)
                    and self._is_read_parquet(s1.value) and isinstance(s2, ast.Assign)
                    and len(s2.targets) == 1 and isinstance(s2.targets[0], ast.Name)
                    and s2.targets[0].id == s1.targets[0].id and _is_attr_call(s2.value, "sample")
                    and isinstance(s2.value.func.value, ast.Name) and s2.value.func.value.id == s1.targets[0].id
                    and self._sample_ok(s2.value)):
                new = ast.Assign(targets=s1.targets, value=self._fused(s1.value, s2.value, s1.lineno))
                out.append(ast.copy_location(new, s1))
                i += 2
                continue
            out.append(s1)
            i += 1
        return out

    def generic_visit(self, node):
        for name in ("body", "orelse", "finalbody"):
            if isinstance(getattr(node, name, None), list):
                setattr(node, name, self._rewrite_body(getattr(node, name)))
        return super().generic_visit(node)

    def visit_Call(self, node):
        self.generic_visit(node)
        if (_is_attr_call(node, "sample") and self._is_read_parquet(node.func.value) and self._sample_ok(node)):
            return ast.copy_location(self._fused(node.func.value, node, node.lineno), node)
        return node


class CaseInsensitiveContains(Rule):
    id, name = "R3", "case_insensitive_contains"
    uses_helpers = False

    @staticmethod
    def _pattern_ok(pattern, case_fn: str) -> bool:
        if isinstance(pattern, ast.Constant) and isinstance(pattern.value, str):
            return pattern.value == getattr(pattern.value, case_fn)()
        return _is_attr_call(pattern, case_fn) and not pattern.args  # e.g. target.lower()

    def visit_Call(self, node):
        self.generic_visit(node)
        if not (_is_attr_call(node, "contains") and len(node.args) == 1
                and all(k.arg not in ("case", "flags") for k in node.keywords)):
            return node
        str2 = node.func.value  # <case_call>.str
        if not (isinstance(str2, ast.Attribute) and str2.attr == "str"):
            return node
        case_call = str2.value
        for case_fn in ("lower", "upper"):
            if (_is_attr_call(case_call, case_fn) and not case_call.args and not case_call.keywords
                    and isinstance(case_call.func.value, ast.Attribute) and case_call.func.value.attr == "str"
                    and self._pattern_ok(node.args[0], case_fn)):
                self.applied.lines.append(node.lineno)
                new = ast.Call(func=ast.Attribute(value=case_call.func.value, attr="contains", ctx=ast.Load()),
                               args=node.args,
                               keywords=node.keywords + [ast.keyword(arg="case", value=ast.Constant(False))])
                return ast.copy_location(new, node)
        return node


class MapDict(Rule):
    id, name = "R4", "map_dict"

    def visit_Call(self, node):
        self.generic_visit(node)
        if (_is_attr_call(node, "map") and len(node.args) == 1 and not node.keywords
                and not isinstance(node.args[0], (ast.Lambda, ast.Starred))
                and not (isinstance(node.func.value, ast.Name) and node.func.value.id in self.pd)):
            self.applied.lines.append(node.lineno)
            return ast.copy_location(
                ast.Call(func=_helper("map_values"), args=[node.func.value, node.args[0]], keywords=[]), node)
        return node


# Element-wise string methods that return one scalar per element (never lists/frames, so the
# deduplicated result cannot share mutable objects between rows).
STR_DEDUP_METHODS = {
    "contains", "startswith", "endswith", "match", "fullmatch", "replace", "count", "find", "rfind",
    "upper", "lower", "casefold", "swapcase", "title", "capitalize", "strip", "lstrip", "rstrip",
    "removeprefix", "removesuffix", "len", "slice", "get", "zfill", "pad", "center", "ljust", "rjust",
    "normalize", "isdigit", "isnumeric", "isdecimal", "isalpha", "isalnum", "isspace", "islower",
    "isupper", "istitle",
}


class StrDedup(Rule):
    id, name = "R5", "dedup_str_methods"

    def visit_Call(self, node):
        self.generic_visit(node)
        fn = node.func
        if not (isinstance(fn, ast.Attribute) and fn.attr in STR_DEDUP_METHODS
                and isinstance(fn.value, ast.Attribute) and fn.value.attr == "str"):
            return node
        if any(isinstance(a, ast.Starred) for a in node.args) or any(k.arg is None for k in node.keywords):
            return node
        target = fn.value.value
        if isinstance(target, ast.Name) and target.id in self.pd:  # pd.str does not exist; be safe
            return node
        self.applied.lines.append(node.lineno)
        return ast.copy_location(
            ast.Call(func=_helper("str_method"), args=[target, ast.Constant(fn.attr), *node.args],
                     keywords=node.keywords), node)


class DropUnusedImports(Rule):
    id, name = "R6", "drop_unused_imports"
    uses_helpers = False

    def __init__(self, tree):
        super().__init__(tree)
        self.used = {n.id for n in ast.walk(tree) if isinstance(n, ast.Name)}
        self.dynamic = any(isinstance(n, ast.Name) and n.id in ("globals", "locals", "eval", "exec", "__all__")
                           for n in ast.walk(tree))

    def _droppable(self, module: str, bound: str) -> bool:
        return (not self.dynamic and module.split(".")[0] in SIDE_EFFECT_FREE
                and not module.startswith(SIDE_EFFECT_MODULES) and bound not in self.used)

    def visit_Import(self, node):
        keep = [a for a in node.names if not self._droppable(a.name, (a.asname or a.name).split(".")[0])]
        return self._result(node, keep)

    def visit_ImportFrom(self, node):
        if node.level or not node.module:
            return node
        keep = [a for a in node.names if a.name == "*" or not self._droppable(node.module, a.asname or a.name)]
        return self._result(node, keep)

    def _result(self, node, keep):
        if len(keep) == len(node.names):
            return node
        self.applied.lines.append(node.lineno)
        if not keep:
            return None
        node.names = keep
        return node


ALL_RULES = {cls.id: cls for cls in (FuseReadSample, CaseInsensitiveContains, MapDict, StrDedup,
                                      DropUnusedImports)}
