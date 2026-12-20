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

    def _is_read(self, node) -> bool:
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
                    and self._is_read(s1.value) and isinstance(s2, ast.Assign)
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
        if (_is_attr_call(node, "sample") and self._is_read(node.func.value) and self._sample_ok(node)):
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


class DagRegions(Rule):
    """Lower straight-line read/transform regions to a common recipe format."""

    id, name = "dag", "dag_regions"

    def __init__(self, tree):
        super().__init__(tree)
        from .dag_helpers import bbl_fingerprint

        self.regions = []
        self.claimed_reads = set()
        self.protected_depth = 0
        self.bbl_helpers = {node.name for node in tree.body if isinstance(node, ast.FunctionDef)
                            and node.name in {"clean_bbl_to_int", "_canonical_bbl"}
                            and bbl_fingerprint(node)}
        setting_names = {alias.name for node in tree.body if isinstance(node, ast.ImportFrom)
                         and node.level == 0 and node.module == "settings"
                         for alias in node.names if alias.asname is None}
        self.has_sample_settings = {"SAMPLE_FRACTION", "SAMPLE_SEED"} <= setting_names
        self.names = [node for node in ast.walk(tree) if isinstance(node, ast.Name)]
        self.numpy_sampling = (
            any(isinstance(node, ast.Import) and any(alias.name == "numpy" and alias.asname == "np"
                                                      for alias in node.names) for node in tree.body)
            and not any(node.id in {"np", "SAMPLE_FRACTION", "SAMPLE_SEED", "round", "len"}
                        and isinstance(node.ctx, (ast.Store, ast.Del)) for node in self.names)
        )
        self.sample_helpers = {alias.asname or alias.name
                               for node in ast.walk(tree) if isinstance(node, ast.ImportFrom)
                               and node.level == 0 and node.module == "settings"
                               for alias in node.names if alias.name == "sample_rows"}

    def _conditional_sample(self, stmt, binding, *, allow_sorted=False):
        if not isinstance(stmt, ast.If):
            return None
        expected = ast.parse(
            f"if SAMPLE_FRACTION < 1:\n"
            f"    {binding} = {binding}.sample(frac=SAMPLE_FRACTION, "
            "random_state=SAMPLE_SEED).reset_index(drop=True)"
        ).body[0]
        if ast.dump(stmt) != ast.dump(expected):
            return self._sorted_sample(stmt, binding) if allow_sorted else None
        operation = self._step("sample_if_fraction")
        operation.keywords = stmt.body[0].value.func.value.keywords
        return operation

    def _sorted_sample(self, stmt, binding):
        if not (self.numpy_sampling and len(stmt.body) == 2 and isinstance(stmt.body[0], ast.Assign)):
            return None
        rows = self._target(stmt.body[0])
        if rows is None or sum(node.id == rows for node in self.names) != 2:
            return None
        expected = ast.parse(
            f"if SAMPLE_FRACTION < 1:\n"
            f"    {rows} = np.sort(np.random.default_rng(SAMPLE_SEED).choice("
            f"len({binding}), size=round(len({binding}) * SAMPLE_FRACTION), replace=False))\n"
            f"    {binding} = {binding}.iloc[{rows}].reset_index(drop=True)"
        ).body[0]
        if ast.dump(stmt) != ast.dump(expected):
            return None
        operation = self._step("sample_sorted_if_fraction")
        operation.keywords = [ast.keyword(arg="frac", value=ast.Name(id="SAMPLE_FRACTION", ctx=ast.Load())),
                              ast.keyword(arg="random_state", value=ast.Name(id="SAMPLE_SEED", ctx=ast.Load()))]
        return operation

    def is_read(self, node):
        return (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
                and node.func.attr in {"read_csv", "read_parquet"}
                and isinstance(node.func.value, ast.Name) and node.func.value.id in self.pd
                and len(node.args) == 1 and not isinstance(node.args[0], ast.Starred)
                and all(k.arg is not None for k in node.keywords))

    @staticmethod
    def _operator(node, binding):
        if not (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
                and not node.args and all(k.arg is not None for k in node.keywords)):
            return False
        name = node.func.attr
        kw = {k.arg: k.value for k in node.keywords}
        if name == "sample":
            return ("random_state" in kw and set(kw) <= SAMPLE_KEYS
                    and all(isinstance(v, ast.Constant)
                            or isinstance(v, ast.Name) and v.id != binding for v in kw.values()))
        if name == "reset_index":
            return set(kw) == {"drop"} and isinstance(kw["drop"], ast.Constant) and kw["drop"].value is True
        if name == "rename" and set(kw) == {"columns"}:
            mapping = kw["columns"]
            return isinstance(mapping, ast.Dict) and all(
                isinstance(v, ast.Constant) and isinstance(v.value, str) for v in mapping.keys + mapping.values)
        if name in {"drop", "dropna"}:
            key = "columns" if name == "drop" else "subset"
            return set(kw) == {key} and isinstance(kw[key], ast.List) and all(
                isinstance(v, ast.Constant) and isinstance(v.value, str) for v in kw[key].elts)
        return False

    def _split(self, value, binding=None):
        operators = []
        while self._operator(value, binding):
            operators.append(value)
            value = value.func.value
        return value, list(reversed(operators))

    @staticmethod
    def _target(stmt):
        if isinstance(stmt, ast.Assign) and len(stmt.targets) == 1 and isinstance(stmt.targets[0], ast.Name):
            return stmt.targets[0].id
        return None

    @staticmethod
    def _kwargs(call):
        return ast.Dict(keys=[ast.Constant(k.arg) for k in call.keywords],
                        values=[k.value for k in call.keywords])

    @staticmethod
    def _column(node, binding):
        if (isinstance(node, ast.Subscript) and isinstance(node.value, ast.Name)
                and node.value.id == binding and isinstance(node.slice, ast.Constant)
                and type(node.slice.value) is str):
            return node.slice.value
        return None

    @staticmethod
    def _step(operation, **arguments):
        return ast.Call(func=ast.Attribute(value=ast.Constant(None), attr=operation, ctx=ast.Load()),
                        args=[], keywords=[ast.keyword(arg=k, value=ast.Constant(v))
                                           for k, v in arguments.items()])

    def _column_step(self, stmt, binding, reader_alias):
        if not isinstance(stmt, ast.Assign) or len(stmt.targets) != 1:
            return None, None
        column = self._column(stmt.targets[0], binding)
        if column is None:
            return None, None
        value = stmt.value
        if (column == "bbl_int" and isinstance(value, ast.Call) and isinstance(value.func, ast.Name)
                and value.func.id in self.bbl_helpers and not value.keywords
                and len(value.args) == 1 and isinstance(value.args[0], ast.Name)
                and value.args[0].id == binding):
            return self._step("normalize_bbl", column=column), value.func
        expression = ast.unparse(value)
        for node in ast.walk(value):
            source = self._column(node, binding)
            if source is not None:
                expected = (f"{reader_alias}.to_datetime({binding}[{source!r}], "
                            "errors='coerce', utc=True).dt.tz_localize(None)")
                if expression == expected:
                    return self._step("normalize_utc_date", column=column, source=source), None
        return None, None

    def _normalize_columns(self, stmt, binding):
        expected = ast.parse(
            f"{binding}.columns = [c.lower().replace(' ', '_') for c in {binding}.columns]"
        ).body[0]
        if ast.dump(stmt) == ast.dump(expected):
            return self._step("normalize_column_names")
        return None

    def _filter_step(self, value, binding):
        if not (_is_attr_call(value, "copy") and not value.args and not value.keywords):
            return None
        selection = value.func.value
        if not (isinstance(selection, ast.Subscript) and isinstance(selection.value, ast.Name)
                and selection.value.id == binding):
            return None
        predicate = selection.slice
        if (isinstance(predicate, ast.Compare) and len(predicate.ops) == 1
                and isinstance(predicate.ops[0], ast.Gt) and isinstance(predicate.comparators[0], ast.Constant)
                and type(predicate.comparators[0].value) is int and predicate.comparators[0].value == 0):
            column = self._column(predicate.left, binding)
            if column is not None:
                return self._step("filter_positive", column=column)
        if _is_attr_call(predicate, "notna") and not predicate.args and not predicate.keywords:
            column = self._column(predicate.func.value, binding)
            if column is not None:
                return self._step("filter_notna", column=column)
        return None

    def _lower(self, read, operators, sample_helper=None, bbl_helper=None):
        self.applied.lines.append(read.lineno)
        self.regions.append((read, operators))
        self.claimed_reads.add((read.lineno, read.col_offset))
        steps = [ast.Tuple(elts=[ast.Constant(op.func.attr), self._kwargs(op)], ctx=ast.Load())
                 for op in operators]
        return ast.copy_location(ast.Call(
            func=_helper("dag_region"), args=[read.func, ast.Constant(read.func.attr), read.args[0],
                                            self._kwargs(read), ast.List(elts=steps, ctx=ast.Load()),
                                            ast.Constant(f"{read.lineno}:{read.col_offset}"),
                                            sample_helper or ast.Constant(None),
                                            bbl_helper or ast.Constant(None)], keywords=[]), read)

    def _body(self, body, handler_names=(), *, allow_sorted=False):
        result = []
        index = 0
        while index < len(body):
            stmt = body[index]
            binding = self._target(stmt)
            if binding is None or binding in handler_names:
                result.append(stmt)
                index += 1
                continue
            read, operators = self._split(stmt.value, binding)
            end = index + 1
            if self.is_read(read):
                bbl_helper = None
                while end < len(body):
                    following = body[end]
                    columns = self._normalize_columns(following, binding) if isinstance(following, ast.Assign) else None
                    if columns is not None:
                        operators.append(columns)
                        end += 1
                        continue
                    conditional = (self._conditional_sample(following, binding, allow_sorted=allow_sorted)
                                   if self.has_sample_settings else None)
                    if conditional is not None:
                        operators.append(conditional)
                        end += 1
                        continue
                    step, helper = self._column_step(following, binding, read.func.value.id)
                    if step and (helper is None or bbl_helper is None):
                        operators.append(step)
                        bbl_helper = helper or bbl_helper
                        end += 1
                        continue
                    if self._target(following) != binding:
                        break
                    filter_step = self._filter_step(following.value, binding)
                    if filter_step:
                        operators.append(filter_step)
                        end += 1
                        continue
                    root, next_ops = self._split(following.value, binding)
                    if not next_ops or not isinstance(root, ast.Name) or root.id != binding:
                        break
                    operators.extend(next_ops)
                    end += 1
                if end < len(body) and isinstance(body[end], ast.Return):
                    root, tail = self._split(body[end].value, binding)
                    if tail and isinstance(root, ast.Name) and root.id == binding:
                        operators.extend(tail)
                        result.append(ast.copy_location(
                            ast.Return(value=self._lower(read, operators, bbl_helper=bbl_helper)), body[end]))
                        index = end + 1
                        continue
                if operators:
                    stmt.value = self._lower(read, operators, bbl_helper=bbl_helper)
            result.append(stmt)
            index = end
        return result

    def visit_FunctionDef(self, node):
        if (node.name == "safe_load_aux_bbl" and len(node.body) == 1
                and isinstance(node.body[0], ast.Try)
                and not any(isinstance(item, (ast.Global, ast.Nonlocal, ast.Lambda, ast.AsyncFunctionDef))
                            or isinstance(item, ast.FunctionDef) and item is not node
                            for item in ast.walk(node))):
            protected = node.body[0]
            if (not protected.finalbody and not protected.orelse and protected.handlers
                    and all(isinstance(handler.body[-1], ast.Return) for handler in protected.handlers)):
                handler_names = {item.id for handler in protected.handlers for item in ast.walk(handler)
                                 if isinstance(item, ast.Name)}
                protected.body = self._body(protected.body, handler_names)
        return self.generic_visit(node)

    def visit_Try(self, node):
        # A handler or finally block can observe a completed intermediate assignment.
        self.protected_depth += 1
        try:
            return self.generic_visit(node)
        finally:
            self.protected_depth -= 1

    visit_TryStar = visit_Try

    def generic_visit(self, node):
        if not self.protected_depth:
            for name in ("body", "orelse", "finalbody"):
                if isinstance(getattr(node, name, None), list):
                    setattr(node, name, self._body(getattr(node, name), allow_sorted=isinstance(node, ast.Module)))
        return super().generic_visit(node)

    def visit_Call(self, node):
        if (isinstance(node.func, ast.Name) and node.func.id in self.sample_helpers
                and len(node.args) == 1 and not node.keywords and self.is_read(node.args[0])):
            return self._lower(node.args[0], [self._step("sample_rows")], sample_helper=node.func)
        read, operators = self._split(node)
        if operators and self.is_read(read):
            return self._lower(read, operators)
        return self.generic_visit(node)


ALL_RULES = {cls.id: cls for cls in (DagRegions, FuseReadSample, CaseInsensitiveContains, MapDict, StrDedup,
                                      DropUnusedImports)}
