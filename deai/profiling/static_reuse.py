"""Static (AST) analysis of code overlap between the pipelines of a trajectory.

For every pipeline we derive an *operation sequence*: the module-level
statements in execution order, with calls to local functions (``main()``,
``load_data()``, ...) inlined. Statements are normalized (docstrings and
formatting removed, AST dumped without positions) and hashed. On top of that:

* longest common prefix (LCP) between pipeline pairs -> how much leading work
  (imports, loading, cleaning) a prefix cache could share,
* identical function bodies across pipelines (name-insensitive),
* call-name histogram (read_csv, groupby, apply, fit, ...).

This is a *code* view; the dynamic fingerprints in :mod:`analysis` measure the
*time* that identical work costs.
"""

from __future__ import annotations

import ast
import difflib
import hashlib
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path

from deai.common.trajectory import Trajectory

MAX_INLINE_DEPTH = 3


def _strip_docstring(body):
    if body and isinstance(body[0], ast.Expr) and isinstance(getattr(body[0], "value", None), ast.Constant) \
            and isinstance(body[0].value.value, str):
        return body[1:]
    return body


def _hash(node) -> str:
    return hashlib.blake2b(ast.dump(node, annotate_fields=False).encode(), digest_size=8).hexdigest()


def _func_hash(fn: ast.FunctionDef) -> str:
    clone = ast.FunctionDef(name="_", args=fn.args, body=_strip_docstring(fn.body),
                            decorator_list=fn.decorator_list, returns=fn.returns, type_comment=None,
                            type_params=[])
    return _hash(clone)


def _is_main_guard(stmt) -> bool:
    return (isinstance(stmt, ast.If) and isinstance(stmt.test, ast.Compare)
            and isinstance(stmt.test.left, ast.Name) and stmt.test.left.id == "__name__")


def _called_local(stmt, functions) -> str | None:
    value = getattr(stmt, "value", None)
    if isinstance(stmt, (ast.Expr, ast.Assign, ast.AnnAssign, ast.Return)) and isinstance(value, ast.Call) \
            and isinstance(value.func, ast.Name) and value.func.id in functions:
        return value.func.id
    return None


def _sequence(stmts, functions, depth=0) -> list[tuple[str, str]]:
    seq = []
    for stmt in stmts:
        if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            continue
        if _is_main_guard(stmt):
            seq += _sequence(stmt.body, functions, depth)
            continue
        label = type(stmt).__name__
        seq.append((_hash(stmt), label))
        callee = _called_local(stmt, functions)
        if callee and depth < MAX_INLINE_DEPTH:
            seq += _sequence(_strip_docstring(functions[callee].body), functions, depth + 1)
    return seq


def _call_name(call: ast.Call) -> str | None:
    f = call.func
    if isinstance(f, ast.Attribute):
        return f.attr
    if isinstance(f, ast.Name):
        return f.id
    return None


def analyze_file(path: Path) -> dict:
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    body = _strip_docstring(tree.body)
    functions = {n.name: n for n in body if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))}
    imports = sorted({ast.unparse(n) for n in ast.walk(tree) if isinstance(n, (ast.Import, ast.ImportFrom))})
    calls = Counter(name for n in ast.walk(tree) if isinstance(n, ast.Call) and (name := _call_name(n)))
    seq = _sequence(body, functions)
    return {
        "sequence": [h for h, _ in seq],
        "labels": [lbl for _, lbl in seq],
        "functions": {name: _func_hash(fn) for name, fn in functions.items()},
        "imports": imports,
        "calls": calls,
        "lines": len(path.read_text(encoding="utf-8").splitlines()),
    }


def _lcp(a, b) -> int:
    n = 0
    for x, y in zip(a, b):
        if x != y:
            break
        n += 1
    return n


def _pair_stats(pairs, info) -> dict:
    if not pairs:
        return {"pairs": 0}
    lcp_frac, sim = [], []
    for a, b in pairs:
        sa, sb = info[a]["sequence"], info[b]["sequence"]
        shortest = max(1, min(len(sa), len(sb)))
        lcp_frac.append(_lcp(sa, sb) / shortest)
        sim.append(difflib.SequenceMatcher(None, sa, sb, autojunk=False).ratio())
    return {"pairs": len(pairs),
            "mean_prefix_share": sum(lcp_frac) / len(lcp_frac),
            "max_prefix_share": max(lcp_frac),
            "mean_statement_similarity": sum(sim) / len(sim)}


def analyze_trajectory(trajectory: Trajectory) -> dict:
    refs = trajectory.pipelines()
    info = {r.pipeline_id: analyze_file(trajectory.folder / r.file) for r in refs}
    step_of = {r.pipeline_id: r.step for r in refs}
    ids = [r.pipeline_id for r in refs]
    all_pairs = list(combinations(ids, 2))
    within = [(a, b) for a, b in all_pairs if step_of[a] == step_of[b]]
    steps = sorted(set(step_of.values()))
    consecutive = [(a, b) for a, b in all_pairs
                   if abs(steps.index(step_of[a]) - steps.index(step_of[b])) == 1]

    # identical functions (body hash) shared by >= 2 pipelines
    owners = defaultdict(set)
    names = defaultdict(set)
    for pid, data in info.items():
        for name, h in data["functions"].items():
            owners[h].add(pid)
            names[h].add(name)
    shared_functions = sorted(
        ({"names": sorted(names[h]), "pipelines": len(p), "share": len(p) / len(ids)}
         for h, p in owners.items() if len(p) > 1),
        key=lambda d: -d["pipelines"])

    # statements identical in many pipelines (position-independent)
    stmt_owner = defaultdict(set)
    for pid, data in info.items():
        for h in set(data["sequence"]):
            stmt_owner[h].add(pid)
    total_stmts = sum(len(d["sequence"]) for d in info.values())
    dup_stmts = sum(1 for d in info.values() for h in d["sequence"] if len(stmt_owner[h]) > 1)

    import_sets = Counter(tuple(d["imports"]) for d in info.values())
    calls = Counter()
    for d in info.values():
        calls.update(d["calls"])

    per_pipeline = []
    for r in refs:
        d = info[r.pipeline_id]
        prev = [p for p in ids if step_of[p] < r.step]
        best = max((_lcp(d["sequence"], info[p]["sequence"]) for p in prev), default=0)
        per_pipeline.append({
            "pipeline_id": r.pipeline_id, "step": r.step, "lines": d["lines"],
            "statements": len(d["sequence"]),
            "longest_prefix_with_earlier_step": best,
            "prefix_share_with_earlier_step": best / max(1, len(d["sequence"])),
            "statements_seen_elsewhere": sum(1 for h in d["sequence"] if len(stmt_owner[h]) > 1),
        })

    return {
        "pipelines": len(ids),
        "total_lines": sum(d["lines"] for d in info.values()),
        "within_step": _pair_stats(within, info),
        "consecutive_steps": _pair_stats(consecutive, info),
        "all_pairs": _pair_stats(all_pairs, info),
        "statements_total": total_stmts,
        "statements_shared_share": dup_stmts / max(1, total_stmts),
        "distinct_import_blocks": len(import_sets),
        "shared_functions": shared_functions[:25],
        "top_calls": calls.most_common(30),
        "per_pipeline": per_pipeline,
    }
