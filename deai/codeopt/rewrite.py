"""Generate optimized copies of a trajectory's pipelines (the originals are never modified).

``rewrite_trajectory`` writes ``optimized/<trajectory>/<tag>/pipeline_*.py`` plus ``rewrites.json``
(which rule fired where). Every generated file:

* keeps ``__file__`` pointing at the original script, so ``Path(__file__).parent / "input"`` and
  similar idioms still resolve inside the trajectory folder;
* imports the helpers only if a rule needs them;
* is compiled before it is accepted. If a rule produces invalid code for a file, that rule is
  dropped for that file and the reason recorded.
"""

from __future__ import annotations

import ast
import json
import time
from pathlib import Path

from deai.common.trajectory import Trajectory

from .rules import ALL_RULES, HELPERS_ALIAS

DEFAULT_ORDER = ("R6", "R2", "R3", "R5", "R4")  # R5 after R3: R3 needs the plain .str.lower() chain
RULE_ORDER = ("dag", *DEFAULT_ORDER)


def _header(original: Path, needs_helpers: bool) -> list[ast.stmt]:
    stmts = [ast.parse(f"__file__ = {str(original.resolve())!r}").body[0]]
    if needs_helpers:
        stmts.append(ast.parse(f"import deai.codeopt.helpers as {HELPERS_ALIAS}").body[0])
    return stmts


def _insert_header(tree: ast.Module, header: list[ast.stmt]) -> None:
    pos = 0
    body = tree.body
    if body and isinstance(body[0], ast.Expr) and isinstance(getattr(body[0], "value", None), ast.Constant) \
            and isinstance(body[0].value.value, str):
        pos = 1  # module docstring
    while pos < len(body) and isinstance(body[pos], ast.ImportFrom) and body[pos].module == "__future__":
        pos += 1
    tree.body[pos:pos] = header


def rewrite_source(source: str, original: Path, rule_ids=DEFAULT_ORDER) -> tuple[str, dict, dict]:
    """Return (new_source, {rule_id: [lines]}, {rule_id: error}) for one pipeline."""
    active = [r for r in RULE_ORDER if r in rule_ids]
    errors: dict[str, str] = {}
    while True:
        tree = ast.parse(source)
        applied, needs_helpers = {}, False
        for rid in active:
            rule = ALL_RULES[rid](tree)
            tree = rule.apply(tree)
            if rule.applied.count:
                applied[rid] = rule.applied.lines
                needs_helpers |= rule.uses_helpers
        _insert_header(tree, _header(original, needs_helpers))
        ast.fix_missing_locations(tree)
        try:
            new_source = ast.unparse(tree)
            compile(new_source, str(original), "exec")
            return new_source, applied, errors
        except (SyntaxError, ValueError) as exc:
            culprit = next((r for r in reversed(active) if r in applied), None)
            if culprit is None:
                raise
            errors[culprit] = f"{type(exc).__name__}: {exc}"
            active.remove(culprit)


def rewrite_trajectory(trajectory: Trajectory, out_dir: Path, rule_ids=DEFAULT_ORDER) -> dict:
    """Write optimized copies of every pipeline; return the rewrite manifest."""
    t0 = time.perf_counter()
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest = {"trajectory": trajectory.folder.name, "rules": list(rule_ids), "pipelines": {}}
    for ref in trajectory.pipelines():
        original = trajectory.folder / ref.file
        source = original.read_text(encoding="utf-8")
        if rule_ids:
            new_source, applied, errors = rewrite_source(source, original, rule_ids)
        else:
            new_source, applied, errors = source, {}, {}
        target = out_dir / ref.file
        if applied:
            target.write_text(new_source + "\n", encoding="utf-8")
        manifest["pipelines"][ref.pipeline_id] = {
            "script": str(target if applied else original),
            "original": str(original),
            "applied": {rid: len(lines) for rid, lines in applied.items()},
            "lines": applied,
            "errors": errors,
        }
    manifest["rewrite_s"] = time.perf_counter() - t0
    (out_dir / "rewrites.json").write_text(json.dumps(manifest, indent=1), encoding="utf-8")
    return manifest
