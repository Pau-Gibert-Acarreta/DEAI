"""Extract and optimize preprocessing dependencies before running a trajectory."""

from __future__ import annotations

import ast
import hashlib
import json
import os
from collections import Counter, defaultdict
from pathlib import Path

from .rules import DagRegions

FILTER_FUSIONS = {
    "fuse_bbl_filter": ("normalize_bbl", "filter_positive"),
    "fuse_date_filter": ("normalize_utc_date", "filter_notna"),
}
PASSES = ("cse", "fuse", "deduplicate", "sample_index", "prune", "single_flight", *FILTER_FUSIONS, "cow_filter")


def _expression(value):
    """Preserve runtime-bound expressions for display and provisional matching."""
    try:
        ast.literal_eval(value)
    except (ValueError, TypeError):
        return ast.unparse(value), True
    return ast.unparse(value), False


def _arguments(call):
    return {kw.arg: _expression(kw.value) for kw in call.keywords}


def _path_aliases(tree, folder):
    """Recognize simple module-level aliases and supported configured data roots."""
    counts = Counter(node.id for node in ast.walk(tree)
                     if isinstance(node, ast.Name) and isinstance(node.ctx, (ast.Store, ast.Del)))
    aliases = {}
    settings = folder / "settings.py"
    if settings.is_file():
        source = ast.parse(settings.read_text(encoding="utf-8"))
        imports_root = any(isinstance(stmt, ast.ImportFrom) and stmt.level == 0
                           and stmt.module == "settings"
                           and any(item.name == "DATA_ROOT" and item.asname is None for item in stmt.names)
                           for stmt in tree.body)
        if imports_root and not counts["DATA_ROOT"]:
            supported = {
                "HC_DATA_ROOT": ('Path(os.environ.get("HC_DATA_ROOT", Path(__file__).parent / "input")).resolve()',
                                 "input"),
                "ELO_DATA_ROOT": ('Path(os.environ.get("ELO_DATA_ROOT", "./input/lake/full"))',
                                  "input/lake/full"),
            }
            for variable, (expression, default) in supported.items():
                expected = ast.parse(f"DATA_ROOT = {expression}").body[0]
                if any(ast.dump(stmt) == ast.dump(expected) for stmt in source.body):
                    root = Path(os.environ.get(variable, str(folder / default)))
                    aliases["DATA_ROOT"] = ((folder / root).resolve(), True)
                    break
    for stmt in tree.body:
        if (isinstance(stmt, ast.Assign) and len(stmt.targets) == 1
                and isinstance(stmt.targets[0], ast.Name) and counts[stmt.targets[0].id] == 1):
            value = _local_path(stmt.value, aliases)
            if value is not None:
                aliases[stmt.targets[0].id] = value
    return aliases


def _local_path(expression, aliases):
    if isinstance(expression, ast.Constant) and isinstance(expression.value, str):
        if "://" not in expression.value and expression.value:
            return expression.value, False
    if isinstance(expression, ast.Name):
        return aliases.get(expression.id)
    if isinstance(expression, ast.BinOp) and isinstance(expression.op, ast.Div):
        base, tail = _local_path(expression.left, aliases), _local_path(expression.right, {})
        if base and isinstance(base[0], Path) and tail:
            return base[0] / tail[0], base[1]
    return None


def _read_path(expression, aliases, folder):
    resolved = _local_path(expression, aliases)
    if resolved is None:
        return _expression(expression)
    path, symbolic = resolved
    return str(folder / path), symbolic


def analyze(trajectories, passes=PASSES, selected=None):
    """Produce a logical graph, physical decisions and per-site worker policies."""
    nodes, terminals, children = {}, set(), defaultdict(set)
    sites = []

    def intern(folder, parent, operation, args):
        values = {k: v[0] for k, v in args.items()}
        symbolic = any(v[1] for v in args.values())
        identity = json.dumps([str(folder), parent, operation, values], sort_keys=True)
        key = hashlib.sha256(identity.encode()).hexdigest()[:20]
        nodes.setdefault(key, {"id": key, "operation": operation, "parents": [parent] if parent else [],
                               "arguments": values, "symbolic": symbolic, "sites": []})
        nodes[key]["symbolic"] |= symbolic
        if parent:
            children[parent].add(key)
        return key

    for trajectory in trajectories:
        for ref in trajectory.pipelines():
            if selected is not None and ref.pipeline_id not in selected:
                continue
            tree = ast.parse((trajectory.folder / ref.file).read_text(encoding="utf-8"))
            aliases = _path_aliases(tree, trajectory.folder)
            extractor = DagRegions(tree)
            plain = [node for node in ast.walk(tree) if extractor.is_read(node)]
            extractor.apply(tree)
            reads = extractor.regions + [(read, []) for read in plain
                                         if (read.lineno, read.col_offset) not in extractor.claimed_reads]
            for read, ops in reads:
                site = {"trajectory": str(trajectory.folder), "pipeline": ref.pipeline_id,
                        "step": ref.step, "file": ref.file, "line": read.lineno,
                        "key": f"{read.lineno}:{read.col_offset}"}
                root = intern(trajectory.folder, None, read.func.attr,
                              {"path": _read_path(read.args[0], aliases, trajectory.folder), **_arguments(read)})
                chain = [root]
                for op in ops:
                    arguments = _arguments(op)
                    if op.func.attr == "sample_rows":
                        arguments = {"configuration": ("settings module runtime values", True)}
                    chain.append(intern(trajectory.folder, chain[-1], op.func.attr, arguments))
                site["nodes"] = chain
                sites.append(site)
                terminals.add(chain[-1])
                for key in chain:
                    nodes[key]["sites"].append(len(sites) - 1)

    for key, node in nodes.items():
        node["depth"] = nodes[node["parents"][0]]["depth"] + 1 if node["parents"] else 0
        consumers = {(sites[i]["trajectory"], sites[i]["pipeline"]) for i in node["sites"]}
        node["pipeline_count"] = len(consumers)
        node["fanout"] = len(children[key])
        node["terminal"] = key in terminals
        node["materialize"] = "cse" in passes and (
            "fuse" not in passes or key in terminals or node["fanout"] > 1)
        if "cse" not in passes:
            node["decision"] = "Reuse disabled"
        elif not node["materialize"]:
            node["decision"] = "Fuse into the downstream region"
        elif node["terminal"]:
            node["decision"] = "Consider a cache entry for this output"
        else:
            node["decision"] = "Consider a cache entry at this branch"

    policies = {}
    for site in sites:
        chain = site["nodes"]
        # Repeated reset_index(drop=True) and identical dropna calls are idempotent.
        elide = []
        for index, (left, right) in enumerate(zip(chain, chain[1:]), start=1):
            before, after = nodes[left], nodes[right]
            if ("deduplicate" in passes and after["operation"] in {"reset_index", "dropna"}
                    and before["operation"] == after["operation"] and before["arguments"] == after["arguments"]):
                elide.append(index)
        materialize = [nodes[key]["materialize"] for key in chain]
        for index in reversed(elide):
            materialize[index - 1] |= materialize[index]
        sample_index = []
        filter_fusions = {}
        for index, (left, right) in enumerate(zip(chain, chain[1:]), start=1):
            before, after = nodes[left], nodes[right]
            if ("sample_index" in passes and after["operation"] == "reset_index"
                    and before["operation"] == "sample" and not materialize[index - 1]
                    and before["fanout"] == 1 and not before["terminal"]):
                sample_index.append(index)
                after["physical_operator"] = "sample(ignore_index=True)"
            if (not materialize[index - 1] and before["fanout"] == 1 and not before["terminal"]
                    and before["arguments"].get("column") == after["arguments"].get("column")):
                pair = before["operation"], after["operation"]
                for rule, operations in FILTER_FUSIONS.items():
                    if rule in passes and operations == pair:
                        filter_fusions[str(index)] = rule
                        after["physical_operator"] = rule

        cow_filter = [index for index, key in enumerate(chain)
                      if "cow_filter" in passes and nodes[key]["operation"] in {"filter_positive", "filter_notna"}]
        pipeline_policies = policies.setdefault(site["trajectory"], {}).setdefault(site["pipeline"], {})
        pipeline_policies[site["key"]] = {
            "materialize": materialize, "elide": elide, "sample_index": sample_index,
            "prune": "prune" in passes, "filter_fusions": filter_fusions, "cow_filter": cow_filter,
            "single_flight": [index for index, key in enumerate(chain)
                              if "single_flight" in passes and materialize[index]
                              and nodes[key]["pipeline_count"] > 1],
        }
        site["elide"] = elide
        site["sample_index"] = sample_index
        site["filter_fusions"] = filter_fusions
        site["cow_filter"] = cow_filter

    return {"kind": "operator_plan", "passes": list(passes), "nodes": list(nodes.values()), "sites": sites,
            "shared_nodes": sum(node["pipeline_count"] > 1 for node in nodes.values()),
            "shared_transforms": sum(node["pipeline_count"] > 1 and bool(node["parents"])
                                     for node in nodes.values()),
            "max_transform_consumers": max((node["pipeline_count"] for node in nodes.values()
                                            if node["parents"]), default=0),
            "regions": sum(len(site["nodes"]) > 1 for site in sites),
            "operator_occurrences": sum(len(site["nodes"]) for site in sites),
            "edges": sum(len(node["parents"]) for node in nodes.values()),
            "max_chain_length": max((node["depth"] + 1 for node in nodes.values()), default=0),
            "fused_nodes": sum(node["decision"].startswith("Fuse") for node in nodes.values()),
            "elided_operations": sum(len(site["elide"]) for site in sites),
            "sample_index_fusions": sum(len(site["sample_index"]) for site in sites),
            **{rule: sum(list(site["filter_fusions"].values()).count(rule) for site in sites)
               for rule in FILTER_FUSIONS},
            "cow_filter": sum(len(site["cow_filter"]) for site in sites), "policies": policies}


def attach_profile(graph, profile):
    """Estimate repeated exclusive work using each pipeline's measured per-call averages."""
    if not profile:
        return
    timed_operations = {
        "read_csv": "pandas.read_csv",
        "read_parquet": "pandas.read_parquet",
        "sample": "pandas.NDFrame.sample",
        "sample_rows": "pandas.NDFrame.sample",
        "sample_if_fraction": "pandas.NDFrame.sample",
        "sample_sorted_if_fraction": "numpy.random.Generator.choice",
    }
    timings = {}
    for pipeline in profile.get("pipelines", []):
        by_operation = defaultdict(lambda: [0.0, 0])
        for operation in pipeline.get("ops", []):
            total = by_operation[operation["op"]]
            total[0] += operation["excl_s"]
            total[1] += operation["calls"]
        timings[pipeline["pipeline_id"]] = by_operation
    estimated = 0.0
    profiled = 0
    for node in graph["nodes"]:
        operation = timed_operations.get(node["operation"])
        if operation is None:
            continue
        costs = []
        for index in node["sites"]:
            pipeline_id = graph["sites"][index]["pipeline"]
            timing = timings.get(pipeline_id, {}).get(operation)
            if timing and timing[1] > 0:
                costs.append(timing[0] / timing[1])
        if not costs:
            continue
        node["estimated_compute_s"] = sum(costs)
        node["estimated_repeat_s"] = max(0.0, sum(costs) - max(costs))
        estimated += node["estimated_repeat_s"]
        profiled += 1
    graph["profiled_nodes"] = profiled
    graph["estimated_repeat_s"] = estimated
