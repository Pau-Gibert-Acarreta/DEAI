"""Dataset-free optimizer audit for one or more trajectory manifests."""

from __future__ import annotations

import ast
import json
from pathlib import Path

from deai.codeopt.dag_analysis import analyze
from deai.codeopt.dag_visual import write_viewer
from deai.codeopt.rewrite import RULE_ORDER, rewrite_source
from deai.codeopt.rules import DagRegions
from deai.common.trajectory import load_trajectory


def audit(paths, out: Path, smoke=False) -> int:
    out.mkdir(parents=True, exist_ok=True)
    trajectories = [load_trajectory(path) for path in dict.fromkeys(path.resolve() for path in paths)]
    results = []
    for trajectory in trajectories:
        target = out / trajectory.folder.name
        target.mkdir(exist_ok=True)
        graph = analyze([trajectory])
        (target / "dag-plan.json").write_text(json.dumps(graph, indent=2) + "\n", encoding="utf-8")
        write_viewer(target / "dag.html", graph)
        scripts, cases = [], []
        policies = graph["policies"].get(str(trajectory.folder), {})
        for ref in trajectory.pipelines():
            script = trajectory.folder / ref.file
            source = script.read_text(encoding="utf-8")
            compile(source, str(script), "exec")
            rewritten, applied, errors = rewrite_source(source, script, RULE_ORDER)
            compile(rewritten, str(script), "exec")

            tree = ast.parse(source)
            extractor = DagRegions(tree)
            reads = [node for node in ast.walk(tree) if extractor.is_read(node)]
            extractor.apply(tree)
            if smoke:
                candidates = extractor.regions + [(read, []) for read in reads
                                                   if (read.lineno, read.col_offset) not in extractor.claimed_reads]
                for read, ops in candidates:
                    site = f"{read.lineno}:{read.col_offset}"
                    cases.append((ref.pipeline_id, read, ops, policies[ref.pipeline_id][site]))
            expected = [line for line, _col in extractor.claimed_reads]
            if sorted(applied.get("dag", [])) != sorted(expected):
                errors["dag_sites"] = "DAG discovery and the combined rewrite disagree"
            scripts.append({"pipeline": ref.pipeline_id, "rules": applied, "errors": errors})
        results.append({"trajectory": trajectory.folder.name, "pipelines": len(scripts), "regions": graph["regions"],
                        "shared_nodes": graph["shared_nodes"], "shared_transforms": graph["shared_transforms"],
                        "errors": sum(bool(script["errors"]) for script in scripts), "scripts": scripts})
        if smoke:
            from deai.optimize.dag_smoke import compare_regions

            fixtures = compare_regions(trajectory, cases)
            results[-1]["preprocessing_smoke"] = fixtures
            results[-1]["errors"] += len(fixtures["errors"])
    report = {"trajectories": results, "pipelines": sum(r["pipelines"] for r in results),
              "errors": sum(r["errors"] for r in results), "scope": "source compilation and optimizer rewrite"}
    (out / "audit.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"Audited {report['pipelines']} pipelines across {len(results)} trajectories. "
          f"{report['errors']} errors. Reports in {out}")
    return int(bool(report["errors"]))
