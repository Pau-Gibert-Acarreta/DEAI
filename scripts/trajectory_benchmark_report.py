"""Generate an HTML report directly from saved deai.optimize run results."""

import argparse
from html import escape
import json
import os
from pathlib import Path


def comparison_note(summary):
    """Describe the next benchmark from the observed outcome and counters."""
    if summary["failed"] or summary.get("score_parity") is False:
        return "Resolve failed runs or score differences before comparing timings."
    speedup = summary.get("speedup")
    if summary.get("score_parity") is not True or speedup is None:
        return ""
    if summary.get("rollbacks"):
        return "Inspect rolled-back variants before attributing the runtime change."
    if speedup > 1:
        return ""
    dag = summary.get("dag")
    if dag is None:
        return "Profile the slowest pipelines and compare each enabled optimizer separately."
    if dag.get("cache_hits") == 0:
        return "Test the same optimizer without DAG caching and check whether any shared node is worth storing."
    return "Compare against the same optimizer without DAG reuse, then inspect cache write and reload costs."


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("runs", type=Path, nargs="+")
    args = parser.parse_args()
    output = args.output.resolve()
    rows = []
    for run in args.runs:
        for path in sorted(run.rglob("results.json")):
            try:
                result = json.loads(path.read_text())
                summary = result["summary"]
            except (OSError, ValueError, KeyError):
                continue
            relative = path.relative_to(run)
            label = escape(f"{run.name} / {relative.parent}")
            href = escape(os.path.relpath(path.resolve(), output.parent), quote=True)
            graph = path.with_name("dag.html")
            graph_link = ""
            if graph.is_file():
                graph_href = escape(os.path.relpath(graph.resolve(), output.parent), quote=True)
                graph_link = f' · <a href="{graph_href}">DAG</a>'
            seconds = summary["total_wall_s"]
            speedup = (summary.get("speedup") if not summary["failed"]
                       and summary.get("score_parity") is True else None)
            parity = summary.get("score_parity")
            parity_label = {True: "Passed", False: "Failed", None: "Baseline or pending comparison"}
            rules = ", ".join(f"{key} × {count}" for key, count in sorted(summary.get("rules_applied", {}).items()))
            dag = summary.get("dag", {})
            hits = dag.get("cache_hits", "—")
            reads_skipped = dag.get("read_dependencies_skipped", "—")
            rows.append((seconds, label, href, graph_link, summary["pipelines"], summary["failed"],
                         f"{speedup:.2f}×" if speedup is not None else "—",
                         parity_label.get(parity, str(parity)), summary.get("rollbacks", "—"),
                         hits, reads_skipped, escape(rules), escape(comparison_note(summary))))
    maximum = max((row[0] for row in rows), default=1) or 1
    body = "".join(
        f'<tr><td><a href="{href}">{label}</a>{graph}</td>'
        f'<td><div class="bar" style="width:{100 * seconds / maximum:.2f}%"></div>{seconds:.1f} s</td>'
        f'<td>{count - failed}/{count}</td><td>{speedup}</td><td>{parity}</td>'
        f'<td>{rollbacks}</td><td>{hits}</td><td>{skipped}</td><td>{rules}</td><td>{note}</td></tr>'
        for seconds, label, href, graph, count, failed, speedup, parity, rollbacks, hits, skipped, rules, note in rows
    )
    links = {
        "queue.log": "Local queue log",
        "shared-dag-nodes.png": "Shared nodes across all trajectories",
        "nyc-housing-runtime.jpg": "NYC Housing runtime figure",
        "all-trajectory-runtime.jpg": "Runtime figure across all trajectories",
    }
    available_links = " · ".join(f'<a href="{name}">{label}</a>'
                                 for name, label in links.items() if output.with_name(name).is_file())
    temporary = output.with_suffix(".tmp")
    temporary.write_text(f"""<!doctype html>
<html lang="en"><meta charset="utf-8"><meta http-equiv="refresh" content="30">
<title>Trajectory benchmark results</title>
<style>
body {{margin: 2rem auto; max-width: 90rem; padding: 0 1rem; font: 16px system-ui; color: #162a3b}}
table {{border-collapse: collapse; width: 100%; text-align: left}}
th, td {{padding: .6rem; border-bottom: 1px solid #d5dfe6}}
.bar {{height: .45rem; background: #2874a0; border-radius: .2rem}}
a {{color: #155e85}}
</style>
<h1>Trajectory benchmark results</h1>
<p>Wall time and score parity from completed runs. The page refreshes every 30 seconds.</p>
<nav>{available_links}</nav>
<table><thead><tr><th>Run</th><th>Wall time</th><th>Pipelines passed</th><th>Speedup</th>
<th>Score parity</th><th>Rollbacks</th><th>DAG hits</th><th>Reads skipped</th><th>Rules applied</th><th>Follow-up</th></tr></thead><tbody>{body}</tbody></table>
</html>
""")
    temporary.replace(output)


if __name__ == "__main__":
    main()
