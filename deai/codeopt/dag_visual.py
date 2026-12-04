"""Render a self-contained, offline viewer for the logical and observed DAGs."""

from __future__ import annotations

import json
from pathlib import Path


def write_viewer(path, plan, runtime=None, metrics=None):
    template = Path(__file__).with_name("dag_viewer.html").read_text(encoding="utf-8")
    payload = json.dumps({"plan": {k: v for k, v in plan.items() if k != "policies"},
                          "runtime": runtime, "metrics": metrics}, ensure_ascii=True)
    # A pipeline expression may contain literal HTML, including a closing script tag.
    payload = payload.replace("<", "\\u003c")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(template.replace("/* GRAPH_DATA */ null", payload), encoding="utf-8")
