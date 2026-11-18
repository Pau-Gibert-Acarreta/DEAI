"""Trajectory manifest loading shared by every part of the system.

A trajectory folder (e.g. ``spaceship_titanic_students``) contains a
``trajectory.json`` manifest listing steps, and each step lists independent
pipeline variants (``pipeline_<step>_<variant>.py``).
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

# Every pipeline prints exactly one line with this prefix (course protocol).
SCORE_PREFIX = "Final Validation Score: "


@dataclass(frozen=True)
class PipelineRef:
    pipeline_id: str  # e.g. "pipeline_2_1"
    file: str  # file name relative to the trajectory folder
    step: int
    step_name: str
    variant_index: int  # position inside the step (0-based)


@dataclass
class Trajectory:
    name: str
    folder: Path
    manifest: dict
    steps: list[dict] = field(default_factory=list)

    @property
    def maximize(self) -> bool:
        return bool(self.manifest.get("evaluation", {}).get("maximize", True))

    @property
    def metric(self) -> str:
        return str(self.manifest.get("evaluation", {}).get("metric", "score"))

    def pipelines(self) -> list[PipelineRef]:
        refs = []
        for step in self.steps:
            for index, entry in enumerate(step["pipelines"]):
                file = extract_script_name(entry)
                refs.append(PipelineRef(Path(file).stem, file, int(step["step"]),
                                        str(step.get("name", "")), index))
        return refs

    def pipelines_by_step(self) -> dict[int, list[PipelineRef]]:
        grouped: dict[int, list[PipelineRef]] = {}
        for ref in self.pipelines():
            grouped.setdefault(ref.step, []).append(ref)
        return grouped


def load_trajectory(folder: str | Path) -> Trajectory:
    folder = Path(folder).resolve()
    manifest_path = folder / "trajectory.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"{manifest_path} not found; is {folder.name} a trajectory folder?")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    steps = sorted(manifest["steps"], key=lambda s: int(s["step"]))
    return Trajectory(manifest.get("name", folder.name), folder, manifest, steps)


def extract_script_name(entry) -> str:
    """Return the pipeline file name of a manifest entry.

    The course schema is ``{"file": "pipeline_1_1.py", ...}``; bare strings are
    accepted for hand-written manifests.
    """
    if isinstance(entry, str):
        name = entry
    elif isinstance(entry, dict) and isinstance(entry.get("file"), str):
        name = entry["file"]
    else:
        raise ValueError(f"cannot find the pipeline file in manifest entry {entry!r}")
    return name if name.endswith(".py") else f"{name}.py"


def parse_score(line: str) -> float | None:
    """Parse ``Final Validation Score: <float>``; return None for other lines."""
    if not line.startswith(SCORE_PREFIX):
        return None
    try:
        return float(line[len(SCORE_PREFIX):].strip())
    except ValueError:
        return None
