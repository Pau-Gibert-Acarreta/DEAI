# Trajectory hunt (owner: Doga)

Scripts and notes for collecting the 5 additional trajectories (MLE-bench competitions, agent runs,
conversion to the course format). Converted trajectories go to the repository root as
`<name>_students/` with a `trajectory.json` manifest, `pipeline_<step>_<variant>.py` files that print
`Final Validation Score: <float>`, and data instructions in the README (data itself is gitignored).

Acceptance checklist per trajectory: ≥ 20 pipelines, fixed metric, seeded validation (same folds for
all pipelines), two baseline runs with identical scores, and
`uv run python -m deai.profiling run <name>_students --repeat 2` passing.
