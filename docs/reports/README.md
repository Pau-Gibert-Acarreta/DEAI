# Curated profiling reports

Commit `summary.md` files (and comparison tables) worth citing here, named
`<trajectory>__<host>__<date>.md`. Raw `profiles/` output stays local (gitignored).

To produce your own and add them here, follow [../RUN_PROFILER.md](../RUN_PROFILER.md).

## Index

- [workload_analysis_2026-11.md](workload_analysis_2026-11.md) — baseline stage breakdown, reuse and
  parallelism analysis of all four trajectories (answers the Presentation 1 feedback).
- [codeopt_analysis_2026-11.md](codeopt_analysis_2026-11.md) — per-trajectory code-level
  optimization candidates (benchmarked, bit-identical) and the workload-aware rule selection design.
- [baseline_pipelines_2026-11.md](baseline_pipelines_2026-11.md) — every pipeline's runtime breakdown
  in execution order (baseline).
- [optimizer_first_results_2026-11.md](optimizer_first_results_2026-11.md) — first optimizer runs
  (score parity, speedups, the R2 bug caught by rollback, Polars test).
- `*__pau-laptop__2026-11-18.md` — per-trajectory summaries and the comparison table behind it
  (Windows, i7-1255U, 16 GB; taxi with `TAXI_READ_ROWS=300000`).
