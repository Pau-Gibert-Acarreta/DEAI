# Curated profiling reports

Commit `summary.md` files (and comparison tables) worth citing here, named
`<trajectory>__<host>__<date>.md`. Raw `profiles/` output stays local (gitignored).

To produce your own and add them here, follow [../RUN_PROFILER.md](../RUN_PROFILER.md).

## Index

- [workload_analysis_2026-11.md](workload_analysis_2026-11.md) — baseline stage breakdown, reuse and
  parallelism analysis of all four trajectories (answers the Presentation 1 feedback).
- `*__pau-laptop__2026-11-18.md` — per-trajectory summaries and the comparison table behind it
  (Windows, i7-1255U, 16 GB; taxi with `TAXI_READ_ROWS=300000`).
