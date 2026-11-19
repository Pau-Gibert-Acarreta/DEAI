# First optimizer results (Nov 19, 2026)

Machine: i7-1255U laptop, 16 GB. **It was running on battery** (CPU capped at about 1.5 GHz, which
showed up only afterwards), so run-to-run noise is large: the same housing pipeline took 57–99 s
across runs. The speedups below are compared with a baseline run **through the same harness in the
same session** (`--config baseline`, one fresh process per pipeline, like `run_trajectory.py`).
They must be repeated on mains power before they are quoted. Score parity does not depend on noise
and is the solid result here.

Baseline per-pipeline runtimes in run order: [baseline_pipelines_2026-11.md](baseline_pipelines_2026-11.md).

| trajectory (scope) | selected by the planner | baseline | optimized | speedup | scores |
|---|---|---|---|---|---|
| spaceship_titanic (all 25) | R1, R4, warm, parallel (4 workers × 3 threads) | 196.1 s | **60.1 s** | **3.27×** (2.81× vs the profiler run) | 25/25 identical, ranking preserved |
| nyc_taxi (step 1, 3 pipelines, `TAXI_READ_ROWS=300000`) | R1, R6, parallel (2 × 6) | 490.5 s | **90.6 s** | **5.42×** (3.27× vs the profiler run) | 3/3 identical |
| nyc_housing (steps 1–6) | R2, R3, R4, R6, cache, warm (1 worker: 9 GB per pipeline) | 244.3 s | 263.1 s | 0.93× | identical **after 2 rollbacks** (R2 bug, fixed since; see below) |
| house_price (steps 1–3) | R4, R6, cache, warm (1 worker: 6.4 GB per pipeline) | 316.0 s | 314.6 s | 1.00× | 7/7 identical |
| house_price + R7 Polars (steps 1–3) | as above + R7 | 316.0 s | 629.4 s | 0.50× | 7/7 identical |

Optimizer overhead (analysis + rewrite) was 0.5–4 s per run (≤ 5 %). Rollback re-runs count as
overhead: 138 s in the housing run.

## What we learned

- **Intra- and inter-pipeline parallelism are the big, robust wins.** Taxi is single-threaded
  forest fitting: R1 gives each fit 6 threads, two pipelines run at once, and the planner chose
  2 × 6 over 3 × 4 from the projected makespan. Spaceship is dominated by start-up and imports:
  warm workers plus 4 parallel workers.
- **Validation and rollback caught a real bug.** R2, the fused read+sample, changed two housing
  scores. There were two causes: (1) pandas turns an integer column into float64 if the *full*
  column has nulls, while the sample had none; (2) Arrow's `take` overflowed on a > 2 GB string
  column, and the pipeline swallowed the error and dropped the complaints table. The rollback re-ran
  both pipelines unoptimized, so the final scores were correct. Both causes are fixed (null-aware
  dtypes, chunked `take`, fallback on any error) and covered by tests. After the fix R2 is exact,
  but it showed no measurable pipeline-level gain within today's noise (steps 5–6: 204.6 s vs 192.9 s).
- **Read cache:** house_price re-reads the same 2.4 GB CSV in every pipeline (71 % cache hits), but
  loading the 4 GB Arrow entry (2.2–3.7 s) was no faster than pandas' own CSV read (about 3 s). The
  cache now admits an entry only if loading it takes < 60 % of the original read, so it switches
  itself off for such files without any file-specific rule.
- **Pandas → Polars (R7), tested as requested:** results were identical (verified against pandas),
  but `polars.read_csv(...).to_pandas()` took 119 s for the 2.4 GB CSV against 16 s for pandas 3.1. The
  cost is the full-file schema inference needed for identical dtypes plus the conversion back to
  pandas. R7 therefore stays off unless requested; a full Polars rewrite of the pandas code would be
  needed to profit, which is an LLM-scale rewrite.
- **R4 (dict map)** fired 98–111 times per house_price pipeline. Its gain is within today's noise.

## Next steps

1. Repeat all four trajectories in full on mains power, `--repeat`-style (3 runs each), auto vs
   baseline, plus leave-one-out ablations (`--disable X`).
2. Housing: R2 and R3 are exact now; measure them properly. The untraced plain-pandas script time
   (about 540 s) remains the largest target (LLM-assisted rewriting, profile with `--deep`).
3. Feed the measured rule gains back into the planner's thresholds; e.g. R2 is not worth selecting
   if its gain stays at zero.
