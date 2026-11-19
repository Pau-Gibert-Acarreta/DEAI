# Code-level optimization: analysis of the baseline profiles (Nov 2026)

Input: the baseline suite run (`profiles/suite_20261118-173000`, see
[workload_analysis_2026-11.md](workload_analysis_2026-11.md)). That run executed the **original,
unmodified** pipelines. The only extra cost was the profiler's instrumentation (0–1.8 % overhead). The
official `T_baseline` should come from `run_trajectory.py` or `--no-hooks`.

Scope follows the course slides (L2 p. 8–9: library substitution, rewriting/pushdown, specialization,
intra-operator parallelism, efficient data representation, adaptive execution) and our Presentation 1
plan: deterministic rules first, LLM only when the expected gain pays for it, validate and roll back.

## 1. Rule candidates and micro-benchmarks

Each candidate was checked on this laptop (i7-1255U, 10 cores / 12 threads) for **bit-identical
results** and speed. Data: the real NYC violations table (7.8M rows) or synthetic data of the size
seen in the profiles (2M rows / 60k×30 forest).

| id | rule (generic pattern) | measured | identical? |
|---|---|---|---|
| R1 | **Thread budget for tree ensembles:** set `n_jobs` on `fit` of RandomForest/ExtraTrees (and skrub encoders), restore `n_jobs=1` before `predict` | forest fit 93.2 s → 22.0 s (**4.2×**) | fit: yes (all trees equal). Parallel `predict` differs by 5e-15 (summation order), so predict stays serial |
| R2 | **Fuse read + sample:** `pd.read_parquet(p, cols).sample(frac/n, random_state=s)` → read Arrow table, `take` the same positions (`RandomState(s).choice`), then convert only the sample | 5.70 s → 3.33 s (**1.7×**) on violations | yes (values, dtypes, index) |
| R3a | `x.astype(str).str.lower().str.contains(p)` → `x.str.contains(p, case=False)` | **2.6×** | yes on this data; Unicode case folding can differ, so the result is validated per pipeline |
| R3b | Repeated `s.str.upper()` / `.str.lower()` on the same column → compute once (CSE) | **1.6×** | yes |
| R4 | `s.map(dict)` on a string column → factorize once, map the unique values, gather by codes (cache the codes when the column is mapped repeatedly) | **3.2×**, **18×** per map when the codes are reused | yes |
| R5 | Row-wise `DataFrame.apply(lambda row: …)` / per-row `to_numeric` → vectorized column ops | not measured (needs an LLM or a hand-written rule per lambda) | must be validated |
| R6 | Drop unused heavy imports (AST: imported name never referenced) | ≈0.2–0.5 s per import | yes |

Library substitution (Pandas → Polars) was not adopted as a rule. pandas 3.1 already stores strings as
Arrow (`str` dtype, pyarrow 26), so most of the gain is already available inside pandas. Polars is
also not installed. R2 to R4 get the Arrow speed without changing the library or the output types.

## 2. Per-trajectory summary and what the rules would do

Baseline totals are from the suite run (taxi with `TAXI_READ_ROWS=300000`). The savings are
**estimates**: the measured rule speedup from §1, applied to the time the profile attributes to the
matching operations.

### spaceship_titanic (169 s, 25 pipelines, 0.2 GB)
- **Where the time goes:**
  - imports + startup 44 % (252 imports, all of them used)
  - training 35 % (RandomForest fit 17 %, single-threaded; HistGB 8 %, already threaded)
  - preprocessing 16 % (row-wise `apply` 2.7 %, 316k per-row `to_numeric` calls 2.2 %)
- **Code-level:** R1 on the forests saves about 15 s, but each fit lasts only about 1 s, so thread
  start-up eats part of the gain. R5 would save at most about 10 s, which is less than an LLM call
  costs.
- **Expected:** about 1.1× from code-level rules. The big lever here is the warm worker
  (Samar, −38 %), not code.

### nyc_housing (1986 s, 20 pipelines, one per step, 9.2 GB)
- **Where the time goes:** preprocessing 83 %, of which:
  - `DataFrame.sample` 21 % (387 calls, each sampling a fully read table)
  - `str.contains` 14 % and `str.upper` 4.6 %
  - `to_numeric` 3.9 %, `isin` 3.1 %, `groupby.size` 2.8 %, `Series.map` 1.9 %
  - `read_parquet` 9.4 %
  - about 540 s of untraced script time (plain pandas)
- **Code-level:**
  - R2 on every read → sample pair: about −250 s
  - R3a/R3b on the string scans (`s_up = ...upper()` then 3× `contains`; `.lower().str.contains(...)`): about −120 s
  - R4 on the maps: about −25 s
  - R6 (scipy and sklearn imported but unused in 20 and 31 places): about −5 s
- **Expected:** about 1.25×. With one pipeline per step there is no inter-pipeline parallelism, so
  code-level rules and caching (read reuse) are the only levers. The remaining untraced script time
  is the best LLM candidate (find it with `--deep`).

### nyc_taxi (3229 s at 300k rows, 20 pipelines, 0.3 GB)
- **Where the time goes:** RandomForest fit 94.8 % (110 fits, all `n_jobs=1`, CPU/wall 0.98).
  Everything else is under 3 %.
- **Code-level:** R1 saves about 2330 s.
- **Expected:** about **3.6×** at 300k rows. At the 3M-row default the forest share grows, so the
  gain does too. Scores stay bit-identical because predict stays serial.

### house_price (944 s, 19 pipelines, 6.5 GB)
- **Where the time goes:**
  - training 49 % (LightGBM 29 %, XGBoost 11 %, CatBoost 10 %, all already multithreaded at CPU/wall 8.5–9.2)
  - `Series.map` 14 % (2399 dict maps on district/town keys)
  - `sample` 6.5 % + `read_csv` 6.0 %
  - groupby median/sum 3.4 %
- **Code-level:**
  - R4 with cached codes: about −90 to −120 s
  - an R2 variant for `read_csv` + `sample(n=2M)`: about −40 s, but only after a dtype-equivalence check, because a CSV is parsed differently from parquet
  - R1 does not apply, since training is already threaded
- **Expected:** about 1.15×.

**Code-level total:** 6328 s → about 3400 s (≈1.8×), almost all from taxi. This is why caching and
parallelism (Samar) and code rules have to be combined. Each one wins on a different trajectory.

## 3. One rulebook, workload-aware selection (no per-dataset strategies)

The optimizer must not contain "if dataset == taxi". The same rulebook runs on every trajectory. Each
rule declares *when it pays off* in terms of workload features. The analyzer measures those features
cheaply and keeps only the rules whose expected net gain is positive. Different trajectories then get
different rule sets for measurable reasons.

### 3.1 Each rule is a small record

| field | example for R1 (thread budget) |
|---|---|
| static precondition (AST) | an estimator with an `n_jobs` parameter is constructed; `predict` can be rewritten to run with `n_jobs=1` |
| workload trigger (from features) | the op's share of wall time ≥ τ (e.g. 5 %), op CPU/wall < 1.5 (not threaded yet), mean call time ≥ 0.5 s (amortizes thread start-up) |
| gain model | `saved ≈ op_time × (1 − 1/min(n_estimators, threads_available))` × an efficiency factor (calibrated: 4.2/10 here) |
| cost | rewrite ≈ 0 + validation (one score-parity check) + risk class (deterministic / validated / LLM) |
| conflicts | consumes cores, so it shares the core budget with inter-pipeline workers |

### 3.2 Where the features come from (cheap, so overhead stays small)

1. **Static, free:** AST patterns and call graph, plus the existing `static_reuse` analysis (94–98 %
   shared statements). This tells which rules *could* apply.
2. **Data metadata, free:** file sizes, parquet row counts and columns, the env knobs (`TAXI_READ_ROWS`, ...).
   This gives the *expected workload size*, e.g. rows that reach `fit`.
3. **Online profile of the first pipeline(s):** run step 1 with the hooks (≈1 % overhead) to get
   per-op time, calls and CPU/wall. Because variants share almost all of their code, step-1
   per-op costs predict later steps. As each pipeline finishes, its profile updates the estimates
   (adaptive execution, slide L2 p. 9).
4. **Scaling with workload size:** cost per op ≈ a × rows^b (fit from the probe and metadata). This
   lets the analyzer decide for a larger workload than the one profiled. For example, at 3M taxi rows
   the forest share rises and R1 stays selected; on spaceship (8.7k rows) every fit stays under 1 s, so
   R1 is skipped.

### 3.3 Decision rule

```
for each rule r whose static precondition matches:
    gain_r = gain_model(r, features)                      # seconds saved over the remaining pipelines
    cost_r = rewrite_time + validation_time + (LLM latency + tokens if r is LLM-based)
    select r if gain_r − cost_r > margin and r's trigger holds
resolve conflicts with a shared core/memory budget:
    workers  w = min(pipelines per step, cores, floor(free RAM / peak RSS per pipeline))
    threads  t = max(1, cores // w)  -> passed to R1 and to the library thread caps
validate every rewritten pipeline (score parity, ranking); roll back the rule on mismatch
```

### 3.4 What the same rulebook selects on the four trajectories

| trajectory | R1 threads | R2 read+sample | R3 strings | R4 map | R5 LLM | R6 imports | core budget (w × t) |
|---|---|---|---|---|---|---|---|
| spaceship | marginal (fits ≈1 s) | no (reads are tiny) | no | no (1 %) | **skip**: gain < LLM cost | no-op | 3 × 4: parallel workers win |
| nyc_housing | no (no forests) | **yes** (21 % + 9 %) | **yes** (18 %) | yes | candidate for residual script time | yes | 1 × 12, but preprocessing is single-threaded |
| nyc_taxi | **yes** (95 %) | no (reads 0.1 %) | no | no | no | yes | 3 × 4 = 12 cores |
| house_price | no (already threaded) | yes if dtypes match | small | **yes** (14 %) | no | yes | 2 × 6 (RAM: 6.5 GB per pipeline) |

This is the "workload-dependent choice" challenge from Presentation 1, solved with one mechanism.
It is also an evaluation result in itself: the ablation (incremental stacking + leave-one-out) should
show that each rule helps exactly where its trigger fired, and that an always-on configuration is not
better.

## 4. Proposed implementation order (Pau, `deai/codeopt/`)

1. **R1 thread budget:** largest gain (taxi 3.6×), simplest rewrite (AST: `n_jobs=1` → budget, plus
   `model.set_params(n_jobs=1)` before `predict`), already proven bit-identical.
2. **R2 read+sample fusion:** a drop-in helper plus an AST rewrite; identical output proven on real data.
3. **R4 dict map and R3 string CSE:** AST rewrites with per-pipeline validation.
4. **Analyzer:** feature extraction (static + metadata + step-1 probe) → gain model → selection,
   reusing `deai.profiling` for the probe.
5. **Validation harness** (with Doga): score parity + ranking per rewritten pipeline, automatic rollback.

Not code-level but required for the full picture: the warm worker (spaceship), read caching
(housing, house_price) and inter-pipeline scheduling (spaceship, taxi). These belong to Samar and share the
core/memory budget in §3.3.
