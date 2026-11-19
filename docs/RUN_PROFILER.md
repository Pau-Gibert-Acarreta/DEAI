# Running the profiler suite (teammate guide)

These steps reproduce the baseline workload analysis in
[`docs/reports/workload_analysis_2026-11.md`](reports/workload_analysis_2026-11.md) on your machine.
The commands are the same on Windows (PowerShell), macOS and Linux.

## 1. One-time setup

Install [git](https://git-scm.com/downloads) and [uv](https://docs.astral.sh/uv/getting-started/installation/).
Then:

```bash
git clone https://github.com/Pau-Gibert-Acarreta/DEAI.git
cd DEAI
uv sync
```

`uv sync` creates `.venv/` with the right Python and all dependencies. Run **every command from
this repo root**. If you get `No module named 'deai'`, you are in the wrong folder.

## 2. Put the data in place (about 9.5 GB, gitignored)

Download links are in [README.md](../README.md). Afterwards the folders must look like this:

| trajectory | required files | size |
|---|---|---|
| `spaceship_titanic_students/input/` | `train.csv`, `test.csv`, `sample_submission.csv` | 1 MB |
| `house_price_students/input/` | `price_paid_records.csv` | 2.4 GB |
| `nyc_housing_students/input/` | `lake/`, `test_entities.parquet`, `sample_submission.parquet`, ... (unzip `nyc_housing_input_v1.zip` into `nyc_housing_students/`) | 1.7 GB |
| `nyc_taxi_students/input/` | `train.csv`, `test.csv`, `sample_submission.csv` | 5.7 GB |

The suite only runs trajectories that have an `input/` folder, so you can start with just spaceship.

## 3. Quick check (about 1 minute)

```bash
uv run pytest -q
uv run python -m deai.profiling run spaceship_titanic_students --steps 1
```

The second command prints a stage summary and the path of its report.

## 4. The full run

This is the exact command behind the November baseline:

```bash
uv run python -m deai.profiling suite --fingerprint-data --quiet --env TAXI_READ_ROWS=300000
```

- **Run time:** on Pau's laptop (i7-1255U, 16 GB) it took about 1.8 h: taxi ≈ 54 min,
  nyc_housing ≈ 33 min, house_price ≈ 16 min, spaceship ≈ 3 min.
- **Memory:** nyc_housing needs about 9 GB of RAM and house_price about 7 GB, so close other heavy apps.
- **Sleep:** keep the laptop plugged in and stop it from sleeping during the run.
- **Taxi size:** `--env TAXI_READ_ROWS=300000` shrinks taxi to 10 % of the course default (otherwise
  about 9 h). Leave it out only if you want the full workload.
- **Subsets:** to run only some trajectories, add
  `--trajectories spaceship_titanic_students,house_price_students`.
- **More reliable numbers:** add `--repeat 3` (3× longer) to get medians.

## 5. Results and sharing them

Everything goes to `profiles/suite_<timestamp>/` (gitignored):

- `compare.md`: one row per trajectory (total time, peak RAM, stage shares, best score).
- `<trajectory>/summary.md`: the full report (stages, hot operations, reuse, parallelism).
- `<trajectory>/profile.json` + CSVs: raw data for your own analysis.

To add your machine to the comparison, copy `compare.md` and the `summary.md` files into
`docs/reports/` as `<trajectory>__<your-name>-<machine>__<date>.md`, the way the existing reports
are named. Then open a PR from a `<name>/<topic>` branch into `main` of the private DEAI repo.
To build one table across machines, collect everyone's `profile.json` files and run:

```bash
uv run python -m deai.profiling compare path/to/*/profile.json --out docs/reports/compare_all.md
```

Never push to the course repo (`e-strauss/deai-pro`). `upstream` has pushing disabled for that reason.
