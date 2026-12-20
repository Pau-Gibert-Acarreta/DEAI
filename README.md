# DEAI pro

Each `*_students/` folder holds one fixed trajectory of ML pipelines. `pipeline_X_y.py` is
variant `y` of step `X`. The variants of a step are independent of each other, and
`trajectory.json` lists the steps and the pipelines in each one.

Run a whole trajectory from the repository root:

```bash
python run_trajectory.py spaceship_titanic_students
python run_trajectory.py house_price_students
python run_trajectory.py nyc_housing_students
python run_trajectory.py nyc_taxi_students
```

The runner runs each pipeline inside its competition folder, so the pipelines can find `input/`.
It writes the ranking to `<folder>/results/summary.json`. To run a single pipeline, run it
from its folder (e.g. `cd house_price_students && python pipeline_1_1.py`).

## Quick start

From the repository root, install the locked dependencies with Python 3.12 or
newer. If needed, install uv with `python -m pip install uv`.

```bash
uv sync --locked
uv run --locked python check_dag.py
```

The check uses generated inputs to verify the combined optimizer and DAG. It
prints a path to an interactive HTML report for each of the eight trajectories.
With the environment activated, use `python check_dag.py`.

| Task | Command |
|---|---|
| See reuse and timing on generated data | `uv run python tests/manual/test_dag_demo.py` |
| Inspect the Elo sampling DAG | `python tests/manual/test_elo_dag.py` |
| Inspect Home Credit's proposed DAG without data | `uv run python tests/manual/test_home_credit_dag.py` |
| Inspect which optimizer rules are enabled | `uv run python -m deai.optimize plan home_credit_students --enable dag` |
| Audit all eight trajectories and open their HTML reports | `uv run python check_dag.py --all-trajectories` |

The [trajectory results](docs/trajectory-results/README.md) include all eight DAG snapshots and the performance PDF.

## Run the optimizer on competition data

Put the data in the trajectory's expected location. Home Credit and the two TPS
trajectories have setup instructions in the [trajectory guide](trajectories/README.md).
The other datasets are described below.

For a reproducible comparison, run the same pipeline selection and sampling
settings for both configurations. This example uses one Home Credit pipeline.

```bash
uv run python -m deai.optimize run home_credit_students --config baseline \
  --pipelines pipeline_1_1 --out runs/home-credit-baseline
uv run python -m deai.optimize run home_credit_students --enable dag \
  --pipelines pipeline_1_1 --baseline runs/home-credit-baseline/results.json \
  --out runs/home-credit-dag
```

Open `runs/home-credit-dag/dag.html` to see the static plan and observed reuse.
To see cross-pipeline reuse, run several pipelines with matching inputs by
omitting the pipeline filter from both commands. The
[optimizer guide](docs/OPTIMIZER.md) explains the rules, cache criteria, and
experiment options.

To benchmark every trajectory on installed competition data with the baseline and
combined optimizer, omit the trajectory names. The runner keeps the trajectories'
configured sampling settings and saves separate logs, metrics, and DAG viewers.

```bash
python scripts/benchmark_trajectories.py --out runs/competition-benchmark
python scripts/trajectory_benchmark_report.py runs/competition-benchmark/index.html runs/competition-benchmark
```

Open `runs/competition-benchmark/index.html` to compare completed runs. To run a
subset, pass one or more trajectory folder names before `--out`.

## Elo Merchant Category Recommendation

Prepare the Parquet lake using the [trajectory guide](trajectories/README.md#elo-merchant-category-recommendation).
Run the audit without competition data, or benchmark the installed lake with
the baseline and combined optimizer.

```bash
python tests/manual/test_elo_dag.py
python scripts/benchmark_trajectories.py elo_students --out runs/elo-benchmark
```

The benchmark uses the sampling fraction and seed in `elo_students/settings.py`.
Open `runs/elo-benchmark/elo_students/combined/dag.html` for the runtime graph.

## Spaceship Titanic

Download the data from the [Kaggle competition data page](https://www.kaggle.com/competitions/spaceship-titanic/data): sign in, accept the competition rules, and click **Download All**.

From the repository root, unzip the downloaded archive into the competition's `input/` folder:

```bash
mkdir -p spaceship_titanic_students/input
unzip ~/Downloads/spaceship-titanic.zip -d spaceship_titanic_students/input
```

Adjust the archive path if needed. The CSV files should sit directly inside `spaceship_titanic_students/input/` (`train.csv`, `test.csv`, and `sample_submission.csv`).

## UK house prices

The pipelines read HM Land Registry Price Paid Data as a single file, `price_paid_records.csv`
(about 2.4 GB, 22.5M sales from 1995 to mid-2017), from the
[UK Housing Prices Paid](https://www.kaggle.com/datasets/hm-land-registry/uk-housing-prices-paid)
dataset on Kaggle. From the repository root, download it (a 731 MB zip, no Kaggle login needed)
and unzip it into the competition's `input/` folder:

```bash
curl -L -o uk-housing-prices-paid.zip \
  https://www.kaggle.com/api/v1/datasets/download/hm-land-registry/uk-housing-prices-paid
mkdir -p house_price_students/input
unzip uk-housing-prices-paid.zip -d house_price_students/input
rm uk-housing-prices-paid.zip
```

The file should then sit at `house_price_students/input/price_paid_records.csv`. Use this
Kaggle file, not the gov.uk `pp-complete.csv`: that one has no header row and different columns.

Each pipeline reads the whole file, takes a seeded random sample of 2,000,000 rows (the
same rows every time), keeps the sales up to the end of 2016, and reports its RMSE on
log10(price) for the 2016 sales. All pipelines run on CPU only and need about 7 GB of RAM.

## NYC housing violations

The [NYC trajectory](nyc_housing_students/README.md) contains 20 pipelines, one
per step, using the original full data lake and the same small LightGBM model.
Each pipeline uses seeded pandas row sampling immediately after reading each table.
[settings.py](nyc_housing_students/settings.py) controls the shared fraction
(default 0.2) and seed (default 42). You can increase the fraction up to
1.0 to exercise your system on larger workloads.

Download [nyc_housing_input_v1.zip](https://tubcloud.tu-berlin.de/s/e93EEGQmpt6Dfji) from tubCloud and extract it
into `nyc_housing_students/`. It contains the original `input/` folder.
Then run:

```bash
unzip ~/Downloads/nyc_housing_input_v1.zip -d nyc_housing_students
NYC_SAMPLE_FRACTION=0.2 uv run python run_trajectory.py nyc_housing_students
```

See the trajectory's README for external data paths and other fractions.

## NYC taxi fares

The [taxi trajectory](nyc_taxi_students/README.md) contains 20 pipelines across
seven steps, with independent variants within each step. It uses scikit-learn
Random Forest, Extra Trees, and voting regressors, with skrub preprocessing
in ten pipelines. Each pipeline reports mean RMSE from seeded five-fold
cross-validation.

Download the original files from the
[New York City Taxi Fare Prediction competition](https://www.kaggle.com/competitions/new-york-city-taxi-fare-prediction/data)
and extract them into `nyc_taxi_students/input/`. By default, each pipeline
reads the first 3,000,000 training rows and takes a seeded 20% pandas sample.
[settings.py](nyc_taxi_students/settings.py) controls the read limit and sampling
fraction.

```bash
uv sync
uv run python run_trajectory.py nyc_taxi_students
```

See the trajectory's README for setup instructions and workload controls.
