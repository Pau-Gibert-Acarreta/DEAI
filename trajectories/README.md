# Student trajectories

Two trajectories built from Kaggle Tabular Playground competitions. Each one is a sequence of
fixed ML pipelines grouped in steps (a barrier between steps, independent pipelines within a
step), with a `trajectory.json` in the same format as the other trajectories.

## TPS May 2022

The [TPS May 2022 trajectory](https://github.com/Pau-Gibert-Acarreta/DEAI/blob/trajectories/tps_may_students/) contains 20 pipelines in 6 steps, built on the
[Tabular Playground Series - May 2022](https://www.kaggle.com/competitions/tabular-playground-series-may-2022/data) data (binary classification, 900,000 training rows). The steps cover feature engineering on `f_27` with XGBoost, feature engineering on several columns with LightGBM, different models with heavy feature engineering, the number of leaves, the number of boosting rounds, and LightGBM on transformed inputs. Every pipeline scores pooled out-of-fold ROC AUC with a stratified 5-fold split (seed 42) and prints `Final Validation Score: ...`. Each pipeline samples the training rows with seeded pandas row sampling immediately after reading `train.csv`. [settings.py](https://github.com/Pau-Gibert-Acarreta/DEAI/blob/trajectories/tps_may_students/settings.py) controls the shared fraction (default 0.3) and seed (default 42). You can increase the fraction up to 1.0 to exercise your system on larger workloads.
Download the competition data from Kaggle (you need to accept the competition rules), and extract it into `tps_may_students/input/`. Only `train.csv` is used. Then run:

```
unzip ~/Downloads/tabular-playground-series-may-2022.zip -d tps_may_students/input
TPS_SAMPLE_FRACTION=0.3 uv run python run_trajectory.py tps_may_students
```

## TPS December 2021

The [TPS Dec 2021 trajectory](https://github.com/Pau-Gibert-Acarreta/DEAI/blob/trajectories/tps_dec_students/) contains N pipelines in M steps, built on the
[Tabular Playground Series - Dec 2021](https://www.kaggle.com/competitions/tabular-playground-series-dec-2021/data) data (multiclass forest cover type, 4,000,000 training rows). The steps cover logistic regression (regularization and penalty, depth of feature engineering), different tree-based models on the same engineered features, the number of members of a tree ensemble, and feature selection in front of LightGBM. Every pipeline scores pooled out-of-fold accuracy with a stratified 5-fold split (seed 42) and prints `Final Validation Score: ...`. Classes with fewer than 5 rows (class 5 has a single row) are dropped by the shared sampling helper, so six classes remain. [settings.py](https://github.com/Pau-Gibert-Acarreta/DEAI/blob/trajectories/tps_dec_students/settings.py) controls the shared fraction (default 0.2) and seed (default 42). 
Download the competition data from Kaggle (you need to accept the competition rules), and extract it into `tps_dec_students/input/`. Only `train.csv` is used. Then run:

```
unzip ~/Downloads/tabular-playground-series-dec-2021.zip -d tps_dec_students/input
TPS_DEC_SAMPLE_FRACTION=0.2 uv run python run_trajectory.py tps_dec_students
```

## How the pipelines were made
The pipelines were generated with AIDE (one agent run per step theme, using the same fixed protocol: stratified 5-fold, fixed seeds, one thread, no early stopping, no leakage). AIDE ran on a seeded random sample of the training rows to keep each of its steps fast: 30% of `train.csv` for TPS May 2022 and 5% for TPS Dec 2021. The pipelines were then selected and lightly edited by hand: early stopping and test-set prediction were removed, the shared sampling line (`sample_rows` from `settings.py`) was added, and leakage was fixed where found. Some pipelines inside a step are hand-made variants of one AIDE pipeline that change a single setting (for example the number of leaves, the number of rounds, or `k` of the feature selector). Scores on the full data or on a different fraction will therefore differ from the ones AIDE printed.


## Home Credit Default Risk

The [Home Credit trajectory](https://github.com/Pau-Gibert-Acarreta/DEAI/blob/trajectories/home_credit_students/) contains N pipelines in M steps, built on the
[Home Credit Default Risk](https://www.kaggle.com/competitions/home-credit-default-risk/data) data (binary default prediction, 307,511 applicants, seven related tables). The steps cover the number of joined tables and the depth of feature engineering, native categorical handling, different model families on aggregated features (scikit-learn gradient boosting, LightGBM, a neural network, an approximate-kernel logistic regression), rank-average ensembles of 4 and 7 members, and delinquency-streak features on a learned-weight ensemble. Every pipeline scores pooled out-of-fold ROC AUC with a stratified 5-fold split (seed 42) and prints `Final Validation Score: ...`. 

The data is a lake of seven tables, `input/lake/full/<table>/part-0.parquet`: `application_train`, `bureau`, `bureau_balance`, `previous_application`, `POS_CASH_balance`, `installments_payments` and `credit_card_balance`. The tables are not part of the repository. Download the competition files from Kaggle (you need to accept the competition rules) and extract them directly into `home_credit_students/input/`. That folder must contain the seven `<table>.csv` files and `HomeCredit_columns_description.csv`. Then build the lake with [build_lake_home_credit.py](https://github.com/Pau-Gibert-Acarreta/DEAI/blob/trajectories/trajectories/build_lake_home_credit.py), giving it the trajectory folder:

```
unzip ~/Downloads/home-credit-default-risk.zip -d home_credit_students/input
python trajectories/build_lake_home_credit.py home_credit_students
```

The script converts each CSV file into `input/lake/full/<table>/part-0.parquet` without changing any value, and writes a data dictionary to `input/lake/DATA_DICTIONARY.md`. [settings.py](https://github.com/Pau-Gibert-Acarreta/DEAI/blob/trajectories/home_credit_students/settings.py) controls the shared sample fraction (default 0.2, `HC_SAMPLE_FRACTION`), the sampling seed (default 42, `HC_SAMPLE_SEED`) and the data location (`HC_DATA_ROOT`, default `input/`). Set the fraction to 1 to use all applicants. Run:

```
HC_SAMPLE_FRACTION=0.2 uv run python run_trajectory.py home_credit_students
```
```

### Sampling

Every pipeline samples its own data right after reading it, so a pipeline stays self-contained:

- `application_train` is sampled by applicant (`frac=SAMPLE_FRACTION`, `random_state=SAMPLE_SEED`). The kept `SK_ID_CURR` values define the sample.
- `bureau`, `previous_application`, `POS_CASH_balance`, `installments_payments` and `credit_card_balance` are filtered to the kept applicants through `SK_ID_CURR`.
- `bureau_balance` has no `SK_ID_CURR`, so it is filtered through the kept `bureau` rows (`SK_ID_BUREAU`). This is why every pipeline reads `bureau` before `bureau_balance`.
- No other change is made to the data: no caching or other speed-ups are done while sampling.

The model seeds (`random_state=42`) are separate from the sampling seed, so changing `HC_SAMPLE_SEED` changes which applicants are used but not the model randomness. With a fraction of 1 the filters are skipped.

## How the pipelines were made

The pipelines were generated with AIDE in two runs. The first run asked the agent to increase the number of used tables step by step. The second run asked for diverse, independent pipelines (any library and model class, similar pipelines allowed, scripts up to 45 minutes). Both ran on an already sampled copy of the lake (20% of the applicants, to verify) to keep each step fast. The pipelines were then selected and edited by hand: hard-coded paths and per-pipeline thread settings were replaced by `settings.py` and the sampling lines described above, comments and progress prints were removed (only the final score print remains). Anything fitted across rows (imputers, scalers, encoders) sits inside the training fold. The remaining preprocessing is target-free (integer category codes, per-applicant aggregations).

Two points to keep in mind:

- The pipelines with a learned combination (the ensembles in the last step) learn their member weights from the out-of-fold predictions of earlier folds. This is weak indirect leakage, so those scores can be slightly optimistic. The other ensembles use equal weights.
- One ensemble has a wall-clock guard that drops its slowest member if the projected runtime is too long. At the default fraction it never triggers, so scores are reproducible. At fraction 1 it might.

## Elo Merchant Category Recommendation (in progress)

The Elo trajectory is built on the
[Elo Merchant Category Recommendation](https://www.kaggle.com/competitions/elo-merchant-category-recommendation/data) data. The task is to predict a loyalty score (a number) for each `card_id`, so unlike the other trajectories this is a **regression** task, scored with RMSE. The data is relational: one row per card in `train.csv` (with the target), and a log of purchases per card in two large transaction tables (`historical_transactions`, about 29 million rows, and `new_merchant_transactions`), plus a `merchants` table.

### Data setup

The data is not part of the repository. Download the competition files from Kaggle (you need to accept the competition rules) and unzip them. The lake is then built in two steps. It uses the same layout as the Home Credit lake, `lake/full/<table>/part-0.parquet`.

1. **Convert the CSV files to a parquet lake** (`trajectories/build_lake_elo.py`):

```
mkdir -p elo_students/input/lake
python trajectories/build_lake_elo.py <folder with the Kaggle files> elo_students/input/lake/full
```

This converts `train`, `merchants`, `historical_transactions` and `new_merchant_transactions`. Nothing is changed or dropped: every row and every value stays as in the CSV files. The two transaction files are streamed block by block, so the conversion does not need much memory. `test.csv` and `sample_submission.csv` are not converted, because there are no labels.

2. **(Only for the AIDE runs) make a sampled copy of the lake** (`trajectories/sample_lake_elo.py`):

```
python trajectories/sample_lake_elo.py elo_students/input/lake/full <target>/lake/full --fraction 0.2 --seed 42
```

This keeps a seeded random fraction of the cards in `train`, only the transactions of those cards, and only the merchants those transactions use. The full lake is only read, never changed. The pipelines in the trajectory do **not** use this copy.

### Sampling design

Following the other trajectories, the shared sampling settings will live in `settings.py` (`SAMPLE_FRACTION`, `SAMPLE_SEED` and `DATA_ROOT`, each overridable through an environment variable), and every pipeline samples after reading its tables:

- `train` is sampled by `card_id`.
- Both transaction tables are filtered to the kept cards through `card_id`.
- `merchants` has no `card_id`, so it is filtered through the merchant ids in the kept transactions. Pipelines therefore read the transaction tables before `merchants`.

This means a pipeline reads the whole transaction table before filtering it, which needs a machine with enough memory (several GB for the 29-million-row table).

### How the pipelines are made

The pipelines will be generated with AIDE on the sampled lake from step 2, which fits in little memory, and then selected and edited by hand in the same way as for Home Credit (shared `settings.py`, sampling lines after each read, comments and progress prints removed). The results of this part will be added here once the pipelines exist.


## Checking reproducibility

`repeat_runs.py` runs a whole trajectory several times on a small sample and reports whether all scores and ranks stayed identical:

```
uv run python trajectories/repeat_runs.py tps_dec_students --runs 7 --fraction 0.02 --env-var TPS_DEC_SAMPLE_FRACTION
```