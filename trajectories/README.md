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


## Checking reproducibility

`repeat_runs.py` runs a whole trajectory several times on a small sample and reports whether all scores and ranks stayed identical:

```
uv run python trajectories/repeat_runs.py tps_dec_students --runs 7 --fraction 0.02 --env-var TPS_DEC_SAMPLE_FRACTION
```