"""Pipeline stage taxonomy used by the profiler.

Every second of a pipeline process is attributed to exactly one stage:

startup     interpreter start + profiler bootstrap (measured by the parent)
import      executing ``import`` statements (incl. lazy imports at runtime)
io_read     pandas/polars/numpy readers (read_csv, read_parquet, ...)
io_write    writers (to_csv, to_parquet, np.save, ...)
preprocess  cleaning, pandas/skrub transformations, feature engineering:
            explicit sklearn/skrub transformer calls *plus* all script time
            not claimed by another stage (the "residual")
split       CV / split setup: splitter iterations, train_test_split,
            cross_val_* orchestration
train       estimator ``fit`` / ``partial_fit`` (sklearn, LightGBM, XGBoost, CatBoost)
predict     ``predict`` / ``predict_proba`` / ``decision_function`` / ``score``
evaluate    sklearn.metrics calls
"""

STARTUP = "startup"
IMPORT = "import"
IO_READ = "io_read"
IO_WRITE = "io_write"
PREPROCESS = "preprocess"
SPLIT = "split"
TRAIN = "train"
PREDICT = "predict"
EVALUATE = "evaluate"

# Stages measured inside the pipeline process (in report order).
SCRIPT_STAGES = (IMPORT, IO_READ, PREPROCESS, SPLIT, TRAIN, PREDICT, EVALUATE, IO_WRITE)
ALL_STAGES = (STARTUP,) + SCRIPT_STAGES

# Coarser grouping matching the course/feedback vocabulary.
STAGE_GROUPS = {
    STARTUP: "imports & startup",
    IMPORT: "imports & startup",
    IO_READ: "data loading / I/O",
    IO_WRITE: "data loading / I/O",
    PREPROCESS: "cleaning & feature engineering",
    SPLIT: "splitting / CV setup",
    TRAIN: "model training & prediction",
    PREDICT: "model training & prediction",
    EVALUATE: "model training & prediction",
}
