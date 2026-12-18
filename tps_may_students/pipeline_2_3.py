import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import QuantileTransformer, LabelEncoder
from sklearn.metrics import roc_auc_score
import lightgbm as lgb
import warnings
from settings import sample_rows
warnings.filterwarnings("ignore")

# Set random seed for reproducibility
RANDOM_STATE = 42
np.random.seed(RANDOM_STATE)

# Load data
train = sample_rows(pd.read_csv("./input/train.csv"))


# Process string column f_27
def process_f27(df):
    df["f27_unique_letters"] = df["f_27"].apply(lambda x: len(set(x)))
    df["f27_length"] = df["f_27"].str.len()
    return df


train = process_f27(train)

# Drop the original string column
train = train.drop("f_27", axis=1)

# Identify feature columns
feature_cols = [col for col in train.columns if col not in ["id", "target"]]

# Apply quantile normalization to float columns
float_cols = [
    "f_00",
    "f_01",
    "f_02",
    "f_03",
    "f_04",
    "f_05",
    "f_06",
    "f_19",
    "f_20",
    "f_21",
    "f_22",
    "f_23",
    "f_24",
    "f_25",
    "f_26",
    "f_28",
]

qt = QuantileTransformer(
    n_quantiles=100, random_state=RANDOM_STATE, output_distribution="normal"
)
train[float_cols] = qt.fit_transform(train[float_cols])


# Bin integer count columns
int_cols = [
    "f_07",
    "f_08",
    "f_09",
    "f_10",
    "f_11",
    "f_12",
    "f_13",
    "f_14",
    "f_15",
    "f_16",
    "f_17",
    "f_18",
    "f_29",
    "f_30",
]

for col in int_cols:
    train[f"{col}_binned"] = pd.cut(train[col], bins=10, labels=False)

# Create group aggregates by f_29 and f_30
group_features = ["f_29", "f_30"]
for col in group_features:
    # Group mean features
    for target_col in [
        "f_00",
        "f_01",
        "f_02",
        "f_03",
        "f_04",
        "f_05",
        "f_06",
        "f_19",
        "f_20",
        "f_21",
        "f_22",
        "f_23",
        "f_24",
        "f_25",
        "f_26",
        "f_28",
    ]:
        if target_col in train.columns and col in train.columns:
            grouped = train.groupby(col)[target_col].transform("mean")
            train[f"{target_col}_group_mean_{col}"] = grouped


# Add row-level statistics
row_stats = [
    "f_00",
    "f_01",
    "f_02",
    "f_03",
    "f_04",
    "f_05",
    "f_06",
    "f_19",
    "f_20",
    "f_21",
    "f_22",
    "f_23",
    "f_24",
    "f_25",
    "f_26",
    "f_28",
]

train["row_mean"] = train[row_stats].mean(axis=1)
train["row_std"] = train[row_stats].std(axis=1)
train["row_min"] = train[row_stats].min(axis=1)
train["row_max"] = train[row_stats].max(axis=1)


# Update feature columns after adding new features
feature_cols = [col for col in train.columns if col not in ["id", "target"]]

# Prepare data for LightGBM
X = train[feature_cols].values
y = train["target"].values

# Initialize arrays for OOF predictions 
oof_predictions = np.zeros(len(y))


# Setup 5-fold stratified cross-validation
skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)

# Initialize LightGBM parameters
lgb_params = {
    "objective": "binary",
    "metric": "binary_logloss",
    "boosting_type": "gbdt",
    "num_leaves": 31,
    "learning_rate": 0.05,
    "feature_fraction": 0.8,
    "bagging_fraction": 0.8,
    "bagging_freq": 5,
    "min_child_samples": 20,
    "verbose": -1,
    "num_threads": 1,
    "seed": RANDOM_STATE,
    "max_depth": 5,
    "n_estimators": 200,
}

# Cross-validation loop
for fold, (train_idx, val_idx) in enumerate(skf.split(X, y)):

    X_train_fold, X_val_fold = X[train_idx], X[val_idx]
    y_train_fold, y_val_fold = y[train_idx], y[val_idx]

    # Create LightGBM datasets
    train_data = lgb.Dataset(X_train_fold, label=y_train_fold)
    val_data = lgb.Dataset(X_val_fold, label=y_val_fold, reference=train_data)

    # Train model
    model = lgb.train(
        lgb_params,
        train_data,
        num_boost_round=200,
        valid_sets= None,
        callbacks= None,
    )

    # Predict
    val_pred = model.predict(X_val_fold)
    oof_predictions[val_idx] = val_pred


# Calculate ROC AUC score on OOF predictions
auc_score = roc_auc_score(y, oof_predictions)
print(f"Final Validation Score: {auc_score:.6f}")

# Create submission file
#submission = pd.DataFrame({"id": test["id"], "target": test_predictions})
#submission.to_csv("./working/submission.csv", index=False)
