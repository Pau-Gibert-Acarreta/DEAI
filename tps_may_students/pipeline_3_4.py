import pandas as pd
import numpy as np
from sklearn.preprocessing import QuantileTransformer, StandardScaler
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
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
    df = df.copy()
    # Count unique letters in the string
    df["f27_unique_letters"] = df["f_27"].apply(lambda x: len(set(x)))
    # String length
    df["f27_length"] = df["f_27"].str.len()
    return df


# Apply processing to both train 
train = process_f27(train)

# Drop the original string column
train = train.drop("f_27", axis=1)

# Identify feature columns
feature_cols = [col for col in train.columns if col not in ["id", "target"]]

# Define numeric features
# Float columns: f_00 to f_06, f_19 to f_26, f_28
# Integer counts: f_07 to f_18, f_29, f_30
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
int_count_cols = [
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
new_cols = ["f27_unique_letters", "f27_length"]


# Create group aggregates by f_29 and f_30 - fixed version
def create_group_features(df):
    df = df.copy()

    # Group by f_29 and compute aggregates for each column separately
    for col in float_cols + int_count_cols:
        if col in ["f_29", "f_30"]:
            continue

        # Group by f_29
        grouped_f29_mean = df.groupby("f_29")[col].transform("mean")
        grouped_f29_std = df.groupby("f_29")[col].transform("std")
        grouped_f29_min = df.groupby("f_29")[col].transform("min")
        grouped_f29_max = df.groupby("f_29")[col].transform("max")

        df[f"{col}_f29_mean"] = grouped_f29_mean
        df[f"{col}_f29_std"] = grouped_f29_std
        df[f"{col}_f29_min"] = grouped_f29_min
        df[f"{col}_f29_max"] = grouped_f29_max

        # Group by f_30
        grouped_f30_mean = df.groupby("f_30")[col].transform("mean")
        grouped_f30_std = df.groupby("f_30")[col].transform("std")
        grouped_f30_min = df.groupby("f_30")[col].transform("min")
        grouped_f30_max = df.groupby("f_30")[col].transform("max")

        df[f"{col}_f30_mean"] = grouped_f30_mean
        df[f"{col}_f30_std"] = grouped_f30_std
        df[f"{col}_f30_min"] = grouped_f30_min
        df[f"{col}_f30_max"] = grouped_f30_max

    # Group by both f_29 and f_30
    for col in float_cols + int_count_cols:
        if col in ["f_29", "f_30"]:
            continue

        # Create group keys
        group_key = df["f_29"].astype(str) + "_" + df["f_30"].astype(str)
        df["group_key"] = group_key

        grouped_mean = df.groupby("group_key")[col].transform("mean")
        grouped_std = df.groupby("group_key")[col].transform("std")

        df[f"{col}_f29f30_mean"] = grouped_mean
        df[f"{col}_f29f30_std"] = grouped_std

        # Drop temporary column
        df = df.drop("group_key", axis=1)

    return df


# Apply group features to train 
train = create_group_features(train)


# Update feature columns after adding group features
feature_cols = [col for col in train.columns if col not in ["id", "target"]]

# Create interaction features between f_29 and f_30
train["f29_f30_product"] = train["f_29"] * train["f_30"]
train["f29_f30_sum"] = train["f_29"] + train["f_30"]


# Update feature columns after adding interaction features
feature_cols = [col for col in train.columns if col not in ["id", "target"]]

# Prepare data
X_train = train[feature_cols].copy()
y_train = train["target"].values


# Handle any infinities or NaNs that might have appeared
X_train = X_train.replace([np.inf, -np.inf], np.nan)
X_train = X_train.fillna(X_train.median())

# Initialize arrays for OOF predictions 
oof_predictions = np.zeros(len(y_train))

# Define LightGBM parameters
rf_params = {
    "n_estimators": 200,
    "max_depth": 10,
    "min_samples_split": 5,
    "min_samples_leaf": 10,
    "random_state": RANDOM_STATE,
    "n_jobs": 1,
    "verbose": 0,
}

# 5-Fold Stratified Cross-Validation
skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)

for fold, (train_idx, val_idx) in enumerate(skf.split(X_train, y_train)):
    

    # Create training and validation sets
    X_tr, X_val = X_train.iloc[train_idx], X_train.iloc[val_idx]
    y_tr, y_val = y_train[train_idx], y_train[val_idx]

    # Train model (Random Forest)
    model = RandomForestClassifier(**rf_params)
    model.fit(X_tr, y_tr)

    # Predict on validation 
    val_pred = model.predict_proba(X_val)[:, 1]

    # Store predictions
    oof_predictions[val_idx] = val_pred
  

# Calculate ROC AUC score on OOF predictions
auc_score = roc_auc_score(y_train, oof_predictions)
print(f"Final Validation Score: {auc_score:.6f}")

# Create submission file
#submission = pd.DataFrame({"id": test["id"], "target": test_predictions})
#submission.to_csv("./working/submission.csv", index=False)
