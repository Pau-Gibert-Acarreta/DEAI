import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import QuantileTransformer, LabelEncoder
from sklearn.metrics import roc_auc_score
import lightgbm as lgb
import warnings
from settings import sample_rows
warnings.filterwarnings("ignore")
#Quantile transforms
# Set random seed for reproducibility
np.random.seed(42)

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

# Apply quantile transforms to float columns (f_00-f_06, f_19-f_26, f_28)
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

qt = QuantileTransformer(n_quantiles=100, random_state=42, output_distribution="normal")
train[float_cols] = qt.fit_transform(train[float_cols])


# Create group aggregates by f_29 and f_30
for group_col in ["f_29", "f_30"]:
    for agg_func in ["mean", "std"]:
        for target_col in ["f_00", "f_01", "f_02", "f_19", "f_20", "f_28"]:
            train[f"{target_col}_by_{group_col}_{agg_func}"] = train.groupby(group_col)[
                target_col
            ].transform(agg_func)
            

# Add row-level statistics
train["row_mean"] = train[feature_cols].mean(axis=1)
train["row_std"] = train[feature_cols].std(axis=1)
train["row_min"] = train[feature_cols].min(axis=1)
train["row_max"] = train[feature_cols].max(axis=1)


# Prepare data
X = train[feature_cols].copy()
y = train["target"].values


# Remove columns with constant values
const_cols = [col for col in X.columns if X[col].nunique() <= 1]
X = X.drop(columns=const_cols)

feature_cols = [col for col in feature_cols if col not in const_cols]

# Initialize arrays for OOF predictions and test predictions
oof_preds = np.zeros(len(y))


# Define 5-fold stratified cross-validation
skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

# Training and validation
for fold, (train_idx, val_idx) in enumerate(skf.split(X, y)):
    X_train_fold, X_val_fold = X.iloc[train_idx], X.iloc[val_idx]
    y_train_fold, y_val_fold = y[train_idx], y[val_idx]

    # Create LightGBM dataset
    train_data = lgb.Dataset(X_train_fold, label=y_train_fold)
    val_data = lgb.Dataset(X_val_fold, label=y_val_fold, reference=train_data)

    # LightGBM parameters
    params = {
        "objective": "binary",
        "metric": "binary_logloss",
        "boosting_type": "gbdt",
        "num_leaves": 31,
        "max_depth": 5,
        "learning_rate": 0.05,
        "feature_fraction": 0.8,
        "bagging_fraction": 0.8,
        "bagging_freq": 5,
        "min_child_samples": 20,
        "verbose": -1,
        "seed": 42,
        "n_jobs": 1,
    }

    # Train model
    model = lgb.train(
        params,
        train_data,
        num_boost_round=200,
        valid_sets=None,
        callbacks=None,
    )

    # Predict
    val_preds = model.predict(X_val_fold)
    

    # Store predictions
    oof_preds[val_idx] = val_preds
    

# Calculate ROC AUC score
auc_score = roc_auc_score(y, oof_preds)

# Print the final validation score
print(f"Final Validation Score: {auc_score:.6f}")

# Create submission file
#submission = pd.DataFrame({"id": test["id"], "target": test_preds})
#submission.to_csv("./working/submission.csv", index=False)
