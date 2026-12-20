import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score
import lightgbm as lgb
from scipy.stats import rankdata
import warnings
from settings import sample_rows
warnings.filterwarnings("ignore")

# Set random seeds
np.random.seed(42)

# Load data
train_df = sample_rows(pd.read_csv("./input/train.csv"))


# Process f_27: convert to unique letter count
def process_f27(col):
    unique_counts = col.apply(lambda x: len(set(x)))
    return unique_counts


train_df["f27_unique"] = process_f27(train_df["f_27"])

# Define column types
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
]
cat_cols = ["f_29", "f_30"]
new_f27_cols = ["f27_unique"]

# Add row-level statistics
train_df["float_sum"] = train_df[float_cols].sum(axis=1)
train_df["float_mean"] = train_df[float_cols].mean(axis=1)
train_df["int_sum"] = train_df[int_count_cols].sum(axis=1)

# Combine feature columns
feature_cols = (
    float_cols
    + int_count_cols
    + cat_cols
    + new_f27_cols
    + ["float_sum", "float_mean", "int_sum"]
)

# Apply rank transformation to float columns
X_train_float = train_df[float_cols].copy()

X_train_ranked = np.zeros_like(X_train_float.values)

for i, col in enumerate(float_cols):
    X_train_ranked[:, i] = rankdata(X_train_float[col].values, method="average") / len(
        X_train_float
    )
    

# Create final feature matrices
X_train = train_df[feature_cols].copy()


# Replace float columns with ranked versions
for i, col in enumerate(float_cols):
    X_train[col] = X_train_ranked[:, i]
    

# Target variable
y_train = train_df["target"].values

# Initialize StratifiedKFold
skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

# Initialize arrays for predictions
oof_predictions = np.zeros(len(y_train))


# Training with LightGBM
for fold, (train_idx, val_idx) in enumerate(skf.split(X_train.values, y_train)):
    X_tr, X_val = X_train.iloc[train_idx], X_train.iloc[val_idx]
    y_tr, y_val = y_train[train_idx], y_train[val_idx]

    # Scale features
    scaler = StandardScaler()
    X_tr_scaled = scaler.fit_transform(X_tr)
    X_val_scaled = scaler.transform(X_val)

    # Create LGBM datasets
    train_data = lgb.Dataset(X_tr_scaled, label=y_tr)
    val_data = lgb.Dataset(X_val_scaled, label=y_val, reference=train_data)

    # Set parameters
    params = {
        "objective": "binary",
        "metric": "auc",
        "boosting_type": "gbdt",
        "num_leaves": 31,
        "learning_rate": 0.05,
        "feature_fraction": 0.8,
        "bagging_fraction": 0.8,
        "bagging_freq": 5,
        "verbose": -1,
        "n_jobs": 1,
        "seed": 42,
    }

    # Train model
    model = lgb.train(
        params,
        train_data,
        num_boost_round=300,
        valid_sets= None,
        callbacks= None,
    )

    # Predict
    val_pred = model.predict(X_val_scaled)
    oof_predictions[val_idx] = val_pred


# Calculate final AUC score on pooled out-of-fold predictions
final_auc = roc_auc_score(y_train, oof_predictions)
print(f"Final Validation Score: {final_auc:.6f}")

# Save submission
# submission = pd.DataFrame({"id": test_df["id"], "target": test_predictions})
# submission.to_csv("./working/submission.csv", index=False)
