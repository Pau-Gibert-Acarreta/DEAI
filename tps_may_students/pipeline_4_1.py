import pandas as pd
import numpy as np
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics import roc_auc_score
import lightgbm as lgb
import warnings
from settings import sample_rows
warnings.filterwarnings("ignore")

# Set random seed for reproducibility
np.random.seed(42)

# Load data
train = sample_rows(pd.read_csv("./input/train.csv"))


# Extract letter counts for f_27
def extract_letter_features(df):
    letter_counts = {}
    for letter in "ABCDEFGHIJKLMNOPQRSTUVWXYZ":
        letter_counts[letter] = df["f_27"].str.count(letter)

    features = pd.DataFrame(letter_counts)
    features["f_27_length"] = df["f_27"].str.len()
    features["f_27_unique"] = df["f_27"].apply(lambda x: len(set(x)))

    return features


# Extract letter features for train
train_letters = extract_letter_features(train)

# Combine with original data
train_combined = pd.concat(
    [train.drop(["f_27", "id", "target"], axis=1), train_letters], axis=1
)



# Create pairwise products and statistics
def create_engineered_features(df):
    # Select key features for pairwise products
    key_features = ["f_00", "f_01", "f_02", "f_19", "f_20", "f_21", "f_25", "f_26"]

    # Pairwise products
    for i in range(len(key_features)):
        for j in range(i + 1, len(key_features)):
            feat1, feat2 = key_features[i], key_features[j]
            df[f"{feat1}_x_{feat2}"] = df[feat1] * df[feat2]

    # Row statistics
    numeric_cols = df.select_dtypes(include=[np.number]).columns
    df["row_mean"] = df[numeric_cols].mean(axis=1)
    df["row_std"] = df[numeric_cols].std(axis=1)
    df["row_min"] = df[numeric_cols].min(axis=1)
    df["row_max"] = df[numeric_cols].max(axis=1)

    # Count zeros
    df["zero_count"] = (df[numeric_cols] == 0).sum(axis=1)

    return df


train_combined = create_engineered_features(train_combined)

# Prepare features
feature_cols = [col for col in train_combined.columns if col != "target"]
X = train_combined[feature_cols].values
y = train["target"].values


# Target encode categorical features (f_29, f_30) within folds
cat_cols = ["f_29", "f_30"]
cat_indices = [i for i, col in enumerate(feature_cols) if col in cat_cols]

# Initialize arrays for OOF predictions
oof_predictions = np.zeros(len(y))


# Define stratified K-fold
n_splits = 5
skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)

# Initialize LightGBM parameters
lgb_params = {
    "objective": "binary",
    "metric": "binary_logloss",
    "boosting_type": "gbdt",
    "num_leaves": 100,
    "max_depth": 12,
    "learning_rate": 0.05,
    "feature_fraction": 0.8,
    "bagging_fraction": 0.8,
    "bagging_freq": 5,
    "min_child_samples": 20,
    "verbose": -1,
    "n_jobs": 1,
    "random_state": 42,
}

# Perform cross-validation
for fold_idx, (train_idx, val_idx) in enumerate(skf.split(X, y)):
    X_train_fold, X_val_fold = X[train_idx], X[val_idx]
    y_train_fold, y_val_fold = y[train_idx], y[val_idx]

    # Create datasets
    train_data = lgb.Dataset(X_train_fold, label=y_train_fold)
    val_data = lgb.Dataset(X_val_fold, label=y_val_fold, reference=train_data)

    # Train model with fixed number of boosting rounds
    model = lgb.train(
        lgb_params,
        train_data,
        num_boost_round=500,
        valid_sets=None,
        callbacks=None,
    )

    # Store OOF predictions
    oof_predictions[val_idx] = model.predict(X_val_fold)

    

# Calculate final AUC score
final_auc = roc_auc_score(y, oof_predictions)
print(f"Final Validation Score: {final_auc:.6f}")

# Save submission
# submission = pd.DataFrame({"id": test["id"], "target": (test_predictions / n_splits)})
# submission.to_csv("./working/submission.csv", index=False)
