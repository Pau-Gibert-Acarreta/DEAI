import pandas as pd
import numpy as np
from sklearn.preprocessing import QuantileTransformer, LabelEncoder
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
import lightgbm as lgb
import warnings
from settings import sample_rows
warnings.filterwarnings("ignore")

# Set random seed for reproducibility
np.random.seed(42)

# Load data
train = sample_rows(pd.read_csv("./input/train.csv"))


# Process string column f_27
def process_f27(df):
    df = df.copy()
    df["f27_unique_letters"] = df["f_27"].apply(lambda x: len(set(x)))
    df["f27_length"] = df["f_27"].str.len()
    return df


train = process_f27(train)

# Drop the original string column
train = train.drop(columns=["f_27"])

# Define feature columns
feature_cols = [col for col in train.columns if col not in ["id", "target"]]
float_cols = [col for col in feature_cols if train[col].dtype == "float64"]
int_cols = [col for col in feature_cols if train[col].dtype == "int64"]

# Create group aggregates by f_29 and f_30
group_features = []
for group_col in ["f_29", "f_30"]:
    for agg_func in ["mean", "std", "min", "max"]:
        grouped = train.groupby(group_col)[float_cols].agg(agg_func)
        grouped = grouped.add_prefix(f"{group_col}_{agg_func}_")
        train = train.merge(grouped.reset_index(), on=group_col, how="left")
        group_features.extend(grouped.columns.tolist())

# Add group features to feature columns
feature_cols = [col for col in train.columns if col not in ["id", "target"]]
for col in group_features:
    if col not in feature_cols:
        feature_cols.append(col)

# Update float and int columns after adding group features
float_cols = [col for col in feature_cols if train[col].dtype == "float64"]
int_cols = [col for col in feature_cols if train[col].dtype == "int64"]

# Initialize target and features
y = train["target"].values
X = train[feature_cols]


# Initialize arrays for OOF predictions
oof_predictions = np.zeros(len(y))

# Define LightGBM parameters
lgb_params = {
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
    "num_threads": 1,
    "seed": 42,
}

# Initialize Stratified K-Fold
skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

# Process each fold
for fold, (train_idx, val_idx) in enumerate(skf.split(X, y)):


    # Create train and validation sets
    X_train, X_val = X.iloc[train_idx], X.iloc[val_idx]
    y_train, y_val = y[train_idx], y[val_idx]

    # Apply quantile transformation to float columns
    qt = QuantileTransformer(
        output_distribution="uniform", random_state=42, n_quantiles=1000
    )
    X_train_float = qt.fit_transform(X_train[float_cols])
    X_val_float = qt.transform(X_val[float_cols])
   

    # Create DataFrames with transformed features
    X_train_processed = X_train.copy()
    X_val_processed = X_val.copy()
    

    # Replace float columns with transformed values
    for i, col in enumerate(float_cols):
        X_train_processed[col] = X_train_float[:, i]
        X_val_processed[col] = X_val_float[:, i]
        

    # Convert to numpy arrays for LightGBM
    X_train_lgb = X_train_processed[feature_cols].values
    X_val_lgb = X_val_processed[feature_cols].values
    

    # Create LightGBM datasets
    train_data = lgb.Dataset(X_train_lgb, label=y_train)
    val_data = lgb.Dataset(X_val_lgb, label=y_val, reference=train_data)

    # Train LightGBM model
    model = lgb.train(
        lgb_params,
        train_data,
        num_boost_round=200,
        valid_sets= None,
        callbacks= None,
    )

    # Predict on validation
    val_pred = model.predict(X_val_lgb)
   
    # Store OOF predictions 
    oof_predictions[val_idx] = val_pred
    

# Calculate ROC AUC score
final_auc = roc_auc_score(y, oof_predictions)
print(f"Final Validation Score: {final_auc:.6f}")

# Save submission
#submission = pd.DataFrame({"id": test["id"], "target": test_predictions})
#submission.to_csv("./working/submission.csv", index=False)
