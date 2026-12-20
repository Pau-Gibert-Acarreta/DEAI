import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import QuantileTransformer, StandardScaler
from sklearn.feature_extraction.text import HashingVectorizer
from sklearn.feature_selection import SelectKBest, mutual_info_classif
from sklearn.metrics import roc_auc_score
from scipy.sparse import hstack, csr_matrix
import warnings
from settings import sample_rows
warnings.filterwarnings("ignore")

# Set random seeds
np.random.seed(42)

# Load data
train = sample_rows(pd.read_csv("./input/train.csv"))

# Separate features and target
y = train["target"].values
train_features = train.drop(columns=["target", "id"])

# Identify column types
float_cols = [
    col for col in train_features.columns if train_features[col].dtype == "float64"
]
int_cols = [
    col for col in train_features.columns if train_features[col].dtype == "int64"
]
string_col = "f_27"

# Process string column with hashing vectorizer
hasher = HashingVectorizer(n_features=32, alternate_sign=False, ngram_range=(2, 3))
string_train = hasher.fit_transform(train_features[string_col].astype(str))


# Process numeric columns
# Extract numeric features (excluding string column)
numeric_train = train_features.drop(columns=[string_col]).copy()

# Apply QuantileTransformer to all numeric columns (both float and int)
numeric_transformer = QuantileTransformer(
    output_distribution="uniform", n_quantiles=200, random_state=42
)
numeric_train_transformed = numeric_transformer.fit_transform(numeric_train)

# Convert to sparse matrices for combination
X_train_numeric = csr_matrix(numeric_train_transformed)

# Combine features
X_train = hstack([X_train_numeric, string_train])

# Initialize arrays for OOF predictions
oof_predictions = np.zeros(len(y))

# Cross-validation
skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

# Feature selection
selector = SelectKBest(score_func=mutual_info_classif, k=200)
selector.fit(X_train, y)
X_train_selected = selector.transform(X_train)

import lightgbm as lgb

for fold, (train_idx, val_idx) in enumerate(skf.split(X_train_selected, y)):
    
    X_tr, X_val = X_train_selected[train_idx], X_train_selected[val_idx]
    y_tr, y_val = y[train_idx], y[val_idx]

    # LightGBM model with fixed parameters
    model = lgb.LGBMClassifier(
        n_estimators=100,
        learning_rate=0.05,
        num_leaves=31,
        max_depth=-1,
        min_child_samples=20,
        subsample=0.8,
        colsample_bytree=0.8,
        n_jobs=1,
        random_state=42,
        verbose=-1,
    )

    model.fit(X_tr, y_tr)

    # Predictions
    oof_predictions[val_idx] = model.predict_proba(X_val)[:, 1]


# Calculate AUC
auc_score = roc_auc_score(y, oof_predictions)
print(f"Final Validation Score: {auc_score:.6f}")

# Save submission
# submission = pd.DataFrame({"id": test["id"], "target": test_predictions})
# submission.to_csv("./working/submission.csv", index=False)
