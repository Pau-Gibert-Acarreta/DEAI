import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import QuantileTransformer, StandardScaler
from sklearn.decomposition import PCA
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.metrics import roc_auc_score
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
import warnings
from settings import sample_rows

warnings.filterwarnings("ignore")

# Set random seed for reproducibility
RANDOM_STATE = 42
np.random.seed(RANDOM_STATE)

# Load data
train = sample_rows(pd.read_csv("./input/train.csv"))

# Target variable
y = train["target"].values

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
string_col = "f_27"


# Feature engineering for string column: character frequency counts
def extract_char_freqs(s):
    return [s.count(chr(c)) for c in range(ord("A"), ord("Z") + 1)]


# Create character frequency features for both train 
train_char_freqs = np.array([extract_char_freqs(s) for s in train[string_col]])

# PCA on character frequencies
pca = PCA(n_components=8, random_state=RANDOM_STATE)
train_pca = pca.fit_transform(train_char_freqs)


# Create group aggregates by f_29 and f_30
for group_col in ["f_29", "f_30"]:
    for col in float_cols + int_cols:
        group_mean = train.groupby(group_col)[col].mean()
        train[f"group_mean_{col}_{group_col}"] = train[group_col].map(group_mean)
        

# Additional row-wise statistics for float columns
train["float_range"] = train[float_cols].max(axis=1) - train[float_cols].min(axis=1)
train["float_std"] = train[float_cols].std(axis=1)
train["float_sum"] = train[float_cols].sum(axis=1)
train["float_zeros"] = (train[float_cols] == 0).sum(axis=1)


# Feature engineering: interaction features
interactions = [
    ("f_00", "f_01"),
    ("f_02", "f_03"),
    ("f_04", "f_05"),
    ("f_19", "f_20"),
    ("f_21", "f_22"),
    ("f_23", "f_24"),
]
for col1, col2 in interactions:
    train[f"{col1}_x_{col2}"] = train[col1] * train[col2]
    train[f"{col1}_plus_{col2}"] = train[col1] + train[col2]

# Prepare features for modeling
exclude_cols = ["id", "target", string_col]
model_features = [col for col in train.columns if col not in exclude_cols]

# Create feature matrix for training
X_train_raw = train[model_features].copy()


# Add PCA features to the feature set
for i in range(8):
    X_train_raw[f"pca_char_{i}"] = train_pca[:, i]
    

# Define preprocessing steps
float_cols_full = [col for col in model_features if col in float_cols]
other_cols = [col for col in model_features if col not in float_cols_full]

# Create transformers: use StandardScaler for floats, passthrough for others
preprocessor = ColumnTransformer(
    transformers=[
        ("scaler_float", StandardScaler(), float_cols_full),
        ("passthrough_others", "passthrough", other_cols),
    ],
    remainder="drop",
)

# Set up cross-validation
n_splits = 5
skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=RANDOM_STATE)

# Initialize array for out-of-fold predictions
oof_predictions = np.zeros(len(y))


# Cross-validation loop
for fold_idx, (train_idx, val_idx) in enumerate(skf.split(X_train_raw, y)):

    X_tr = X_train_raw.iloc[train_idx].copy()
    X_val = X_train_raw.iloc[val_idx].copy()
    y_tr = y[train_idx]
    y_val = y[val_idx]

    # Apply preprocessing
    X_tr_processed = preprocessor.fit_transform(X_tr)
    X_val_processed = preprocessor.transform(X_val)
    

    # Convert to float32 for efficiency
    X_tr_processed = X_tr_processed.astype(np.float32)
    X_val_processed = X_val_processed.astype(np.float32)
    

    # Train ExtraTreesClassifier
    model = ExtraTreesClassifier(
        n_estimators=150,
        max_depth=12,
        min_samples_split=10,
        min_samples_leaf=5,
        random_state=RANDOM_STATE,
        n_jobs=1,
    )
    model.fit(X_tr_processed, y_tr)

    # Predict
    val_pred = model.predict_proba(X_val_processed)[:, 1]

    oof_predictions[val_idx] = val_pred
    

# Calculate AUC
auc_score = roc_auc_score(y, oof_predictions)
print(f"Final Validation Score: {auc_score:.6f}")

# Save submission
#submission = pd.DataFrame({"id": test["id"], "target": test_predictions})
#submission.to_csv("./working/submission.csv", index=False)
