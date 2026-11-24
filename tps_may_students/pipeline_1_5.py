import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score
import warnings
from collections import Counter
from settings import sample_rows
warnings.filterwarnings("ignore")

# Set random seed for reproducibility
np.random.seed(42)

# Load data
train = sample_rows(pd.read_csv("./input/train.csv"))

# Target variable
y = train["target"].values


def extract_f27_features(df):
    """Extract enhanced features from string column f_27"""
    features = pd.DataFrame()

    # String length
    features["f27_length"] = df["f_27"].str.len()

    # Count each letter A-Z
    letters = [chr(i) for i in range(ord("A"), ord("Z") + 1)]
    for letter in letters:
        features[f"f27_{letter}_count"] = df["f_27"].str.count(letter)

    # Vowel vs consonant count
    vowels = ["A", "E", "I", "O", "U"]
    features["f27_vowel_count"] = sum(df["f_27"].str.count(v) for v in vowels)
    features["f27_consonant_count"] = (
        features["f27_length"] - features["f27_vowel_count"]
    )
    features["f27_vowel_ratio"] = features["f27_vowel_count"] / features["f27_length"]

    # Unique characters count
    features["f27_unique_count"] = df["f_27"].apply(lambda x: len(set(x)))

    # First and last character one-hot encoding
    first_char = df["f_27"].str[0]
    last_char = df["f_27"].str[-1]
    features["f27_first_A"] = (first_char == "A").astype(int)
    features["f27_last_A"] = (last_char == "A").astype(int)
    features["f27_first_last_same"] = (first_char == last_char).astype(int)

    # First and last letter counts
    for letter in ["A", "B", "C", "D", "E"]:
        features[f"f27_first_{letter}"] = (first_char == letter).astype(int)
        features[f"f27_last_{letter}"] = (last_char == letter).astype(int)

    # Count trigrams
    trigrams = ["AAA", "AAB", "ABA", "BAA", "ABC", "BCA", "CAB"]
    for tri in trigrams:
        features[f"f27_{tri}_count"] = df["f_27"].str.count(tri)

    # Character repetition patterns
    features["f27_max_consecutive"] = df["f_27"].apply(
        lambda x: max(len(list(v)) for _, v in __import__("itertools").groupby(x))
    )

    # Character position encoding (average ASCII value)
    features["f27_avg_ascii"] = df["f_27"].apply(lambda x: np.mean([ord(c) for c in x]))
    features["f27_ascii_std"] = df["f_27"].apply(lambda x: np.std([ord(c) for c in x]))

    # Character position features (first half vs second half)
    def get_position_features(s):
        mid = len(s) // 2
        first_half = s[:mid] if mid > 0 else ""
        second_half = s[mid:] if mid > 0 else ""
        return pd.Series(
            {
                "f27_first_half_vowels": sum(first_half.count(v) for v in vowels),
                "f27_second_half_vowels": sum(second_half.count(v) for v in vowels),
                "f27_first_half_consonants": len(first_half)
                - sum(first_half.count(v) for v in vowels),
                "f27_second_half_consonants": len(second_half)
                - sum(second_half.count(v) for v in vowels),
            }
        )

    pos_features = df["f_27"].apply(get_position_features)
    features = pd.concat([features, pos_features], axis=1)

    # Entropy-based features
    def calculate_entropy(s):
        counter = Counter(s)
        total = len(s)
        entropy = 0
        for count in counter.values():
            if count > 0:
                prob = count / total
                entropy -= prob * np.log2(prob)
        return entropy

    features["f27_entropy"] = df["f_27"].apply(calculate_entropy)

    # Character interaction features
    def get_letter_interactions(s):
        # Count adjacent letter pairs
        pairs = {}
        for i in range(len(s) - 1):
            pair = s[i : i + 2]
            pairs[pair] = pairs.get(pair, 0) + 1
        # Find most common pair
        if pairs:
            most_common = max(pairs.items(), key=lambda x: x[1])
            return pd.Series(
                {
                    "f27_most_common_pair_count": most_common[1],
                    "f27_pair_diversity": len(pairs),
                }
            )
        else:
            return pd.Series({"f27_most_common_pair_count": 0, "f27_pair_diversity": 0})

    pair_features = df["f_27"].apply(get_letter_interactions)
    features = pd.concat([features, pair_features], axis=1)

    # Add new interaction features between string-derived and numeric features
    # First, calculate some key statistics from the string features
    numeric_cols = [col for col in df.columns if col.startswith("f_") and col != "f_27"]
    # Only process if numeric columns exist in the original df
    if len(numeric_cols) > 0:
        for i, col in enumerate(numeric_cols[:5]):  # Use first 5 numeric features
            # Multiply string features with the first few numeric features
            for string_feat in ["f27_length", "f27_vowel_count", "f27_entropy"]:
                if string_feat in features.columns and col in df.columns:
                    features[f"{string_feat}_x_{col}"] = (
                        features[string_feat].values * df[col].values
                    )

    # Additional interaction features
    # Add pairwise interactions between top string features
    string_cols = [col for col in features.columns if col.startswith("f27")]
    for i, col1 in enumerate(string_cols[:3]):  # Use top 3 string features
        for col2 in string_cols[i + 1 : 4]:  # And next 3 string features
            if col1 in features.columns and col2 in features.columns:
                features[f"{col1}_x_{col2}"] = features[col1] * features[col2]

    # Add ratio features between string features
    for col1, col2 in [
        ("f27_vowel_count", "f27_consonant_count"),
        ("f27_first_half_vowels", "f27_second_half_vowels"),
    ]:
        if col1 in features.columns and col2 in features.columns:
            features[f"{col1}_to_{col2}"] = features[col1] / (features[col2] + 1e-6)

    # Character position correlation features
    def get_position_correlation(s):
        if len(s) < 2:
            return pd.Series({"f27_position_corr": 0.0})
        first_half = s[: len(s) // 2]
        second_half = s[len(s) // 2 :]
        # Count matching characters between first and second half positions
        matches = sum(
            1
            for i, c in enumerate(first_half)
            if i < len(second_half) and c == second_half[i]
        )
        return pd.Series({"f27_position_corr": matches / max(len(first_half), 1)})

    pos_corr_features = df["f_27"].apply(get_position_correlation)
    features = pd.concat([features, pos_corr_features], axis=1)

    return features


# Extract features from f_27
train_f27 = extract_f27_features(train)

# Combine with numeric features
numeric_cols = [col for col in train.columns if col.startswith("f_") and col != "f_27"]
train_numeric = train[numeric_cols]

# Combine features
X_train = pd.concat([train_numeric, train_f27], axis=1)

# Convert to numpy arrays
X_train = X_train.values

# Initialize arrays for OOF predictions and test predictions
oof_predictions = np.zeros(X_train.shape[0])

# 5-fold stratified cross-validation
skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

for fold, (train_idx, val_idx) in enumerate(skf.split(X_train, y)):
    X_tr, X_val = X_train[train_idx], X_train[val_idx]
    y_tr, y_val = y[train_idx], y[val_idx]

    # Create DMatrix for XGBoost
    dtrain = xgb.DMatrix(X_tr, label=y_tr)
    dval = xgb.DMatrix(X_val, label=y_val)

    # Set parameters - single thread, fixed seed
    params = {
        "objective": "binary:logistic",
        "eval_metric": "auc",
        "tree_method": "hist",
        "grow_policy": "lossguide",
        "max_depth": 8,
        "learning_rate": 0.05,
        "subsample": 0.8,
        "colsample_bytree": 0.8,
        "min_child_weight": 3,
        "gamma": 0.1,
        "reg_alpha": 0.1,
        "reg_lambda": 1.0,
        "random_state": 42,
        "n_jobs": 1,
        "verbosity": 0,
    }

    # Train with fixed number of rounds
    model = xgb.train(
        params,
        dtrain,
        num_boost_round=200,
        evals=[(dtrain, "train"), (dval, "valid")],
        early_stopping_rounds=None,  # No early stopping as per requirements
        verbose_eval=False,
    )

    # Predict on validation set
    oof_pred = model.predict(dval)
    oof_predictions[val_idx] = oof_pred


# Calculate final validation score
final_auc = roc_auc_score(y, oof_predictions)
print(f"Final Validation Score: {final_auc:.6f}")

# Save submission
#submission = pd.DataFrame({"id": test["id"], "target": test_predictions})
#submission.to_csv("./working/submission.csv", index=False)
