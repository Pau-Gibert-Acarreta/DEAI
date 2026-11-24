import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score
import lightgbm as lgb
from settings import sample_rows
# Load data
train = sample_rows(pd.read_csv("./input/train.csv"))



# Feature engineering for f_27 string column
def extract_features(df):
    df = df.copy()

    if "f_27" in df.columns:
        # String length
        df["f27_length"] = df["f_27"].str.len()

        # Count each letter A-Z
        letters = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
        for letter in letters:
            df[f"count_{letter}"] = df["f_27"].str.count(letter)

        # Basic letter statistics
        df["vowel_count"] = sum(df[f"count_{v}"] for v in "AEIOU")
        df["consonant_count"] = df["f27_length"] - df["vowel_count"]
        df["vowel_ratio"] = df["vowel_count"] / df["f27_length"].replace(0, 1)

        # Unique character count
        df["unique_chars"] = df["f_27"].apply(lambda x: len(set(x)))

        # Position-based features
        df["f27_first_char"] = df["f_27"].str[0]
        df["f27_second_char"] = df["f_27"].str[1] if df["f27_length"].min() > 1 else "X"
        df["f27_last_char"] = df["f_27"].str[-1]

        # Character position distribution (average position of each letter)
        def avg_position(s):
            if not s:
                return [0] * 26
            positions = {chr(ord("A") + i): [] for i in range(26)}
            for i, c in enumerate(s):
                if c in positions:
                    positions[c].append(i)
            return [
                (
                    np.mean(positions[chr(ord("A") + i)])
                    if positions[chr(ord("A") + i)]
                    else len(s)
                )
                for i in range(26)
            ]

        avg_positions = np.array([avg_position(s) for s in df["f_27"]])
        for i in range(26):
            df[f"avg_pos_{chr(ord('A')+i)}"] = avg_positions[:, i]

        # Encode categorical char features
        for col in ["f27_first_char", "f27_second_char", "f27_last_char"]:
            df[col] = pd.Categorical(df[col])
            df[f"{col}_encoded"] = df[col].cat.codes

        # Total unique bigrams (first two chars) as count
        df["bigram_count"] = (
            df["f_27"].str[:2].value_counts().reindex(df["f_27"].str[:2]).values
        )
        df["bigram_count"] = pd.to_numeric(df["bigram_count"], errors="coerce").fillna(
            1
        )

        # Count specific trigrams
        def trigram_count(s, tri):
            return sum(1 for i in range(len(s) - 2) if s[i : i + 3] == tri)

        # Add a few key trigrams
        for tri in ["AAA", "BBB", "ABC", "BAB"]:
            df[f"tri_{tri}"] = df["f_27"].apply(lambda x: trigram_count(x, tri))

        # Drop original string column and categorical codes
        df = df.drop(
            columns=["f_27", "f27_first_char", "f27_second_char", "f27_last_char"]
        )

    return df


# Apply feature engineering
train = extract_features(train)


# Define feature columns (exclude id and target)
exclude_cols = ["id", "target"]
feature_cols = [col for col in train.columns if col not in exclude_cols]

# Prepare data
X = train[feature_cols].values.astype(np.float32)
y = train["target"].values


# Handle any remaining non-numeric columns (though we've ensured they're numeric)
X = np.nan_to_num(X, nan=0.0)


# Stratified K-Fold Cross-Validation
n_splits = 5
skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)

# Store out-of-fold predictions
oof_predictions = np.zeros(len(y))


# Training with LightGBM
for fold, (train_idx, val_idx) in enumerate(skf.split(X, y)):
    X_train_fold, X_val_fold = X[train_idx], X[val_idx]
    y_train_fold, y_val_fold = y[train_idx], y[val_idx]

    # Create and train model with fixed parameters
    model = lgb.LGBMClassifier(
        n_estimators=300,
        max_depth=8,
        learning_rate=0.05,
        num_leaves=31,
        subsample=0.8,
        colsample_bytree=0.8,
        random_state=42,
        n_jobs=1,
        verbose=-1,
    )

    model.fit(X_train_fold, y_train_fold)

    # Predict on validation set
    val_pred = model.predict_proba(X_val_fold)[:, 1]
    oof_predictions[val_idx] = val_pred


# Calculate final AUC
final_auc = roc_auc_score(y, oof_predictions)
print(f"Final Validation Score: {final_auc:.6f}")

# Save submission
#submission = pd.DataFrame({"id": test["id"], "target": test_predictions})
#submission.to_csv("./working/submission.csv", index=False)
