from settings import DATA_ROOT, SAMPLE_FRACTION, SAMPLE_SEED
import pandas as pd
import numpy as np
from sklearn.model_selection import KFold
from catboost import CatBoostRegressor
import warnings

warnings.filterwarnings("ignore")

np.random.seed(42)

train = pd.read_parquet(DATA_ROOT / "train")
if SAMPLE_FRACTION < 1:
    rows = np.sort(
        np.random.default_rng(SAMPLE_SEED).choice(
            len(train), size=round(len(train) * SAMPLE_FRACTION), replace=False
        )
    )
    train = train.iloc[rows].reset_index(drop=True)
card_ids = set(train["card_id"])

historical = pd.read_parquet(DATA_ROOT / "historical_transactions")
new_merchant = pd.read_parquet(DATA_ROOT / "new_merchant_transactions")
merchants = pd.read_parquet(DATA_ROOT / "merchants")
if SAMPLE_FRACTION < 1:
    historical = historical[historical["card_id"].isin(card_ids)].reset_index(drop=True)
    new_merchant = new_merchant[new_merchant["card_id"].isin(card_ids)].reset_index(drop=True)
    kept_merchants = set(historical["merchant_id"].dropna()) | set(
        new_merchant["merchant_id"].dropna()
    )
    merchants = merchants[merchants["merchant_id"].isin(kept_merchants)].reset_index(drop=True)

merchants = merchants.drop_duplicates(subset=["merchant_id"])

train["first_active_month"] = pd.to_datetime(
    train["first_active_month"], format="%Y-%m"
)

ref_date = pd.to_datetime("2018-01-01")

historical["purchase_date"] = pd.to_datetime(historical["purchase_date"])
historical["purchase_date_days"] = (
    ref_date - historical["purchase_date"]
).dt.days.astype("float32")

new_merchant["purchase_date"] = pd.to_datetime(new_merchant["purchase_date"])
new_merchant["purchase_date_days"] = (
    ref_date - new_merchant["purchase_date"]
).dt.days.astype("float32")

train["first_active_month_days"] = (
    ref_date - train["first_active_month"]
).dt.days.astype("float32")


def map_y_n(df, cols):
    for col in cols:
        if col in df.columns:
            df[col] = df[col].map({"Y": 1, "N": 0}).astype("float32")
    return df


categorical_cols = ["authorized_flag", "category_1"]
historical = map_y_n(historical, categorical_cols)
new_merchant = map_y_n(new_merchant, categorical_cols)

for col in ["category_3"]:
    if col in historical.columns:
        historical[col] = historical[col].astype("category").cat.codes.astype("float32")
    if col in new_merchant.columns:
        new_merchant[col] = (
            new_merchant[col].astype("category").cat.codes.astype("float32")
        )

hist_features = historical.groupby("card_id").agg(
    {
        "purchase_amount": ["sum", "mean", "std", "min", "max", "count"],
        "installments": ["sum", "mean", "std", "min", "max", "count"],
        "authorized_flag": ["sum", "mean"],
        "category_1": ["sum", "mean"],
        "category_3": ["sum", "mean"],
        "purchase_date_days": ["min", "max"],
        "month_lag": ["min", "max", "mean", "std", "skew"],
    }
)

hist_features.columns = ["_".join(col).strip() for col in hist_features.columns.values]
hist_features = hist_features.reset_index()
hist_features.columns = ["card_id"] + [
    f"hist_{col}" for col in hist_features.columns[1:]
]

new_features = new_merchant.groupby("card_id").agg(
    {
        "purchase_amount": ["sum", "mean", "std", "min", "max", "count"],
        "installments": ["sum", "mean", "std", "min", "max", "count"],
        "authorized_flag": ["sum", "mean"],
        "category_1": ["sum", "mean"],
        "category_3": ["sum", "mean"],
        "purchase_date_days": ["min", "max"],
        "month_lag": ["min", "max", "mean", "std", "skew"],
    }
)

new_features.columns = ["_".join(col).strip() for col in new_features.columns.values]
new_features = new_features.reset_index()
new_features.columns = ["card_id"] + [f"new_{col}" for col in new_features.columns[1:]]

merchants = merchants.drop_duplicates(subset=["merchant_id"])

merchant_cols = merchants.columns.tolist()

hist_merch = historical.merge(merchants, on="merchant_id", how="left")

available_merchant_cols = [col for col in merchant_cols if col in hist_merch.columns]

numeric_merchant_cols = []
for col in available_merchant_cols:
    if pd.api.types.is_numeric_dtype(hist_merch[col]):
        numeric_merchant_cols.append(col)


if len(numeric_merchant_cols) > 0:
    merchant_features = hist_merch.groupby("card_id").agg(
        {col: ["mean", "std"] for col in numeric_merchant_cols}
    )
    merchant_features.columns = [
        "_".join(col).strip() for col in merchant_features.columns.values
    ]
    merchant_features = merchant_features.reset_index()
    merchant_features.columns = ["card_id"] + [
        f"merchant_{col}" for col in merchant_features.columns[1:]
    ]
else:
    merchant_features = hist_merch[["card_id"]].copy()
    merchant_features["merchant_count"] = 1
    merchant_features = merchant_features.groupby("card_id").agg(
        {"merchant_count": "sum"}
    )

card_features = hist_features.merge(new_features, on="card_id", how="left")
card_features = card_features.merge(merchant_features, on="card_id", how="left")

train_merged = train.merge(card_features, on="card_id", how="left")

train_merged["card_age"] = train_merged["first_active_month_days"]

train_merged["feature_1"] = train_merged["feature_1"].astype("float32")
train_merged["feature_2"] = train_merged["feature_2"].astype("float32")
train_merged["feature_3"] = train_merged["feature_3"].astype("float32")

train_merged = train_merged.fillna(-999)

for col in train_merged.columns:
    if pd.api.types.is_numeric_dtype(train_merged[col]):
        train_merged[col] = train_merged[col].replace([np.inf, -np.inf], np.nan)
        train_merged[col] = train_merged[col].fillna(-999)

exclude_cols = ["card_id", "first_active_month", "target"]
feature_cols = [col for col in train_merged.columns if col not in exclude_cols]

X = train_merged[feature_cols].astype("float32")
y = train_merged["target"].values

extreme_mask = y < -30
sample_weights = np.where(extreme_mask, 0.1, 1.0)

kf = KFold(n_splits=5, shuffle=True, random_state=42)

oof_preds = np.zeros(len(y))
fold_rmses = []

for fold, (train_idx, val_idx) in enumerate(kf.split(X)):

    X_train, X_val = X.iloc[train_idx], X.iloc[val_idx]
    y_train, y_val = y[train_idx], y[val_idx]
    weights_train = sample_weights[train_idx]

    model = CatBoostRegressor(
        iterations=500,
        learning_rate=0.05,
        depth=8,
        l2_leaf_reg=3,
        border_count=128,
        thread_count=1,
        random_state=42,
        verbose=0,
        loss_function="RMSE",
    )

    model.fit(X_train, y_train, sample_weight=weights_train, verbose=0)

    val_preds = model.predict(X_val)
    oof_preds[val_idx] = val_preds

    fold_rmse = np.sqrt(np.mean((y_val - val_preds) ** 2))
    fold_rmses.append(fold_rmse)
    print(f"Fold RMSE: {fold_rmse:.6f}")

pooled_rmse = np.sqrt(np.mean((y - oof_preds) ** 2))
print(f"Final Validation Score: {pooled_rmse:.6f}")

