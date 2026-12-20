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
train["first_active_month"] = pd.to_datetime(
    train["first_active_month"], format="%Y-%m"
)
historical["purchase_date"] = pd.to_datetime(historical["purchase_date"])
new_merchant["purchase_date"] = pd.to_datetime(new_merchant["purchase_date"])

ref_date = pd.to_datetime("2018-01-01")

authorized_map = {"Y": 1, "N": 0}
category1_map = {"Y": 1, "N": 0}
category3_map = {"A": 0, "B": 1, "C": 2}

historical["authorized_flag"] = (
    historical["authorized_flag"].map(authorized_map).fillna(-1)
)
historical["category_1"] = historical["category_1"].map(category1_map).fillna(-1)
historical["category_3"] = historical["category_3"].map(category3_map).fillna(-1)
new_merchant["authorized_flag"] = (
    new_merchant["authorized_flag"].map(authorized_map).fillna(-1)
)
new_merchant["category_1"] = new_merchant["category_1"].map(category1_map).fillna(-1)
new_merchant["category_3"] = new_merchant["category_3"].map(category3_map).fillna(-1)

historical["category_2"] = historical["category_2"].fillna(-1)
new_merchant["category_2"] = new_merchant["category_2"].fillna(-1)

merchants = merchants.drop_duplicates(subset=["merchant_id"])

merchants["category_1"] = merchants["category_1"].map(category1_map).fillna(-1)
merchants["category_4"] = merchants["category_4"].map(category1_map).fillna(-1)

historical["purchase_days"] = (ref_date - historical["purchase_date"]).dt.days
new_merchant["purchase_days"] = (ref_date - new_merchant["purchase_date"]).dt.days

historical_features = historical.groupby("card_id").agg(
    {
        "purchase_amount": ["sum", "mean", "std", "min", "max", "count"],
        "installments": ["sum", "mean", "std", "min", "max"],
        "authorized_flag": ["sum", "mean"],
        "category_1": ["sum", "mean"],
        "category_2": ["mean", "std"],
        "category_3": ["mean"],
        "purchase_days": ["min", "max"],
        "merchant_category_id": ["nunique"],
        "merchant_id": ["nunique"],
        "city_id": ["nunique"],
        "state_id": ["nunique"],
        "month_lag": ["min", "max", "mean"],
    }
)

historical_features.columns = [
    "hist_" + "_".join(col).strip() for col in historical_features.columns.values
]
historical_features = historical_features.reset_index()

new_features = new_merchant.groupby("card_id").agg(
    {
        "purchase_amount": ["sum", "mean", "std", "min", "max", "count"],
        "installments": ["sum", "mean", "std", "min", "max"],
        "authorized_flag": ["sum", "mean"],
        "category_1": ["sum", "mean"],
        "category_2": ["mean", "std"],
        "category_3": ["mean"],
        "purchase_days": ["min", "max"],
        "merchant_category_id": ["nunique"],
        "merchant_id": ["nunique"],
        "city_id": ["nunique"],
        "state_id": ["nunique"],
        "month_lag": ["min", "max", "mean"],
    }
)

new_features.columns = [
    "new_" + "_".join(col).strip() for col in new_features.columns.values
]
new_features = new_features.reset_index()

train_features = train.merge(historical_features, on="card_id", how="left")
train_features = train_features.merge(new_features, on="card_id", how="left")

for col in train_features.columns:
    if (
        col.endswith("_sum")
        or col.endswith("_count")
        or col.endswith("_mean")
        or col.endswith("_std")
        or col.endswith("_min")
        or col.endswith("_max")
        or col.endswith("_nunique")
    ):
        train_features[col] = train_features[col].fillna(0)

if (
    "hist_purchase_days_min" in train_features.columns
    and "hist_purchase_days_max" in train_features.columns
):
    train_features["hist_recency"] = train_features["hist_purchase_days_max"]
    train_features["hist_frequency"] = (
        train_features["hist_purchase_days_max"]
        - train_features["hist_purchase_days_min"]
    )
    train_features["hist_purchases_per_day"] = train_features[
        "hist_purchase_amount_count"
    ] / (train_features["hist_frequency"] + 1)

merchant_features = merchants.groupby("merchant_id").agg(
    {
        "numerical_1": ["mean", "std", "min", "max"],
        "numerical_2": ["mean", "std", "min", "max"],
        "avg_sales_lag3": ["mean", "std", "min", "max"],
        "avg_sales_lag6": ["mean", "std", "min", "max"],
        "avg_sales_lag12": ["mean", "std", "min", "max"],
        "avg_purchases_lag3": ["mean", "std", "min", "max"],
        "avg_purchases_lag6": ["mean", "std", "min", "max"],
        "avg_purchases_lag12": ["mean", "std", "min", "max"],
        "active_months_lag3": ["mean", "std", "min", "max"],
        "merchant_group_id": ["nunique"],
        "merchant_category_id": ["nunique"],
        "state_id": ["nunique"],
        "city_id": ["nunique"],
    }
)

merchant_features.columns = [
    "merchant_" + "_".join(col).strip() for col in merchant_features.columns.values
]
merchant_features = merchant_features.reset_index()

historical_with_merchant = historical.merge(
    merchant_features, on="merchant_id", how="left"
)
new_with_merchant = new_merchant.merge(merchant_features, on="merchant_id", how="left")

merchant_historical = historical_with_merchant.groupby("card_id").agg(
    {
        col: ["mean", "std", "min", "max"]
        for col in merchant_features.columns
        if col != "merchant_id"
    }
)
merchant_new = new_with_merchant.groupby("card_id").agg(
    {
        col: ["mean", "std", "min", "max"]
        for col in merchant_features.columns
        if col != "merchant_id"
    }
)

merchant_historical.columns = [
    "hist_merchant_" + "_".join(col).strip()
    for col in merchant_historical.columns.values
]
merchant_new.columns = [
    "new_merchant_" + "_".join(col).strip() for col in merchant_new.columns.values
]

merchant_historical = merchant_historical.reset_index()
merchant_new = merchant_new.reset_index()

train_features = train_features.merge(merchant_historical, on="card_id", how="left")
train_features = train_features.merge(merchant_new, on="card_id", how="left")

train_features["card_age"] = (ref_date - train_features["first_active_month"]).dt.days

train_features = train_features.fillna(-999)

for col in train_features.select_dtypes(include=[np.float32, np.float64]).columns:
    train_features[col] = train_features[col].replace([np.inf, -np.inf], np.nan)
    train_features[col] = train_features[col].fillna(-999)

feature_cols = [
    col
    for col in train_features.columns
    if col not in ["card_id", "first_active_month", "target"]
]
X = train_features[feature_cols].astype(np.float32)
y = train_features["target"].values

extreme_mask = y < -30
sample_weights = np.where(extreme_mask, 0.1, 1.0)

kf = KFold(n_splits=5, shuffle=True, random_state=42)

oof_predictions = np.zeros(len(y))

for fold, (train_idx, val_idx) in enumerate(kf.split(X)):

    X_train, X_val = X.iloc[train_idx], X.iloc[val_idx]
    y_train, y_val = y[train_idx], y[val_idx]
    weights_train = sample_weights[train_idx]

    model = CatBoostRegressor(
        iterations=100,
        learning_rate=0.05,
        depth=6,
        random_seed=42,
        verbose=0,
        loss_function="RMSE",
        eval_metric="RMSE",
        thread_count=1,
    )

    model.fit(X_train, y_train, sample_weight=weights_train, verbose=0)

    val_pred = model.predict(X_val)
    oof_predictions[val_idx] = val_pred

    fold_rmse = np.sqrt(np.mean((y_val - val_pred) ** 2))
    print(f"Fold RMSE: {fold_rmse:.6f}")

pooled_rmse = np.sqrt(np.mean((y - oof_predictions) ** 2))
print(f"Final Validation Score: {pooled_rmse:.6f}")
