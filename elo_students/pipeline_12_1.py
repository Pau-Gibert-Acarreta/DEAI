import pandas as pd
import numpy as np
from sklearn.model_selection import KFold
from sklearn.metrics import mean_squared_error
import lightgbm as lgb
import xgboost as xgb
import os
from settings import DATA_ROOT, SAMPLE_FRACTION, SAMPLE_SEED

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
historical = historical[historical["card_id"].isin(card_ids)].reset_index(drop=True)
new_merchant = pd.read_parquet(DATA_ROOT / "new_merchant_transactions")
new_merchant = new_merchant[new_merchant["card_id"].isin(card_ids)].reset_index(drop=True)

kept_merchants = set(historical["merchant_id"]) | set(new_merchant["merchant_id"])
merchants = pd.read_parquet(DATA_ROOT / "merchants")
merchants = merchants[merchants["merchant_id"].isin(kept_merchants)].reset_index(drop=True)

categorical_cols = ["category_1", "category_2", "category_3"]

for col in categorical_cols:
    if col in historical.columns:
        historical[col] = pd.Categorical(historical[col]).codes
    if col in new_merchant.columns:
        new_merchant[col] = pd.Categorical(new_merchant[col]).codes

hist_agg = historical.groupby("card_id").agg(
    {
        "purchase_amount": ["count", "mean", "min", "max", "sum"],
        "installments": ["mean", "sum"],
        "month_lag": ["mean", "min", "max"],
        "category_1": ["mean"],
        "category_2": ["mean"],
        "category_3": ["mean"],
        "state_id": ["nunique"],
        "city_id": ["nunique"],
        "merchant_category_id": ["nunique"],
        "merchant_id": ["nunique"],
        "purchase_date": ["min", "max"],
    }
)

hist_agg.columns = ["_".join(col).strip() for col in hist_agg.columns.values]
hist_agg.reset_index(inplace=True)

new_agg = new_merchant.groupby("card_id").agg(
    {
        "purchase_amount": ["count", "mean", "min", "max", "sum"],
        "installments": ["mean", "sum"],
        "month_lag": ["mean", "min", "max"],
        "category_1": ["mean"],
        "category_2": ["mean"],
        "category_3": ["mean"],
        "state_id": ["nunique"],
        "city_id": ["nunique"],
        "merchant_category_id": ["nunique"],
        "merchant_id": ["nunique"],
        "purchase_date": ["min", "max"],
    }
)
new_agg.columns = ["_".join(col).strip() for col in new_agg.columns.values]
new_agg.reset_index(inplace=True)

df = train.merge(hist_agg, on="card_id", how="left")
df = df.merge(new_agg, on="card_id", how="left")

df = df.fillna(0)

y = df["target"].values
card_ids = df["card_id"].values

drop_cols = ["card_id", "first_active_month", "target"]
X = df.drop(columns=drop_cols)

for col in X.columns:
    if not pd.api.types.is_numeric_dtype(X[col]):
        X[col] = pd.Categorical(X[col]).codes

X = X.values

kf = KFold(n_splits=5, shuffle=True, random_state=42)

oof_lgb = np.zeros(len(y))
oof_xgb = np.zeros(len(y))
oof_ensemble = np.zeros(len(y))

for fold, (trn_idx, val_idx) in enumerate(kf.split(X)):
    X_train, y_train = X[trn_idx], y[trn_idx]
    X_val, y_val = X[val_idx], y[val_idx]

    lgb_train = lgb.Dataset(X_train, y_train)
    lgb_val = lgb.Dataset(X_val, y_val, reference=lgb_train)
    lgb_params = {
        "objective": "regression",
        "metric": "rmse",
        "boosting_type": "gbdt",
        "num_leaves": 31,
        "learning_rate": 0.05,
        "feature_fraction": 0.9,
        "bagging_fraction": 0.8,
        "bagging_freq": 5,
        "verbose": -1,
        "seed": 42,
        "n_jobs": 1,
    }
    lgb_model = lgb.train(
        lgb_params,
        lgb_train,
        num_boost_round=300,
        valid_sets=[lgb_val],
    )
    oof_lgb[val_idx] = lgb_model.predict(X_val)

    xgb_train = xgb.DMatrix(X_train, label=y_train)
    xgb_val = xgb.DMatrix(X_val, label=y_val)
    xgb_params = {
        "objective": "reg:squarederror",
        "eval_metric": "rmse",
        "eta": 0.05,
        "max_depth": 6,
        "subsample": 0.8,
        "colsample_bytree": 0.9,
        "seed": 42,
        "nthread": 1,
    }
    xgb_model = xgb.train(
        xgb_params,
        xgb_train,
        num_boost_round=300,
        evals=[(xgb_train, "train"), (xgb_val, "val")],
        verbose_eval=False,
    )
    oof_xgb[val_idx] = xgb_model.predict(xgb_val)

oof_ensemble = (oof_lgb + oof_xgb) / 2

rmse = np.sqrt(mean_squared_error(y, oof_ensemble))

print(f"Final Validation Score: {rmse:.6f}")
