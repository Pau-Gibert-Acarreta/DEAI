import gc
import os
import random
import time
import warnings
import numpy as np
import pandas as pd
import lightgbm as lgb
from sklearn.metrics import mean_squared_error
from sklearn.model_selection import KFold
from settings import DATA_ROOT, SAMPLE_FRACTION, SAMPLE_SEED
warnings.filterwarnings("ignore")

SEED = 42
random.seed(SEED)
np.random.seed(SEED)

def ordinal_codes(series):
    """Integer codes for arbitrary categorical labels; NaN stays NaN."""
    codes = series.astype("category").cat.codes.astype("float32")
    return codes.where(codes >= 0)


train = pd.read_parquet(DATA_ROOT / "train")
if SAMPLE_FRACTION < 1:
    rows = np.sort(
        np.random.default_rng(SAMPLE_SEED).choice(
            len(train), size=round(len(train) * SAMPLE_FRACTION), replace=False
        )
    )
    train = train.iloc[rows].reset_index(drop=True)
card_ids = set(train["card_id"])

hist = pd.read_parquet(DATA_ROOT / "historical_transactions")
new = pd.read_parquet(DATA_ROOT / "new_merchant_transactions")
if SAMPLE_FRACTION < 1:
    hist = hist[hist["card_id"].isin(card_ids)].reset_index(drop=True)
    new = new[new["card_id"].isin(card_ids)].reset_index(drop=True)

train["card_id"] = train["card_id"].astype(str)
hist["purchase_date"] = pd.to_datetime(hist["purchase_date"])
new["purchase_date"] = pd.to_datetime(new["purchase_date"])
REF_DATE = max(hist["purchase_date"].max(), new["purchase_date"].max())


def preprocess_transactions(df):
    for col in ["authorized_flag", "category_1", "category_2", "category_3"]:
        if col in df.columns:
            if pd.api.types.is_numeric_dtype(df[col]):
                df[col] = pd.to_numeric(df[col], errors="coerce").astype("float32")
            else:
                df[col] = ordinal_codes(df[col])

    if "installments" in df.columns:
        inst = pd.to_numeric(df["installments"], errors="coerce")
        df["installments_anom"] = ((inst < 0) | (inst > 12)).astype("float32")
        df["installments"] = inst.where(inst.between(0, 12)).astype("float32")

    if "purchase_amount" in df.columns:
        df["purchase_amount"] = pd.to_numeric(
            df["purchase_amount"], errors="coerce"
        ).astype("float32")
    if "purchase_amount" in df.columns and "installments" in df.columns:
        df["price"] = (df["purchase_amount"] / (df["installments"] + 1.0)).astype(
            "float32"
        )
    if "month_lag" in df.columns:
        df["month_lag"] = pd.to_numeric(df["month_lag"], errors="coerce").astype(
            "float32"
        )

    df["purchase_days"] = (
        (df["purchase_date"] - REF_DATE).dt.total_seconds() / 86400.0
    ).astype("float32")
    if "month_lag" in df.columns:
        df["month_diff"] = (df["purchase_days"] // 30.0 + df["month_lag"]).astype(
            "float32"
        )

    df["purchase_month"] = df["purchase_date"].dt.month.astype("int8")
    df["purchase_hour"] = df["purchase_date"].dt.hour.astype("int8")
    df["purchase_dow"] = df["purchase_date"].dt.dayofweek.astype("int8")
    df["weekend"] = (df["purchase_dow"] >= 5).astype("int8")

    df["card_id"] = df["card_id"].astype("category")
    if "merchant_id" in df.columns:
        df["merchant_id"] = df["merchant_id"].astype("category")
    df.drop(columns=["purchase_date"], inplace=True)
    gc.collect()
    return df

hist = preprocess_transactions(hist)
new = preprocess_transactions(new)


def aggregate_transactions(df, prefix):
    agg_spec = {
        "purchase_amount": ["sum", "mean", "std", "min", "max"],
        "installments": ["sum", "mean", "std", "min", "max"],
        "installments_anom": ["mean"],
        "month_lag": ["mean", "std", "min", "max"],
        "month_diff": ["mean", "std", "min", "max"],
        "purchase_days": ["mean", "std", "min", "max"],
        "category_1": ["mean", "sum"],
        "category_2": ["mean", "std"],
        "category_3": ["mean", "std"],
        "price": ["mean", "std"],
        "purchase_hour": ["mean", "nunique"],
        "weekend": ["mean"],
        "purchase_month": ["nunique"],
        "purchase_dow": ["nunique"],
    }
    if "authorized_flag" in df.columns:
        agg_spec["authorized_flag"] = ["mean", "sum"]
    for col in [
        "merchant_id",
        "merchant_category_id",
        "subsector_id",
        "city_id",
        "state_id",
    ]:
        if col in df.columns:
            agg_spec[col] = ["nunique"]
    agg_spec = {c: funcs for c, funcs in agg_spec.items() if c in df.columns}

    grouped = df.groupby("card_id", observed=True)
    counts = grouped.size()
    agg = grouped.agg(agg_spec)
    agg.columns = [f"{prefix}{c}_{fn}" for c, fn in agg.columns.values]
    agg[prefix + "count"] = counts
    out = agg.reset_index()
    out["card_id"] = out["card_id"].astype(str)
    return out

hist_agg = aggregate_transactions(hist, "hist_")
del hist
gc.collect()
new_agg = aggregate_transactions(new, "new_")
del new
gc.collect()

train["first_active_month"] = pd.to_datetime(train["first_active_month"])
train["first_active_days"] = (
    train["first_active_month"] - pd.Timestamp("2017-01-01")
).dt.days.astype("float32")
train["card_tenure_days"] = (REF_DATE - train["first_active_month"]).dt.days.astype(
    "float32"
)
for col in ["feature_1", "feature_2", "feature_3"]:
    if col in train.columns:
        train[col] = pd.to_numeric(train[col], errors="coerce").astype("float32")

data = train.merge(hist_agg, on="card_id", how="left").merge(
    new_agg, on="card_id", how="left"
)
del hist_agg, new_agg
gc.collect()

if "hist_count" in data.columns and "new_count" in data.columns:
    data["new_to_hist_txn_ratio"] = data["new_count"] / (data["hist_count"] + 1.0)
if (
    "hist_purchase_amount_sum" in data.columns
    and "new_purchase_amount_sum" in data.columns
):
    data["new_to_hist_amount_ratio"] = data["new_purchase_amount_sum"] / (
        data["hist_purchase_amount_sum"].abs() + 1.0
    )

y = data["target"].values.astype(np.float64)
X = data.drop(
    columns=[
        c for c in ["card_id", "first_active_month", "target"] if c in data.columns
    ]
)
for col in X.columns:
    if not pd.api.types.is_numeric_dtype(X[col]):
        X[col] = pd.to_numeric(X[col], errors="coerce")
X = X.astype("float32").replace([np.inf, -np.inf], np.nan)
feature_names = [str(c) for c in X.columns]

LGB_PARAMS = {
    "objective": "regression",
    "metric": "rmse",
    "learning_rate": 0.06,
    "num_leaves": 63,
    "min_data_in_leaf": 100,
    "feature_fraction": 0.7,
    "bagging_fraction": 0.8,
    "bagging_freq": 1,
    "lambda_l1": 0.1,
    "lambda_l2": 5.0,
    "seed": SEED,
    "feature_fraction_seed": SEED,
    "bagging_seed": SEED,
    "data_random_seed": SEED,
    "num_threads": 1,
    "force_row_wise": True,
    "verbosity": -1,
}
NUM_ROUNDS = 700

kf = KFold(n_splits=5, shuffle=True, random_state=42)
oof = np.zeros(len(X), dtype=np.float64)
last_model = None
for fold, (tr_idx, va_idx) in enumerate(kf.split(X), 1):
    X_tr, X_va = X.iloc[tr_idx], X.iloc[va_idx]
    y_tr, y_va = y[tr_idx], y[va_idx]
    dtrain = lgb.Dataset(X_tr, label=y_tr, feature_name=feature_names)
    model = lgb.train(LGB_PARAMS, dtrain, num_boost_round=NUM_ROUNDS)
    oof[va_idx] = model.predict(X_va, num_iteration=NUM_ROUNDS)
    last_model = model
    print(
        f"    fold {fold}: rmse = {np.sqrt(mean_squared_error(y_va, oof[va_idx])):.5f}"
        ,
        flush=True,
    )

pooled_rmse = float(np.sqrt(mean_squared_error(y, oof)))
print(f"Final Validation Score: {pooled_rmse:.6f}")

