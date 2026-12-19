
import pandas as pd
import numpy as np
from sklearn.model_selection import KFold
from sklearn.metrics import mean_squared_error
import lightgbm as lgb
import xgboost as xgb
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


def aggregate_transactions(df, prefix):
    df = df.sort_values(["card_id", "purchase_date"]).reset_index(drop=True)
    agg_dict = {
        "purchase_amount": ["sum", "mean", "std", "min", "max"],
        "installments": ["sum", "mean", "std"],
        "purchase_date": ["min", "max"],
    }
    agg_df = df.groupby("card_id").agg(agg_dict)
    agg_df.columns = [f"{prefix}_{col[0]}_{col[1]}" for col in agg_df.columns]
    return agg_df.reset_index()


hist_agg = aggregate_transactions(historical, "hist")
new_agg = aggregate_transactions(new_merchant, "new_merchant")

train = train.merge(hist_agg, on="card_id", how="left")
train = train.merge(new_agg, on="card_id", how="left")

merchant_cols = [col for col in merchants.columns if col != "merchant_id"]
merchant_agg = merchants.groupby("merchant_id").agg(
    {
        col: (
            "mean"
            if merchants[col].dtype in ["int64", "float64"]
            else lambda x: x.mode()[0] if len(x.mode()) > 0 else 0
        )
        for col in merchant_cols
    }
)
merchant_agg.columns = [f"merchant_{col}" for col in merchant_agg.columns]
merchant_agg = merchant_agg.reset_index()


def join_merchant_features(trans_df, merchant_df):
    trans_df = trans_df.merge(merchant_df, on="merchant_id", how="left")
    return trans_df


hist_m = join_merchant_features(historical, merchants)
new_m = join_merchant_features(new_merchant, merchants)


def aggregate_merchant_features(df, prefix):
    cat_cols = [
        col for col in df.columns if not pd.api.types.is_numeric_dtype(df[col])
    ]
    num_cols = [
        col for col in df.columns if col not in cat_cols + ["card_id", "merchant_id"]
    ]

    agg_dict = {}
    for col in num_cols:
        agg_dict[col] = ["mean", "std"]
    for col in cat_cols:
        agg_dict[col] = lambda x: x.mode()[0] if len(x.mode()) > 0 else 0

    agg_df = df.groupby("card_id").agg(agg_dict)
    agg_df.columns = [f"{prefix}_merchant_{col[0]}_{col[1]}" for col in agg_df.columns]
    return agg_df.reset_index()


hist_merchant_agg = aggregate_merchant_features(hist_m, "hist")
new_merchant_agg = aggregate_merchant_features(new_m, "new_merchant")

train = train.merge(hist_merchant_agg, on="card_id", how="left")
train = train.merge(new_merchant_agg, on="card_id", how="left")

train = train.fillna(0)

for col in train.select_dtypes(include=["object"]).columns:
    train[col] = train[col].astype("category").cat.codes

X = train.drop(["card_id", "target"], axis=1)
y = train["target"]

X = X.replace([np.inf, -np.inf], 0)

kf = KFold(n_splits=5, shuffle=True, random_state=42)

oof_lgb = np.zeros(len(y))
oof_xgb = np.zeros(len(y))
oof_ensemble = np.zeros(len(y))

X_np = X.values.astype(np.float32)
y_np = y.values.astype(np.float32)

for fold, (train_idx, val_idx) in enumerate(kf.split(X)):
    X_train, X_val = X.iloc[train_idx], X.iloc[val_idx]
    y_train, y_val = y.iloc[train_idx], y.iloc[val_idx]

    X_train_np, X_val_np = X_np[train_idx], X_np[val_idx]
    y_train_np, y_val_np = y_np[train_idx], y_np[val_idx]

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

    xgb_train = xgb.DMatrix(X_train_np, label=y_train_np)
    xgb_val = xgb.DMatrix(X_val_np, label=y_val_np)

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
        verbose_eval=0,
    )

    oof_xgb[val_idx] = xgb_model.predict(xgb.DMatrix(X_val_np))

    oof_ensemble[val_idx] = (oof_lgb[val_idx] + oof_xgb[val_idx]) / 2

rmse = np.sqrt(mean_squared_error(y, oof_ensemble))
print(f"Final Validation Score: {rmse:.6f}")

