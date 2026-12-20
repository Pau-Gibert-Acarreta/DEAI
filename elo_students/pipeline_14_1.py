import pandas as pd
import numpy as np
from sklearn.model_selection import KFold
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
import lightgbm as lgb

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

merchant_numeric = [
    col
    for col in merchants.columns
    if merchants[col].dtype in ["int64", "float64", "int32", "float32"]
    and col != "merchant_id"
]
merchant_categorical = [
    col for col in merchants.columns if col not in merchant_numeric + ["merchant_id"]
]

merchant_agg = merchants.groupby("merchant_id")[merchant_numeric].agg(
    ["mean", "std", "min", "max", "count"]
)
merchant_agg.columns = ["_".join(col).strip() for col in merchant_agg.columns.values]

merchant_cat_agg = merchants.groupby("merchant_id")[merchant_categorical].agg(
    lambda x: x.nunique() if len(x) > 0 else 0
)
merchant_cat_agg.columns = [
    "_".join(col).strip() for col in merchant_cat_agg.columns.values
]

merchants_agg = pd.concat([merchant_agg, merchant_cat_agg], axis=1).reset_index()
merchants_agg.columns = [
    "merchant_" + col if col != "merchant_id" else col for col in merchants_agg.columns
]


def safe_aggregate(df, group_col, numeric_cols, categorical_cols):
    """Aggregate numeric columns with stats, categorical with counts"""
    df = df.copy()
    for col in numeric_cols:
        df[col] = df[col].replace([np.inf, -np.inf], np.nan)

    numeric_agg = df.groupby(group_col)[numeric_cols].agg(
        ["sum", "mean", "std", "min", "max", "count"]
    )
    numeric_agg.columns = ["_".join(col).strip() for col in numeric_agg.columns.values]

    categorical_agg = df.groupby(group_col)[categorical_cols].agg(
        lambda x: x.nunique() if len(x) > 0 else 0
    )
    categorical_agg.columns = [
        "_".join(col).strip() for col in categorical_agg.columns.values
    ]

    return pd.concat([numeric_agg, categorical_agg], axis=1).reset_index()


hist_numeric = ["purchase_amount", "installments", "month_lag"]
hist_categorical = [
    col
    for col in historical.columns
    if col not in hist_numeric + ["card_id", "merchant_id"]
]

hist_agg = safe_aggregate(historical, "card_id", hist_numeric, hist_categorical)
hist_agg.columns = [
    "hist_" + col if col != "card_id" else col for col in hist_agg.columns
]

new_numeric = ["purchase_amount", "installments", "month_lag"]
new_categorical = [
    col
    for col in new_merchant.columns
    if col not in new_numeric + ["card_id", "merchant_id"]
]

new_agg = safe_aggregate(new_merchant, "card_id", new_numeric, new_categorical)
new_agg.columns = ["new_" + col if col != "card_id" else col for col in new_agg.columns]

df = train.merge(hist_agg, on="card_id", how="left")
df = df.merge(new_agg, on="card_id", how="left")

hist_merchants = historical[["card_id", "merchant_id"]].drop_duplicates()
hist_merchants["hist_merchant_count"] = 1
hist_merchants_agg = (
    hist_merchants.groupby("card_id")["hist_merchant_count"].sum().reset_index()
)

hist_merchant_features = historical.merge(merchants_agg, on="merchant_id", how="left")
hist_merchant_numeric = [
    col
    for col in hist_merchant_features.columns
    if hist_merchant_features[col].dtype in ["int64", "float64", "int32", "float32"]
    and col not in ["card_id", "merchant_id"]
]
hist_merchant_agg = hist_merchant_features.groupby("card_id")[
    hist_merchant_numeric
].agg(["mean", "std", "min", "max", "count"])
hist_merchant_agg.columns = [
    "_".join(col).strip() for col in hist_merchant_agg.columns.values
]
hist_merchant_agg.columns = [
    "hist_merchant_" + col for col in hist_merchant_agg.columns
]

new_merchant_features = new_merchant.merge(merchants_agg, on="merchant_id", how="left")
new_merchant_numeric = [
    col
    for col in new_merchant_features.columns
    if new_merchant_features[col].dtype in ["int64", "float64", "int32", "float32"]
    and col not in ["card_id", "merchant_id"]
]
new_merchant_agg = new_merchant_features.groupby("card_id")[new_merchant_numeric].agg(
    ["mean", "std", "min", "max", "count"]
)
new_merchant_agg.columns = [
    "_".join(col).strip() for col in new_merchant_agg.columns.values
]
new_merchant_agg.columns = ["new_merchant_" + col for col in new_merchant_agg.columns]

df = df.merge(hist_merchant_agg, on="card_id", how="left")
df = df.merge(new_merchant_agg, on="card_id", how="left")
df = df.merge(hist_merchants_agg, on="card_id", how="left")

df = df.replace([np.inf, -np.inf], np.nan)

df = df.fillna(0)

feature_cols = [col for col in df.columns if col not in ["card_id", "target"]]
numeric_feature_cols = [
    col for col in feature_cols if pd.api.types.is_numeric_dtype(df[col])
]
X_numeric = df[numeric_feature_cols]
y = df["target"]

kf = KFold(n_splits=5, shuffle=True, random_state=42)

oof_lgb = np.zeros(len(y))
oof_ridge = np.zeros(len(y))
oof_ensemble = np.zeros(len(y))

for fold, (train_idx, val_idx) in enumerate(kf.split(X_numeric)):
    X_train, X_val = X_numeric.iloc[train_idx], X_numeric.iloc[val_idx]
    y_train, y_val = y.iloc[train_idx], y.iloc[val_idx]

    p_low, p_high = X_train.quantile(0.01), X_train.quantile(0.99)
    X_train = X_train.clip(p_low, p_high, axis=1)
    X_val = X_val.clip(p_low, p_high, axis=1)

    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_val_s = scaler.transform(X_val)

    lgb_model = lgb.LGBMRegressor(
        n_estimators=300,
        learning_rate=0.05,
        num_leaves=31,
        subsample=0.8,
        colsample_bytree=0.8,
        random_state=42,
        n_jobs=1,
    )
    lgb_model.fit(X_train, y_train)
    oof_lgb[val_idx] = lgb_model.predict(X_val)

    ridge_model = Ridge(alpha=1.0)
    ridge_model.fit(X_train_s, y_train)
    oof_ridge[val_idx] = ridge_model.predict(X_val_s)

    oof_ensemble[val_idx] = (oof_lgb[val_idx] + oof_ridge[val_idx]) / 2

rmse = np.sqrt(np.mean((y - oof_ensemble) ** 2))
print(f"Final Validation Score: {rmse:.6f}")
