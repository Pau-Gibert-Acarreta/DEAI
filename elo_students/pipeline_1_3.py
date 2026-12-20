import os
import gc
import time
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.model_selection import KFold
import pyarrow as _pa
from settings import DATA_ROOT, SAMPLE_FRACTION, SAMPLE_SEED
SEED = 42

def as_datetime(s):
    if pd.api.types.is_datetime64_any_dtype(s):
        return s
    return pd.to_datetime(s)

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
hist["purchase_date"] = as_datetime(hist["purchase_date"])
new["purchase_date"] = as_datetime(new["purchase_date"])
REF = max(hist["purchase_date"].max(), new["purchase_date"].max())

def prepare(df):
    """Row-level, target-free transaction features."""
    if "authorized_flag" in df.columns:
        df["authorized_flag"] = (df["authorized_flag"] == "Y").astype("int8")
    else:
        df["authorized_flag"] = np.ones(len(df), dtype="int8")
    df["category_1"] = (df["category_1"] == "Y").astype("int8")
    if "category_3" in df.columns:
        df["category_3"] = (
            df["category_3"].map({"A": 0, "B": 1, "C": 2}).astype("float32")
        )

    df["days"] = (REF - df["purchase_date"]).dt.days.astype("int32")
    df["month_diff"] = (df["month_lag"] + df["days"] / 30.44).astype("float32")

    inst = df["installments"].astype("float32")
    inst = inst.where(inst > 0, np.float32(1.0))
    df["price"] = (df["purchase_amount"] / inst).astype("float32")
    with np.errstate(divide="ignore", invalid="ignore"):
        amr = df["purchase_amount"] / (df["month_diff"] + 1.0)
    df["amount_month_ratio"] = amr.replace([np.inf, -np.inf], np.nan).astype("float32")

    df["weekend"] = (df["purchase_date"].dt.dayofweek >= 5).astype("int8")
    df["dow"] = df["purchase_date"].dt.dayofweek.astype("int8")
    df["hour"] = df["purchase_date"].dt.hour.astype("int8")
    df["month"] = df["purchase_date"].dt.month.astype("int8")

    df["purchase_amount"] = df["purchase_amount"].astype("float32")
    df["installments"] = df["installments"].astype("float32")
    return df


AGG_SPEC = {
    "card_id": ["size"],
    "authorized_flag": ["mean"],
    "category_1": ["mean", "sum"],
    "category_2": ["mean", "nunique"],
    "category_3": ["mean", "nunique"],
    "weekend": ["mean"],
    "dow": ["mean"],
    "hour": ["mean", "std"],
    "month": ["mean", "nunique"],
    "purchase_amount": ["sum", "mean", "std", "max", "min"],
    "installments": ["sum", "mean", "std", "max"],
    "month_lag": ["mean", "std", "min", "max", "nunique"],
    "days": ["mean", "std", "min", "max", "nunique"],
    "month_diff": ["mean", "std", "min", "max"],
    "price": ["mean", "std", "max"],
    "amount_month_ratio": ["mean", "std", "max"],
    "merchant_id": ["nunique"],
    "merchant_category_id": ["nunique"],
    "subsector_id": ["nunique"],
    "city_id": ["nunique"],
    "state_id": ["nunique"],
}

RECENT_DAYS = 90
RECENT_SPEC = {
    "card_id": ["size"],
    "purchase_amount": ["sum", "mean"],
    "installments": ["mean"],
    "month_lag": ["mean", "min"],
    "merchant_id": ["nunique"],
    "days": ["mean", "max"],
    "category_1": ["mean"],
}

SPLIT_SPEC = {
    "purchase_amount": ["size", "sum", "mean", "std", "max", "min"],
    "installments": ["sum", "mean", "max"],
    "month_lag": ["mean", "std", "min", "max"],
    "days": ["mean", "min", "max"],
    "month_diff": ["mean", "min", "max"],
    "category_1": ["mean", "sum"],
    "category_3": ["mean"],
    "merchant_id": ["nunique"],
    "merchant_category_id": ["nunique"],
}

LAG_SPEC = {
    "purchase_amount": ["size", "sum", "mean"],
    "installments": ["sum", "mean"],
    "days": ["mean"],
    "merchant_id": ["nunique"],
}


def aggregate(df, prefix, spec):
    agg = df.groupby("card_id", sort=False).agg(spec)
    agg.columns = [f"{prefix}{c[0]}_{c[1]}" for c in agg.columns]
    return agg.reset_index()


hist = prepare(hist)
hist_agg = aggregate(hist, "hist_", AGG_SPEC)

sp = hist.groupby(["card_id", "authorized_flag"], sort=False).agg(SPLIT_SPEC)
sp.columns = [f"{c[0]}_{c[1]}" for c in sp.columns]
sp = sp.reset_index()
_split_cols = [c for c in sp.columns if c not in ("card_id", "authorized_flag")]
auth_agg = sp.loc[sp["authorized_flag"] == 1, ["card_id"] + _split_cols].copy()
auth_agg.columns = ["card_id"] + ["auth_" + c for c in _split_cols]
unauth_agg = sp.loc[sp["authorized_flag"] == 0, ["card_id"] + _split_cols].copy()
unauth_agg.columns = ["card_id"] + ["unauth_" + c for c in _split_cols]
del sp
gc.collect()

hist["lagb"] = np.select(
    [hist["month_lag"] >= 0, hist["month_lag"] >= -2, hist["month_lag"] >= -5],
    [0, 1, 2],
    default=3,
).astype("int8")
_lg = hist.groupby(["card_id", "lagb"], sort=False).agg(LAG_SPEC)
_lg.columns = [f"{c[0]}_{c[1]}" for c in _lg.columns]
_uw = _lg.unstack(level=1)
_uw.columns = [f"lagw{c[1]}_{c[0]}" for c in _uw.columns]
lagw_agg = _uw.reset_index()
del _lg, _uw
gc.collect()

recent = hist[hist["days"] <= RECENT_DAYS]
rec_agg = aggregate(recent, "rec_", RECENT_SPEC)
del hist, recent
gc.collect()

new = prepare(new)
new_agg = aggregate(new, "new_", AGG_SPEC)
del new
gc.collect()

fam = as_datetime(train["first_active_month"])
train["fa_days"] = (REF - fam).dt.days.astype("float32")
train["fa_month"] = fam.dt.month.astype("float32")
train["fa_year"] = fam.dt.year.astype("float32")

data = (
    train.merge(hist_agg, on="card_id", how="left")
    .merge(new_agg, on="card_id", how="left")
    .merge(rec_agg, on="card_id", how="left")
    .merge(auth_agg, on="card_id", how="left")
    .merge(unauth_agg, on="card_id", how="left")
    .merge(lagw_agg, on="card_id", how="left")
)
del hist_agg, new_agg, rec_agg, auth_agg, unauth_agg, lagw_agg
gc.collect()

with np.errstate(divide="ignore", invalid="ignore"):
    data["ratio_count"] = data["hist_card_id_size"] / (data["new_card_id_size"] + 1.0)
    data["ratio_amount"] = data["hist_purchase_amount_sum"] / (
        data["new_purchase_amount_sum"] + 1.0
    )
    data["new_amount_per_merchant"] = (
        data["new_purchase_amount_sum"] / data["new_merchant_id_nunique"]
    )
    data["unauth_count_ratio"] = data["unauth_purchase_amount_size"] / (
        data["hist_card_id_size"] + 1.0
    )
    data["unauth_amount_ratio"] = data["unauth_purchase_amount_sum"] / (
        data["hist_purchase_amount_sum"] + 1.0
    )
    data["lagw_recent3_count_share"] = (
        data["lagw0_purchase_amount_size"].fillna(0)
        + data["lagw1_purchase_amount_size"].fillna(0)
    ) / data["hist_card_id_size"]
    data["lagw_recent3_amount_share"] = (
        data["lagw0_purchase_amount_sum"].fillna(0)
        + data["lagw1_purchase_amount_sum"].fillna(0)
    ) / data["hist_purchase_amount_sum"]

y = data["target"].to_numpy(dtype=np.float64)
X = data.drop(columns=["card_id", "first_active_month", "target"])
X = X.replace([np.inf, -np.inf], np.nan)
kf = KFold(n_splits=5, shuffle=True, random_state=SEED)
oof = np.zeros(len(X), dtype=np.float64)

for fold, (tr_idx, va_idx) in enumerate(kf.split(X)):
    model = HistGradientBoostingRegressor(
        learning_rate=0.06,
        max_iter=700,
        max_leaf_nodes=63,
        min_samples_leaf=50,
        l2_regularization=1.0,
        max_bins=255,
        early_stopping=False,
        random_state=SEED,
    )
    model.fit(X.iloc[tr_idx], y[tr_idx])
    oof[va_idx] = model.predict(X.iloc[va_idx])
    fold_rmse = float(np.sqrt(np.mean((y[va_idx] - oof[va_idx]) ** 2)))
    print(f"fold {fold}: rmse={fold_rmse:.5f}")
rmse = float(np.sqrt(np.mean((y - oof) ** 2)))
print(f"Final Validation Score: {rmse:.6f}")

