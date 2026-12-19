from settings import DATA_ROOT, SAMPLE_FRACTION, SAMPLE_SEED
import numpy as np
import pandas as pd
from sklearn.model_selection import KFold
from sklearn.ensemble import VotingRegressor, ExtraTreesRegressor
from sklearn.linear_model import Ridge
from lightgbm import LGBMRegressor
from xgboost import XGBRegressor
from catboost import CatBoostRegressor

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
hist = hist[hist["card_id"].isin(card_ids)].reset_index(drop=True)
new = pd.read_parquet(DATA_ROOT / "new_merchant_transactions")
new = new[new["card_id"].isin(card_ids)].reset_index(drop=True)

kept_merchants = set(hist["merchant_id"]) | set(new["merchant_id"])
merchants = pd.read_parquet(DATA_ROOT / "merchants")
merchants = merchants[merchants["merchant_id"].isin(kept_merchants)].reset_index(drop=True)

reference_date = pd.Timestamp("2018-01-01")
YN = {"Y": 1, "N": 0}
for df in (hist, new):
    df["authorized_flag"] = df["authorized_flag"].map(YN)
    df["category_1"] = df["category_1"].map(YN)
    df["purchase_date"] = pd.to_datetime(df["purchase_date"])
    df["purchase_days"] = (reference_date - df["purchase_date"]).dt.days


def aggregate(df, prefix):
    g = df.groupby("card_id").agg(
        count=("purchase_amount", "count"),
        amount_sum=("purchase_amount", "sum"),
        amount_mean=("purchase_amount", "mean"),
        amount_std=("purchase_amount", "std"),
        amount_min=("purchase_amount", "min"),
        amount_max=("purchase_amount", "max"),
        installments_mean=("installments", "mean"),
        month_lag_mean=("month_lag", "mean"),
        days_min=("purchase_days", "min"),
        days_max=("purchase_days", "max"),
    )
    g.columns = [prefix + c for c in g.columns]
    return g.reset_index()


train["card_age_days"] = (
    reference_date - pd.to_datetime(train["first_active_month"], format="%Y-%m")
).dt.days
data = train.merge(aggregate(hist, "hist_"), on="card_id", how="left").merge(
    aggregate(new, "new_"), on="card_id", how="left"
)
feature_cols = [
    c for c in data.columns if c not in ["card_id", "first_active_month", "target"]
]
X = data[feature_cols].astype("float32")
y = data["target"].values

del hist, new, merchants


def make_lgb(**kw):
    p = dict(
        n_estimators=300, learning_rate=0.05, n_jobs=1, random_state=42, verbose=-1
    )
    p.update(kw)
    return LGBMRegressor(**p)


def make_xgb(**kw):
    p = dict(n_estimators=300, learning_rate=0.05, n_jobs=1, random_state=42)
    p.update(kw)
    return XGBRegressor(**p)


def make_cat(**kw):
    p = dict(
        iterations=300, learning_rate=0.05, thread_count=1, random_state=42, verbose=0
    )
    p.update(kw)
    return CatBoostRegressor(**p, allow_writing_files=False)


def rmse(a, b):
    return float(np.sqrt(np.mean((np.asarray(a) - np.asarray(b)) ** 2)))


kf = KFold(n_splits=5, shuffle=True, random_state=42)
folds = list(kf.split(X))


def oof_predict(model_fn, Xd):
    oof = np.zeros(len(y))
    for tr, va in folds:
        m = model_fn()
        m.fit(Xd.iloc[tr], y[tr])
        oof[va] = m.predict(Xd.iloc[va])
    return oof


oof_lgb = oof_predict(make_lgb, X)
oof_xgb = oof_predict(make_xgb, X)
oof_cat = oof_predict(make_cat, X)

p1 = (oof_lgb + oof_xgb + oof_cat) / 3.0
s1 = rmse(y, p1)

p2 = 0.5 * oof_lgb + 0.3 * oof_xgb + 0.2 * oof_cat
s2 = rmse(y, p2)

p3 = np.median(np.vstack([oof_lgb, oof_xgb, oof_cat]), axis=0)
s3 = rmse(y, p3)

X_filled = X.fillna(-999)
oof4 = np.zeros(len(y))
for tr, va in folds:
    vr = VotingRegressor(
        [
            ("lgb", make_lgb()),
            ("xgb", make_xgb()),
            ("et", ExtraTreesRegressor(n_estimators=300, random_state=42, n_jobs=1)),
        ],
        n_jobs=1,
    )
    vr.fit(X_filled.iloc[tr], y[tr])
    oof4[va] = vr.predict(X_filled.iloc[va])
s4 = rmse(y, oof4)

oof5 = np.zeros(len(y))
for tr, va in folds:
    preds = []
    for seed in [0, 1, 2, 3, 4]:
        m = make_lgb(random_state=seed, colsample_bytree=0.7)
        m.fit(X.iloc[tr], y[tr])
        preds.append(m.predict(X.iloc[va]))
    oof5[va] = np.mean(preds, axis=0)
s5 = rmse(y, oof5)

oof6 = np.zeros(len(y))
for tr, va in folds:
    preds = []
    for nl in [15, 31, 63]:
        m = make_lgb(num_leaves=nl)
        m.fit(X.iloc[tr], y[tr])
        preds.append(m.predict(X.iloc[va]))
    oof6[va] = np.mean(preds, axis=0)
s6 = rmse(y, oof6)

oof7 = np.zeros(len(y))
inner_kf = KFold(n_splits=5, shuffle=True, random_state=42)
for tr, va in folds:
    X_tr = X.iloc[tr]
    y_tr = y[tr]
    inner_lgb = np.zeros(len(tr))
    inner_xgb = np.zeros(len(tr))
    for itr, iva in inner_kf.split(X_tr):
        m = make_lgb()
        m.fit(X_tr.iloc[itr], y_tr[itr])
        inner_lgb[iva] = m.predict(X_tr.iloc[iva])
        m = make_xgb()
        m.fit(X_tr.iloc[itr], y_tr[itr])
        inner_xgb[iva] = m.predict(X_tr.iloc[iva])
    meta_X = np.column_stack([inner_lgb, inner_xgb])
    ridge = Ridge()
    ridge.fit(meta_X, y_tr)
    meta_va = np.column_stack([oof_lgb[va], oof_xgb[va]])
    oof7[va] = ridge.predict(meta_va)
s7 = rmse(y, oof7)

p8 = (oof_lgb + oof_cat) / 2.0
s8 = rmse(y, p8)

best = min(s1, s2, s3, s4, s5, s6, s7, s8)
print(f"Final Validation Score: {best:.6f}")
