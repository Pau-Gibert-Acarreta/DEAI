import gc
import numpy as np
import pandas as pd
from catboost import CatBoostRegressor
from sklearn.model_selection import KFold
from settings import DATA_ROOT, SAMPLE_FRACTION, SAMPLE_SEED
SEED = 42

def parse_dt(s, formats):
    """Robust datetime parsing: skip if already datetime, else try formats in order."""
    if pd.api.types.is_datetime64_any_dtype(s):
        return s
    for f in list(formats) + ["ISO8601"]:
        try:
            return pd.to_datetime(s, format=f)
        except (ValueError, TypeError):
            continue
    return pd.to_datetime(s)


train = pd.read_parquet(DATA_ROOT / "train")
if SAMPLE_FRACTION < 1:
    rows = np.sort(
        np.random.default_rng(SAMPLE_SEED).choice(
            len(train), size=round(len(train) * SAMPLE_FRACTION), replace=False
        )
    )
    train = train.iloc[rows].reset_index(drop=True)
train["first_active_month"] = parse_dt(
    train["first_active_month"], ("%Y-%m", "%Y-%m-%d", "%Y-%m-%d %H:%M:%S")
)
train["card_id"] = train["card_id"].astype(str)
card_ids = set(train["card_id"])
y = train["target"].values.astype(np.float64)


def prep(path):
    df = pd.read_parquet(path)
    if SAMPLE_FRACTION < 1:
        df = df[df["card_id"].isin(card_ids)].reset_index(drop=True)
    df["purchase_date"] = parse_dt(
        df["purchase_date"], ("%Y-%m-%d %H:%M:%S", "%Y-%m-%d", "%Y-%m")
    )
    df["card_id"] = df["card_id"].astype("category")
    if "merchant_id" in df.columns:
        df["merchant_id"] = df["merchant_id"].astype("category")
    if "authorized_flag" in df.columns:
        df["authorized_flag"] = (
            df["authorized_flag"].map({"Y": 1.0, "N": 0.0}).astype("float32")
        )
    if "category_1" in df.columns:
        df["category_1"] = df["category_1"].map({"Y": 1.0, "N": 0.0}).astype("float32")
    if "category_3" in df.columns:
        df["category_3"] = (
            df["category_3"].map({"A": 0.0, "B": 1.0, "C": 2.0}).astype("float32")
        )
    if "category_2" in df.columns:
        df["category_2"] = df["category_2"].fillna(0).astype("float32")
    df["purchase_amount"] = df["purchase_amount"].astype("float32")
    df["installments"] = df["installments"].astype("float32")
    df["month_lag"] = df["month_lag"].astype("float32")
    return df


hist = prep(DATA_ROOT / "historical_transactions")
new = prep(DATA_ROOT / "new_merchant_transactions")
kept_merchants = set(hist["merchant_id"].dropna().astype(str)) | set(
    new["merchant_id"].dropna().astype(str)
)
ref_date = max(hist["purchase_date"].max(), new["purchase_date"].max())


def pooled_cat_mean(tables, key="merchant_category_id"):
    """Global mean purchase_amount per merchant_category_id over pooled tables
    (target-free, computed once on all rows)."""
    agg = None
    for t in tables:
        if key not in t.columns:
            continue
        s = t.groupby(key, observed=True)["purchase_amount"].agg(["sum", "count"])
        agg = s if agg is None else agg.add(s, fill_value=0)
    if agg is None or len(agg) == 0:
        return None
    cnt = agg["count"].replace(0, np.nan)
    return (agg["sum"] / cnt).astype("float32")


def map_levels(col, levels):
    """Fast mapping of per-category level onto a (large) transaction column."""
    cats = levels.index.to_numpy()
    codes = pd.Categorical(col, categories=cats).codes
    vals = levels.to_numpy(dtype="float32")
    out = vals[np.where(codes >= 0, codes, 0)]
    if (codes < 0).any():
        out[codes < 0] = np.nan
    return out


cat_mean = pooled_cat_mean([hist, new])


def auth_split_features(df, ref):
    """Aggregate historical purchases separately for authorized (Y) and unauthorized (N)."""
    if "authorized_flag" not in df.columns:
        return None
    df["recency"] = (ref - df["purchase_date"]).dt.days.astype("float32")

    g = df.groupby(["card_id", "authorized_flag"], observed=True, sort=False)
    spec = {
        "purchase_amount": ["count", "sum", "mean", "std"],
        "month_lag": ["mean", "min", "max"],
        "recency": ["mean", "min", "max"],
        "installments": ["mean"],
    }
    for col in ["category_1", "category_2", "category_3"]:
        if col in df.columns:
            spec[col] = ["mean"]
    out = g.agg(spec)
    out.columns = ["_".join(c) for c in out.columns]
    if "merchant_id" in df.columns:
        merch = g["merchant_id"].nunique()
        merch.name = "n_merch"
        out = out.join(merch)
    out = out.reset_index()
    out["card_id"] = out["card_id"].astype(str)

    wide = None
    for flag, pref in ((1.0, "ha_"), (0.0, "hn_")):
        part = out[out["authorized_flag"] == flag].drop(columns="authorized_flag")
        part = part.set_index("card_id")
        part.columns = [pref + c for c in part.columns]
        wide = part if wide is None else wide.join(part, how="outer")
    wide = wide.reset_index()

    hc = wide["ha_purchase_amount_count"].fillna(0.0)
    nc = wide["hn_purchase_amount_count"].fillna(0.0)
    hs = wide["ha_purchase_amount_sum"].fillna(0.0)
    ns = wide["hn_purchase_amount_sum"].fillna(0.0)
    wide["unauth_count_ratio"] = (nc / (hc + nc + 1.0)).astype("float32")
    wide["unauth_amount_ratio"] = (ns / (hs + ns + 1.0)).astype("float32")
    return wide


a_feats = auth_split_features(hist, ref_date)

def recent_features(df, ref, prefix="h_"):
    """Per-card recent engagement from historical purchases: activity in the last 90
    calendar days (count, purchase_amount sum/mean), in the current statement month
    (month_lag == 0: count, sum) and in the last three statement months
    (month_lag >= -2: count, sum). Target-free, computed once on all rows."""
    rec = (ref - df["purchase_date"]).dt.days.astype("float32")
    tmp = pd.DataFrame(
        {
            "card_id": df["card_id"].values,
            "amount": df["purchase_amount"].values,
            "rec": rec.values,
            "lag": df["month_lag"].values,
        }
    )
    slices = [
        ("recent90", tmp["rec"] <= 90.0, ["count", "sum", "mean"]),
        ("lag0", tmp["lag"] == 0.0, ["count", "sum"]),
        ("lagm2", tmp["lag"] >= -2.0, ["count", "sum"]),
    ]
    out = None
    for name, mask, stats in slices:
        if not bool(mask.any()):
            continue
        sub = tmp[mask]
        agg = sub.groupby("card_id", observed=True, sort=False)["amount"].agg(stats)
        agg.columns = [prefix + name + "_" + s for s in stats]
        agg.index = agg.index.astype(str)
        out = agg if out is None else out.join(agg, how="outer")
        del sub
    del tmp
    gc.collect()
    if out is None:
        return None
    out = out.reset_index()
    if "card_id" not in out.columns:
        out = out.rename(columns={"index": "card_id"})
    out["card_id"] = out["card_id"].astype(str)
    return out


r_feats = recent_features(hist, ref_date)


def to_num(s, mapping=None):
    """Encode a possibly string column to float32 (explicit map, else category codes)."""
    if pd.api.types.is_numeric_dtype(s):
        return s.astype("float32")
    if mapping is not None:
        out = s.map(mapping)
        if out.notna().any():
            return out.astype("float32")
    codes = pd.Categorical(s.astype(str)).codes
    out = pd.Series(codes, index=s.index).astype("float32")
    out = out.mask(codes == -1)
    return out


def load_merch(kept_merchants):
    """Load merchants table, dedup by merchant_id, encode attributes to numeric."""
    m = pd.read_parquet(DATA_ROOT / "merchants")
    if "merchant_id" not in m.columns:
        return None, []
    m["merchant_id"] = m["merchant_id"].astype(str)
    if SAMPLE_FRACTION < 1:
        m = m[m["merchant_id"].isin(kept_merchants)]
    m = m.drop_duplicates(subset="merchant_id", keep="first").copy()
    yn = {"Y": 1.0, "N": 0.0}
    rng = {"A": 0.0, "B": 1.0, "C": 2.0, "D": 3.0, "E": 4.0}
    if "category_1" in m.columns:
        m["mcat1"] = to_num(m["category_1"], yn)
    if "category_4" in m.columns:
        m["mcat4"] = to_num(m["category_4"], yn)
    if "most_recent_sales_range" in m.columns:
        m["msales_range"] = to_num(m["most_recent_sales_range"], rng)
    if "most_recent_purchases_range" in m.columns:
        m["mpurch_range"] = to_num(m["most_recent_purchases_range"], rng)
    num_cols = []
    for c in [
        "numerical_1",
        "numerical_2",
        "avg_sales_lag3",
        "avg_sales_lag6",
        "avg_sales_lag12",
        "avg_purchases_lag3",
        "avg_purchases_lag6",
        "avg_purchases_lag12",
        "active_months_lag3",
        "active_months_lag6",
        "active_months_lag12",
    ]:
        if c in m.columns:
            m[c] = pd.to_numeric(m[c], errors="coerce")
            m[c] = m[c].replace([np.inf, -np.inf], np.nan).astype("float32")
            num_cols.append(c)
    for c in ("mcat1", "mcat4", "msales_range", "mpurch_range"):
        if c in m.columns:
            num_cols.append(c)
    keep = ["merchant_id"] + num_cols
    if "merchant_group_id" in m.columns:
        keep.append("merchant_group_id")
    m = m[keep]
    return m, num_cols


def merchant_features(df, prefix, merch, num_cols):
    """Per-card means of merchant-table attributes joined through this table's purchases
    (target-free, computed once on all rows)."""
    if merch is None or len(merch) == 0 or "merchant_id" not in df.columns:
        return None
    sub = pd.DataFrame(
        {
            "card_id": df["card_id"].astype(str),
            "merchant_id": df["merchant_id"].astype(str),
        }
    )
    m = sub.merge(merch, on="merchant_id", how="left")
    del sub
    gc.collect()
    if len(num_cols) == 0 and "merchant_group_id" not in m.columns:
        del m
        return None
    g = m.groupby("card_id", observed=True, sort=False)
    if len(num_cols) > 0:
        out = g[num_cols].mean()
        out.columns = [prefix + c + "_mean" for c in out.columns]
    else:
        out = pd.DataFrame(index=g.size().index)
    if "merchant_group_id" in m.columns:
        out[prefix + "merchant_group_id_nuniq"] = g["merchant_group_id"].nunique()
    out = out.reset_index()
    del m
    gc.collect()
    return out


merch_tbl, merch_num_cols = load_merch(kept_merchants=kept_merchants)

hm_feats = merchant_features(hist, "hm_", merch_tbl, merch_num_cols)
nm_feats = merchant_features(new, "nm_", merch_tbl, merch_num_cols)
del merch_tbl
gc.collect()


def card_features(df, prefix, ref, cat_mean=None):
    df["recency"] = (ref - df["purchase_date"]).dt.days.astype("float32")
    df["weekend"] = (df["purchase_date"].dt.dayofweek >= 5).astype("float32")
    df["hour"] = df["purchase_date"].dt.hour.astype("float32")
    df["night"] = (df["hour"] < 7.0).astype("float32")
    df["month_diff"] = (df["recency"] // 30.0 + df["month_lag"]).astype("float32")
    df["log_amount"] = np.log1p(df["purchase_amount"].clip(lower=0.0)).astype("float32")
    if cat_mean is not None and "merchant_category_id" in df.columns:
        cm = map_levels(df["merchant_category_id"], cat_mean)
        df["excess"] = (df["purchase_amount"] - cm).astype("float32")
        df["above"] = (df["purchase_amount"] > cm).astype("float32")
        df["cat_level"] = cm
    sub = df[["card_id", "purchase_date"]].sort_values(["card_id", "purchase_date"])
    sub["gap_days"] = (
        sub.groupby("card_id", observed=True, sort=False)["purchase_date"]
        .diff()
        .dt.days.astype("float32")
    )
    gap_agg = sub.groupby("card_id", observed=True, sort=False)["gap_days"].agg(
        ["mean", "std", "max"]
    )
    gap_agg.columns = [prefix + "gap_days_" + c for c in gap_agg.columns]
    gap_agg = gap_agg.reset_index()
    gap_agg["card_id"] = gap_agg["card_id"].astype(str)
    del sub
    gc.collect()
    df["pdate"] = df["purchase_date"].dt.normalize()
    df.drop(columns=["purchase_date"], inplace=True)

    g = df.groupby("card_id", observed=True, sort=False)
    spec = {
        "purchase_amount": ["sum", "mean", "std", "max"],
        "log_amount": ["mean", "std"],
        "month_lag": ["mean", "min", "max"],
        "recency": ["mean", "min", "max", "std"],
        "installments": ["mean", "max"],
        "weekend": ["mean"],
        "hour": ["mean", "std"],
        "night": ["mean"],
        "month_diff": ["mean", "std"],
        "category_1": ["mean"],
    }
    if "excess" in df.columns:
        spec["excess"] = ["mean", "std", "max"]
        spec["above"] = ["mean"]
        spec["cat_level"] = ["mean"]
    for col in ["authorized_flag", "category_2", "category_3"]:
        if col in df.columns:
            spec[col] = ["mean"]
    out = g.agg(spec)
    out.columns = [prefix + "_".join(c) for c in out.columns]
    out[prefix + "count"] = g.size()
    for col in [
        "merchant_id",
        "merchant_category_id",
        "city_id",
        "state_id",
        "subsector_id",
        "month_lag",
        "pdate",
    ]:
        out[prefix + col + "_nuniq"] = g[col].nunique()
    out = out.reset_index()
    out["card_id"] = out["card_id"].astype(str)
    out = out.merge(gap_agg, on="card_id", how="left")
    return out


h_feats = card_features(hist, "h_", ref_date, cat_mean)
del hist
gc.collect()
n_feats = card_features(new, "n_", ref_date, cat_mean)
del new
gc.collect()

data = train[
    ["card_id", "feature_1", "feature_2", "feature_3", "first_active_month"]
].copy()
data = data.merge(h_feats, on="card_id", how="left")
if r_feats is not None:
    data = data.merge(r_feats, on="card_id", how="left")
if a_feats is not None:
    data = data.merge(a_feats, on="card_id", how="left")
data = data.merge(n_feats, on="card_id", how="left")
if hm_feats is not None:
    data = data.merge(hm_feats, on="card_id", how="left")
if nm_feats is not None:
    data = data.merge(nm_feats, on="card_id", how="left")
del h_feats, n_feats, a_feats, r_feats, hm_feats, nm_feats
gc.collect()

data["fa_recency"] = (ref_date - data["first_active_month"]).dt.days.astype("float32")
data["fa_year"] = data["first_active_month"].dt.year.astype("float32")
data["fa_month"] = data["first_active_month"].dt.month.astype("float32")
data["feature_1"] = data["feature_1"].astype("float32")
data["feature_2"] = data["feature_2"].astype("float32")
data["feature_3"] = data["feature_3"].astype("float32")
data = data.drop(columns=["first_active_month"])

for p in ("h_", "n_"):
    data[p + "days_fa_mean"] = (data["fa_recency"] - data[p + "recency_mean"]).astype(
        "float32"
    )
    data[p + "days_fa_min"] = (data["fa_recency"] - data[p + "recency_max"]).astype(
        "float32"
    )
    data[p + "days_fa_max"] = (data["fa_recency"] - data[p + "recency_min"]).astype(
        "float32"
    )
    data[p + "active_span"] = (
        data[p + "recency_max"] - data[p + "recency_min"]
    ).astype("float32")

if "h_recent90_count" in data.columns:
    data["h_recent90_count_share"] = (
        data["h_recent90_count"] / (data["h_count"] + 1.0)
    ).astype("float32")
    data["h_recent90_amount_share"] = (
        data["h_recent90_sum"] / (data["h_purchase_amount_sum"] + 1.0)
    ).astype("float32")
if "h_lag0_count" in data.columns:
    data["h_lag0_count_share"] = (
        data["h_lag0_count"] / (data["h_count"] + 1.0)
    ).astype("float32")

data["n_over_h_count"] = data["n_count"] / (data["h_count"] + 1.0)
data["n_over_h_amount"] = data["n_purchase_amount_sum"] / (
    data["h_purchase_amount_sum"] + 1.0
)
data["h_amount_per_txn"] = data["h_purchase_amount_sum"] / (data["h_count"] + 1.0)

feat_cols = [c for c in data.columns if c != "card_id"]
X = data[feat_cols].astype("float32")
X = X.replace([np.inf, -np.inf], np.nan)

kf = KFold(n_splits=5, shuffle=True, random_state=SEED)
oof = np.full(len(X), np.nan, dtype=np.float64)

for fold, (tr_idx, va_idx) in enumerate(kf.split(X)):
    model = CatBoostRegressor(
        iterations=1000,
        learning_rate=0.06,
        depth=6,
        l2_leaf_reg=3.0,
        loss_function="RMSE",
        random_seed=SEED,
        thread_count=1,
        verbose=0,
        allow_writing_files=False,
    )
    model.fit(X.iloc[tr_idx], y[tr_idx])
    oof[va_idx] = model.predict(X.iloc[va_idx])
    fold_rmse = float(np.sqrt(np.mean((y[va_idx] - oof[va_idx]) ** 2)))
    print(f"fold {fold}: rmse = {fold_rmse:.5f}")

pooled_rmse = float(np.sqrt(np.mean((y - oof) ** 2)))
print(f"Final Validation Score: {pooled_rmse:.6f}")
