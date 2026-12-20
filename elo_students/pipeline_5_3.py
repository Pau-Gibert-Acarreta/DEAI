from settings import DATA_ROOT, SAMPLE_FRACTION, SAMPLE_SEED
import pandas as pd
import numpy as np
from sklearn.model_selection import KFold
from sklearn.metrics import mean_squared_error
from sklearn.preprocessing import LabelEncoder
import lightgbm as lgb

np.random.seed(42)

train_df = pd.read_parquet(DATA_ROOT / "train")
if SAMPLE_FRACTION < 1:
    rows = np.sort(
        np.random.default_rng(SAMPLE_SEED).choice(
            len(train_df), size=round(len(train_df) * SAMPLE_FRACTION), replace=False
        )
    )
    train_df = train_df.iloc[rows].reset_index(drop=True)
card_ids = set(train_df["card_id"])

historical_df = pd.read_parquet(DATA_ROOT / "historical_transactions")
new_merchant_df = pd.read_parquet(DATA_ROOT / "new_merchant_transactions")
merchants_df = pd.read_parquet(DATA_ROOT / "merchants")
if SAMPLE_FRACTION < 1:
    historical_df = historical_df[historical_df["card_id"].isin(card_ids)].reset_index(drop=True)
    new_merchant_df = new_merchant_df[new_merchant_df["card_id"].isin(card_ids)].reset_index(drop=True)
    kept_merchants = set(historical_df["merchant_id"].dropna()) | set(
        new_merchant_df["merchant_id"].dropna()
    )
    merchants_df = merchants_df[merchants_df["merchant_id"].isin(kept_merchants)].reset_index(drop=True)

for df in [historical_df, new_merchant_df, train_df]:
    if "purchase_date" in df.columns:
        df["purchase_date"] = pd.to_datetime(df["purchase_date"])

max_date = max(
    historical_df["purchase_date"].max(), new_merchant_df["purchase_date"].max()
)

hist_merch = historical_df.merge(merchants_df, on="merchant_id", how="left")
new_merch = new_merchant_df.merge(merchants_df, on="merchant_id", how="left")


def get_basic_stats(df, prefix):
    grouped = df.groupby("card_id")
    stats = pd.DataFrame()
    stats[f"{prefix}_count"] = grouped.size()
    stats[f"{prefix}_amount_sum"] = grouped["purchase_amount"].sum()
    stats[f"{prefix}_amount_mean"] = grouped["purchase_amount"].mean()
    stats[f"{prefix}_amount_std"] = grouped["purchase_amount"].std().fillna(0)
    stats[f"{prefix}_amount_min"] = grouped["purchase_amount"].min()
    stats[f"{prefix}_amount_max"] = grouped["purchase_amount"].max()
    stats[f"{prefix}_installments_sum"] = grouped["installments"].sum()
    stats[f"{prefix}_installments_mean"] = grouped["installments"].mean()
    stats[f"{prefix}_installments_std"] = grouped["installments"].std().fillna(0)
    stats[f"{prefix}_installments_min"] = grouped["installments"].min()
    stats[f"{prefix}_installments_max"] = grouped["installments"].max()

    try:
        amount_skew = grouped["purchase_amount"].apply(
            lambda x: x.skew() if len(x) > 1 else 0
        )
        amount_kurt = grouped["purchase_amount"].apply(
            lambda x: x.kurt() if len(x) > 1 else 0
        )
        stats[f"{prefix}_amount_skew"] = amount_skew
        stats[f"{prefix}_amount_kurt"] = amount_kurt
    except:
        stats[f"{prefix}_amount_skew"] = 0
        stats[f"{prefix}_amount_kurt"] = 0

    return stats.reset_index()


hist_stats = get_basic_stats(historical_df, "hist")
new_stats = get_basic_stats(new_merchant_df, "new")


def get_authorized_stats(df, prefix):
    grouped = df.groupby("card_id")
    stats = pd.DataFrame()
    if "authorized_flag" in df.columns:
        auth_counts = (
            df.groupby(["card_id", "authorized_flag"]).size().unstack(fill_value=0)
        )
        if "Y" in auth_counts.columns:
            stats[f"{prefix}_auth_yes_count"] = auth_counts["Y"]
        if "N" in auth_counts.columns:
            stats[f"{prefix}_auth_no_count"] = auth_counts["N"]
        if "Y" in auth_counts.columns and "N" in auth_counts.columns:
            stats[f"{prefix}_auth_ratio"] = auth_counts["Y"] / (
                auth_counts["Y"] + auth_counts["N"]
            )
    return stats.reset_index()


hist_auth = get_authorized_stats(historical_df, "hist")
new_auth = get_authorized_stats(new_merchant_df, "new")


def get_time_features(df, prefix):
    grouped = df.groupby("card_id")
    stats = pd.DataFrame()

    last_purchase = grouped["purchase_date"].max()
    first_purchase = grouped["purchase_date"].min()
    stats[f"{prefix}_recency"] = (max_date - last_purchase).dt.days
    stats[f"{prefix}_first_purchase"] = (max_date - first_purchase).dt.days
    stats[f"{prefix}_purchase_span"] = (last_purchase - first_purchase).dt.days

    purchase_count = grouped.size()
    purchase_span = stats[f"{prefix}_purchase_span"]
    purchase_span = purchase_span.replace(0, 1)
    stats[f"{prefix}_purchase_freq"] = purchase_count / purchase_span

    purchase_dates = df[["card_id", "purchase_date"]].copy()
    days_diff = (max_date - purchase_dates["purchase_date"]).dt.days

    for decay_rate in [0.01, 0.05, 0.1]:
        purchase_dates[f"weight_{decay_rate}"] = np.exp(-decay_rate * days_diff)
        weight_sum = purchase_dates.groupby("card_id")[f"weight_{decay_rate}"].sum()
        stats[f"{prefix}_decay_{decay_rate}"] = weight_sum

    purchase_dates["weight_linear"] = 1 / (1 + days_diff)
    stats[f"{prefix}_decay_linear"] = purchase_dates.groupby("card_id")[
        "weight_linear"
    ].sum()

    for months in [1, 3, 6, 12]:
        cutoff = max_date - pd.DateOffset(months=months)
        stats[f"{prefix}_count_last_{months}m"] = (
            (df["purchase_date"] >= cutoff).groupby(df["card_id"]).sum()
        )

    if "month_lag" in df.columns:
        stats[f"{prefix}_month_lag_min"] = grouped["month_lag"].min()
        stats[f"{prefix}_month_lag_max"] = grouped["month_lag"].max()
        stats[f"{prefix}_month_lag_mean"] = grouped["month_lag"].mean()

    sorted_df = df.sort_values(["card_id", "purchase_date"])
    grouped = sorted_df.groupby("card_id")
    time_diff = grouped["purchase_date"].diff()
    time_diff_days = time_diff.dt.days
    stats[f"{prefix}_avg_gap"] = (
        time_diff_days.groupby(sorted_df["card_id"]).mean().fillna(0)
    )
    stats[f"{prefix}_max_gap"] = (
        time_diff_days.groupby(sorted_df["card_id"]).max().fillna(0)
    )
    stats[f"{prefix}_min_gap"] = (
        time_diff_days.groupby(sorted_df["card_id"]).min().fillna(0)
    )

    return stats.reset_index()


hist_time = get_time_features(historical_df, "hist")
new_time = get_time_features(new_merchant_df, "new")


def get_category_counts(df, prefix):
    cat_cols = [
        col
        for col in df.columns
        if "category" in col.lower() and not pd.api.types.is_numeric_dtype(df[col])
    ]
    grouped = df.groupby("card_id")
    stats = pd.DataFrame()
    for col in cat_cols:
        cat_counts = df.groupby(["card_id", col]).size().unstack(fill_value=0)
        for cat in cat_counts.columns:
            stats[f"{prefix}_{col}_{cat}_count"] = cat_counts[cat]
    return stats.reset_index()


hist_cat = get_category_counts(historical_df, "hist")
new_cat = get_category_counts(new_merchant_df, "new")


def get_merchant_features(df, prefix):
    grouped = df.groupby("card_id")
    stats = pd.DataFrame()
    stats[f"{prefix}_unique_merchants"] = grouped["merchant_id"].nunique()

    if "merchant_category_id" in df.columns:
        merch_cat_counts = (
            df.groupby(["card_id", "merchant_category_id"]).size().unstack(fill_value=0)
        )
        for cat_id in merch_cat_counts.columns:
            stats[f"{prefix}_mc_{cat_id}_count"] = merch_cat_counts[cat_id]

    if "merchant_city" in df.columns:
        merchant_city_counts = (
            df.groupby(["card_id", "merchant_city"]).size().unstack(fill_value=0)
        )
        stats[f"{prefix}_unique_merchant_cities"] = merchant_city_counts.shape[1]

    if "merchant_state" in df.columns:
        merchant_state_counts = (
            df.groupby(["card_id", "merchant_state"]).size().unstack(fill_value=0)
        )
        stats[f"{prefix}_unique_merchant_states"] = merchant_state_counts.shape[1]

    if "merchant_category_id" in df.columns:
        stats[f"{prefix}_merch_cat diversity"] = grouped[
            "merchant_category_id"
        ].nunique()

    return stats.reset_index()


hist_merch_feat = get_merchant_features(historical_df, "hist")
new_merch_feat = get_merchant_features(new_merchant_df, "new")

merchants_df_copy = merchants_df.copy()
for col in merchants_df.columns:
    if not pd.api.types.is_numeric_dtype(merchants_df[col]):
        le = LabelEncoder()
        merchants_df_copy[col] = le.fit_transform(merchants_df[col].astype(str))


def get_merchant_agg_features(df, prefix):
    grouped = df.groupby("card_id")
    stats = pd.DataFrame()

    merchant_numeric_cols = [
        col
        for col in df.columns
        if pd.api.types.is_numeric_dtype(df[col]) and col != "merchant_id"
    ]
    for col in merchant_numeric_cols:
        stats[f"{prefix}_merchant_{col}_mean"] = grouped[col].mean()
        stats[f"{prefix}_merchant_{col}_std"] = grouped[col].std().fillna(0)
        stats[f"{prefix}_merchant_{col}_max"] = grouped[col].max()
        stats[f"{prefix}_merchant_{col}_min"] = grouped[col].min()

    return stats.reset_index()


hist_merch_agg = get_merchant_agg_features(hist_merch, "hist")
new_merch_agg = get_merchant_agg_features(new_merch, "new")

df = train_df.copy()
for feat_df in [
    hist_stats,
    new_stats,
    hist_auth,
    new_auth,
    hist_time,
    new_time,
    hist_cat,
    new_cat,
    hist_merch_feat,
    new_merch_feat,
    hist_merch_agg,
    new_merch_agg,
]:
    df = df.merge(feat_df, on="card_id", how="left")

for prefix in ["hist", "new"]:
    amount_cols = [col for col in df.columns if col.startswith(f"{prefix}_amount_")]
    for col in amount_cols:
        if col in df.columns:
            new_col = f"{col}_log"
            df[new_col] = np.log1p(np.maximum(df[col], 0))

interaction_features = [
    ("hist_amount_sum", "new_amount_sum", "ratio_amount_sum"),
    ("hist_amount_mean", "new_amount_mean", "ratio_amount_mean"),
    ("hist_amount_std", "new_amount_std", "ratio_amount_std"),
    ("hist_count", "new_count", "ratio_count"),
    ("hist_auth_yes_count", "new_auth_yes_count", "ratio_auth_yes"),
    ("hist_auth_no_count", "new_auth_no_count", "ratio_auth_no"),
    ("hist_recency", "new_recency", "diff_recency"),
    ("hist_decay_0.05", "new_decay_0.05", "ratio_decay_0.05"),
]

for hist_col, new_col, new_col_name in interaction_features:
    if hist_col in df.columns and new_col in df.columns:
        hist_vals = df[hist_col].replace(0, 1)
        new_vals = df[new_col].replace(0, 1)
        df[f"{new_col_name}"] = hist_vals / new_vals
        df[f"{new_col_name}_diff"] = df[hist_col] - df[new_col]

df = df.fillna(0)

df["is_extreme"] = df["target"] < -30

exclude_cols = ["card_id", "first_active_month", "target", "is_extreme"]
feature_cols = [col for col in df.columns if col not in exclude_cols]

oof_extreme_proba = np.zeros(len(df))
oof_regressor_pred = np.zeros(len(df))
oof_final_pred = np.zeros(len(df))

kf = KFold(n_splits=5, shuffle=True, random_state=42)

train_extreme = df["is_extreme"].astype(int).values
train_target = df["target"].values

for fold, (train_idx, val_idx) in enumerate(kf.split(df)):
    X_train = df.iloc[train_idx][feature_cols]
    y_train_extreme = train_extreme[train_idx]
    extreme_value = train_target[train_idx][y_train_extreme == 1].mean()
    y_train_regress = train_target[train_idx]

    X_val = df.iloc[val_idx][feature_cols]
    y_val_regress = train_target[val_idx]

    clf = lgb.LGBMClassifier(
        n_estimators=500,
        learning_rate=0.05,
        num_leaves=15,
        max_depth=6,
        min_data_in_leaf=20,
        random_state=42,
        n_jobs=1,
    )
    clf.fit(X_train, y_train_extreme)
    extreme_proba = clf.predict_proba(X_val)[:, 1]
    oof_extreme_proba[val_idx] = extreme_proba

    non_extreme_idx = np.where(y_train_extreme == 0)[0]
    X_train_regress = X_train.iloc[non_extreme_idx]
    y_train_regress = y_train_regress[non_extreme_idx]

    reg = lgb.LGBMRegressor(
        n_estimators=500,
        learning_rate=0.05,
        num_leaves=15,
        max_depth=6,
        min_data_in_leaf=20,
        random_state=42,
        n_jobs=1,
    )
    reg.fit(X_train_regress, y_train_regress)
    regress_pred = reg.predict(X_val)
    oof_regressor_pred[val_idx] = regress_pred

    oof_final_pred[val_idx] = (
        extreme_proba * extreme_value + (1 - extreme_proba) * regress_pred
    )

rmse = np.sqrt(mean_squared_error(train_target, oof_final_pred))
print(f"Final Validation Score: {rmse:.6f}")
