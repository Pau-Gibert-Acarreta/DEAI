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
if SAMPLE_FRACTION < 1:
    historical_df = historical_df[historical_df["card_id"].isin(card_ids)].reset_index(drop=True)
    new_merchant_df = new_merchant_df[new_merchant_df["card_id"].isin(card_ids)].reset_index(drop=True)
merchants_df = pd.read_parquet(DATA_ROOT / "merchants")
if SAMPLE_FRACTION < 1:
    kept_merchants = set(historical_df["merchant_id"]) | set(new_merchant_df["merchant_id"])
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

    if "purchase_amount" in df.columns:
        amount_sum = grouped["purchase_amount"].sum()
        amount_mean = grouped["purchase_amount"].mean()
        stats[f"{prefix}_log_amount_sum"] = np.where(
            amount_sum + 1 > 0, np.log1p(amount_sum), 0
        )
        stats[f"{prefix}_log_amount_mean"] = np.where(
            amount_mean + 1 > 0, np.log1p(amount_mean), 0
        )

    stats[f"{prefix}_amount_p75"] = grouped["purchase_amount"].quantile(0.75)
    stats[f"{prefix}_amount_p25"] = grouped["purchase_amount"].quantile(0.25)
    stats[f"{prefix}_amount_p90"] = grouped["purchase_amount"].quantile(0.90)

    stats[f"{prefix}_amount_range"] = (
        stats[f"{prefix}_amount_max"] - stats[f"{prefix}_amount_min"]
    )
    stats[f"{prefix}_amount_iqr"] = (
        stats[f"{prefix}_amount_p75"] - stats[f"{prefix}_amount_p25"]
    )

    return stats.reset_index()


hist_stats = get_basic_stats(historical_df, "hist")
new_stats = get_basic_stats(new_merchant_df, "new")


def get_authorized_stats(df, prefix):
    grouped = df.groupby("card_id")
    stats = pd.DataFrame()
    if "authorized_flag" in df.columns:
        try:
            auth_counts = (
                df.groupby(["card_id", "authorized_flag"]).size().unstack(fill_value=0)
            )
            if "Y" in auth_counts.columns:
                stats[f"{prefix}_auth_yes_count"] = auth_counts["Y"]
            if "N" in auth_counts.columns:
                stats[f"{prefix}_auth_no_count"] = auth_counts["N"]
            if "Y" in auth_counts.columns and "N" in auth_counts.columns:
                total = auth_counts["Y"] + auth_counts["N"]
                stats[f"{prefix}_auth_ratio"] = auth_counts["Y"] / total.replace(0, 1)
                stats[f"{prefix}_auth_yes_rate"] = auth_counts["Y"] / grouped.size()
                stats[f"{prefix}_auth_no_rate"] = auth_counts["N"] / grouped.size()
        except Exception:
            pass
    return stats.reset_index()


hist_auth = get_authorized_stats(historical_df, "hist")
new_auth = get_authorized_stats(new_merchant_df, "new")


def get_time_features(df, prefix):
    grouped = df.groupby("card_id")
    stats = pd.DataFrame()

    last_purchase = grouped["purchase_date"].max()
    stats[f"{prefix}_recency"] = (max_date - last_purchase).dt.days
    stats[f"{prefix}_first_purchase"] = (
        max_date - grouped["purchase_date"].min()
    ).dt.days
    stats[f"{prefix}_purchase_span"] = (
        grouped["purchase_date"].max() - grouped["purchase_date"].min()
    ).dt.days

    purchase_count = grouped.size()
    purchase_span = stats[f"{prefix}_purchase_span"]
    purchase_span = purchase_span.replace(0, 1)
    stats[f"{prefix}_purchase_freq"] = purchase_count / purchase_span

    for months in [1, 3, 6, 12]:
        cutoff = max_date - pd.DateOffset(months=months)
        stats[f"{prefix}_count_last_{months}m"] = (
            (df["purchase_date"] >= cutoff).groupby(df["card_id"]).sum()
        )

    for days in [7, 14]:
        cutoff = max_date - pd.Timedelta(days=days)
        stats[f"{prefix}_count_last_{days}d"] = (
            (df["purchase_date"] >= cutoff).groupby(df["card_id"]).sum()
        )

    time_diff = (max_date - df["purchase_date"]).dt.days
    decay_weights = np.exp(-time_diff / 30)
    decay_sum = (decay_weights * df["purchase_amount"]).groupby(df["card_id"]).sum()
    stats[f"{prefix}_decay_weighted_amount"] = decay_sum

    time_diffs = (
        df.sort_values(["card_id", "purchase_date"])
        .groupby("card_id")["purchase_date"]
        .diff()
    )
    time_diffs_days = time_diffs.dt.days
    stats[f"{prefix}_time_diff_mean"] = time_diffs_days.groupby(df["card_id"]).mean()
    stats[f"{prefix}_time_diff_std"] = (
        time_diffs_days.groupby(df["card_id"]).std().fillna(0)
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

    if "category_2" in df.columns:
        try:
            cat2_counts = (
                df.groupby(["card_id", "category_2"]).size().unstack(fill_value=0)
            )
            if 1 in cat2_counts.columns:
                total = 0
                if 0 in cat2_counts.columns:
                    total = cat2_counts[1] + cat2_counts[0]
                    stats[f"{prefix}_cat2_ratio"] = cat2_counts[1] / total.replace(0, 1)
                else:
                    stats[f"{prefix}_cat2_ratio"] = cat2_counts[1] / cat2_counts[1]
        except Exception:
            pass

    return stats.reset_index()


hist_cat = get_category_counts(historical_df, "hist")
new_cat = get_category_counts(new_merchant_df, "new")


def get_merchant_features(df, prefix):
    grouped = df.groupby("card_id")
    stats = pd.DataFrame()
    stats[f"{prefix}_unique_merchants"] = grouped["merchant_id"].nunique()

    if "merchant_category_id" in df.columns:
        try:
            merch_cat_counts = (
                df.groupby(["card_id", "merchant_category_id"])
                .size()
                .unstack(fill_value=0)
            )
            for cat_id in merch_cat_counts.columns:
                stats[f"{prefix}_mc_{cat_id}_count"] = merch_cat_counts[cat_id]
        except Exception:
            pass

    if "merchant_city" in df.columns:
        try:
            city_counts = (
                df.groupby(["card_id", "merchant_city"]).size().unstack(fill_value=0)
            )
            stats[f"{prefix}_unique_merchant_cities"] = city_counts.count(axis=1)
        except Exception:
            pass

    if "merchant_state" in df.columns:
        try:
            state_counts = (
                df.groupby(["card_id", "merchant_state"]).size().unstack(fill_value=0)
            )
            stats[f"{prefix}_unique_merchant_states"] = state_counts.count(axis=1)
        except Exception:
            pass

    if "merchant_country_code" in df.columns:
        try:
            country_counts = (
                df.groupby(["card_id", "merchant_country_code"])
                .size()
                .unstack(fill_value=0)
            )
            stats[f"{prefix}_unique_merchant_countries"] = country_counts.count(axis=1)
        except Exception:
            pass

    return stats.reset_index()


hist_merch_feat = get_merchant_features(historical_df, "hist")
new_merch_feat = get_merchant_features(new_merchant_df, "new")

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
]:
    df = df.merge(feat_df, on="card_id", how="left")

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
        num_leaves=31,
        max_depth=-1,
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
        num_leaves=31,
        max_depth=-1,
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
