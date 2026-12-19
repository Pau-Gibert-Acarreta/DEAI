from settings import DATA_ROOT, SAMPLE_FRACTION, SAMPLE_SEED
import pandas as pd
import numpy as np
from sklearn.model_selection import KFold
from sklearn.metrics import mean_squared_error
import lightgbm as lgb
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

merchants = merchants.drop_duplicates(subset=["merchant_id"])


def convert_yn_to_numeric(df, cols):
    for col in cols:
        if col in df.columns:
            df[col] = df[col].map({"Y": 1, "N": 0}).astype("float32")
    return df


def convert_category3(df, col):
    if col in df.columns:
        df[col] = df[col].map({"A": 0, "B": 1, "C": 2}).astype("float32")
    return df


def convert_letter_ranges(df, cols):
    for col in cols:
        if col in df.columns:
            df[col] = (
                df[col].map({chr(ord("A") + i): i for i in range(5)}).astype("float32")
            )
    return df


historical = convert_yn_to_numeric(historical, ["authorized_flag", "category_1"])
historical = convert_category3(historical, "category_3")
new_merchant = convert_yn_to_numeric(new_merchant, ["authorized_flag", "category_1"])
new_merchant = convert_category3(new_merchant, "category_3")
merchants = convert_yn_to_numeric(merchants, ["category_1", "category_4"])
merchants = convert_letter_ranges(
    merchants, ["most_recent_sales_range", "most_recent_purchases_range"]
)

reference_date = pd.Timestamp("2018-01-01")

train["first_active_month"] = pd.to_datetime(
    train["first_active_month"], format="%Y-%m"
)
train["first_active_days"] = (reference_date - train["first_active_month"]).dt.days
train["first_active_year"] = train["first_active_month"].dt.year
train["first_active_month_num"] = train["first_active_month"].dt.month

historical["purchase_date"] = pd.to_datetime(historical["purchase_date"])
historical["purchase_days"] = (reference_date - historical["purchase_date"]).dt.days
historical["purchase_weekday"] = historical["purchase_date"].dt.weekday
historical["purchase_hour"] = historical["purchase_date"].dt.hour

new_merchant["purchase_date"] = pd.to_datetime(new_merchant["purchase_date"])
new_merchant["purchase_days"] = (reference_date - new_merchant["purchase_date"]).dt.days
new_merchant["purchase_weekday"] = new_merchant["purchase_date"].dt.weekday
new_merchant["purchase_hour"] = new_merchant["purchase_date"].dt.hour

float_cols = historical.select_dtypes(include=["float32", "float64"]).columns.tolist()
float_cols += new_merchant.select_dtypes(
    include=["float32", "float64"]
).columns.tolist()
float_cols += merchants.select_dtypes(include=["float32", "float64"]).columns.tolist()
float_cols = list(set(float_cols))

for df in [historical, new_merchant, merchants]:
    for col in float_cols:
        if col in df.columns:
            df[col] = df[col].replace([np.inf, -np.inf], np.nan)


def create_card_features(df, df_name, historical=True):
    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    numeric_cols = [col for col in numeric_cols if col not in ["card_id"]]

    agg_dict = {}
    for col in numeric_cols:
        if col in df.columns:
            agg_list = [
                (col, "sum"),
                (col, "mean"),
                (col, "std"),
                (col, "min"),
                (col, "max"),
                (col, "count"),
            ]
            if col in ["purchase_amount", "installments"]:
                agg_list.append((col, "median"))
            if col in ["purchase_days", "month_lag"]:
                agg_list.append((col, "median"))

            for agg_func in agg_list:
                key = f"{col}_{agg_func[1]}"
                agg_dict[key] = agg_func[1]

    numeric_agg = [(col, "sum") for col in numeric_cols]
    numeric_agg += [(col, "mean") for col in numeric_cols]
    numeric_agg += [(col, "std") for col in numeric_cols]
    numeric_agg += [(col, "min") for col in numeric_cols]
    numeric_agg += [(col, "max") for col in numeric_cols]
    numeric_agg += [(col, "count") for col in numeric_cols]

    agg_dict = {}
    for col in numeric_cols:
        if col in df.columns:
            agg_dict[f"{col}_sum"] = (col, "sum")
            agg_dict[f"{col}_mean"] = (col, "mean")
            agg_dict[f"{col}_std"] = (col, "std")
            agg_dict[f"{col}_min"] = (col, "min")
            agg_dict[f"{col}_max"] = (col, "max")
            agg_dict[f"{col}_count"] = (col, "count")
            if col in ["purchase_amount", "installments"]:
                agg_dict[f"{col}_median"] = (col, "median")
            if col in ["purchase_days", "month_lag"]:
                agg_dict[f"{col}_median"] = (col, "median")

    card_features = df.groupby("card_id").agg(**agg_dict)

    card_features.columns = [
        "_".join(str(c) for c in col).strip() if isinstance(col, tuple) else col
        for col in card_features.columns.values
    ]
    card_features.reset_index(inplace=True)

    if historical:
        for lag, suffix in [(3, "3m"), (6, "6m"), (12, "12m")]:
            recent = df[df["month_lag"] <= lag].copy()
            if len(recent) > 0:
                recent_numeric_cols = recent.select_dtypes(
                    include=[np.number]
                ).columns.tolist()
                recent_numeric_cols = [
                    col for col in recent_numeric_cols if col not in ["card_id"]
                ]

                recent_agg_dict = {}
                for col in recent_numeric_cols:
                    if col in recent.columns:
                        recent_agg_dict[f"{col}_sum_{suffix}"] = (col, "sum")
                        recent_agg_dict[f"{col}_mean_{suffix}"] = (col, "mean")
                        recent_agg_dict[f"{col}_std_{suffix}"] = (col, "std")

                recent_agg = recent.groupby("card_id").agg(**recent_agg_dict)
                recent_agg.columns = [
                    (
                        "_".join(str(c) for c in col).strip()
                        if isinstance(col, tuple)
                        else col
                    )
                    for col in recent_agg.columns.values
                ]
                recent_agg.reset_index(inplace=True)
                card_features = pd.merge(
                    card_features, recent_agg, on="card_id", how="left"
                )

    recency = df.groupby("card_id")["purchase_days"].min().reset_index()
    recency.columns = ["card_id", f"recency_{df_name}"]
    card_features = pd.merge(card_features, recency, on="card_id", how="left")

    df_sorted = df.sort_values(["card_id", "purchase_days"])
    df_sorted["prev_purchase"] = df_sorted.groupby("card_id")["purchase_days"].shift(1)
    df_sorted["purchase_gap"] = df_sorted["prev_purchase"] - df_sorted["purchase_days"]

    df_sorted["purchase_gap"] = pd.to_numeric(
        df_sorted["purchase_gap"], errors="coerce"
    )

    gaps = df_sorted.groupby("card_id")["purchase_gap"].agg(
        ["mean", "std", "min", "max"]
    )
    gaps.columns = [f"gap_{c}_{df_name}" for c in gaps.columns]
    gaps.reset_index(inplace=True)
    card_features = pd.merge(card_features, gaps, on="card_id", how="left")

    merchant_ids = df.groupby("card_id")["merchant_id"].nunique().reset_index()
    merchant_ids.columns = ["card_id", f"merchant_nunique_{df_name}"]
    card_features = pd.merge(card_features, merchant_ids, on="card_id", how="left")

    return card_features


hist_features = create_card_features(historical, "hist", True)
new_features = create_card_features(new_merchant, "new", True)

card_features = pd.merge(hist_features, new_features, on="card_id", how="left")

hist_with_merchants = historical.merge(merchants, on="merchant_id", how="left")
new_with_merchants = new_merchant.merge(merchants, on="merchant_id", how="left")

merchant_hist_agg = hist_with_merchants.groupby("card_id").agg(
    **{
        "numerical_1_mean": ("numerical_1", "mean"),
        "numerical_1_std": ("numerical_1", "std"),
        "numerical_1_min": ("numerical_1", "min"),
        "numerical_1_max": ("numerical_1", "max"),
        "numerical_2_mean": ("numerical_2", "mean"),
        "numerical_2_std": ("numerical_2", "std"),
        "numerical_2_min": ("numerical_2", "min"),
        "numerical_2_max": ("numerical_2", "max"),
        "merchant_group_id_nunique": ("merchant_group_id", "nunique"),
        "merchant_group_id_mean": ("merchant_group_id", "mean"),
        "active_months_lag3_mean": ("active_months_lag3", "mean"),
        "active_months_lag3_std": ("active_months_lag3", "std"),
        "active_months_lag3_min": ("active_months_lag3", "min"),
        "active_months_lag3_max": ("active_months_lag3", "max"),
        "most_recent_sales_range_mean": ("most_recent_sales_range", "mean"),
        "most_recent_purchases_range_mean": ("most_recent_purchases_range", "mean"),
        "avg_sales_lag3_mean": ("avg_sales_lag3", "mean"),
        "avg_sales_lag3_std": ("avg_sales_lag3", "std"),
        "avg_sales_lag6_mean": ("avg_sales_lag6", "mean"),
        "avg_sales_lag6_std": ("avg_sales_lag6", "std"),
        "avg_sales_lag12_mean": ("avg_sales_lag12", "mean"),
        "avg_sales_lag12_std": ("avg_sales_lag12", "std"),
        "avg_purchases_lag3_mean": ("avg_purchases_lag3", "mean"),
        "avg_purchases_lag3_std": ("avg_purchases_lag3", "std"),
        "avg_purchases_lag6_mean": ("avg_purchases_lag6", "mean"),
        "avg_purchases_lag6_std": ("avg_purchases_lag6", "std"),
        "avg_purchases_lag12_mean": ("avg_purchases_lag12", "mean"),
        "avg_purchases_lag12_std": ("avg_purchases_lag12", "std"),
    }
)

merchant_hist_agg.columns = [
    "_".join(str(c) for c in col).strip() if isinstance(col, tuple) else col
    for col in merchant_hist_agg.columns.values
]
merchant_hist_agg.reset_index(inplace=True)

merchant_new_agg = new_with_merchants.groupby("card_id").agg(
    **{
        "numerical_1_mean": ("numerical_1", "mean"),
        "numerical_1_std": ("numerical_1", "std"),
        "numerical_1_min": ("numerical_1", "min"),
        "numerical_1_max": ("numerical_1", "max"),
        "numerical_2_mean": ("numerical_2", "mean"),
        "numerical_2_std": ("numerical_2", "std"),
        "numerical_2_min": ("numerical_2", "min"),
        "numerical_2_max": ("numerical_2", "max"),
        "merchant_group_id_nunique": ("merchant_group_id", "nunique"),
        "merchant_group_id_mean": ("merchant_group_id", "mean"),
        "active_months_lag3_mean": ("active_months_lag3", "mean"),
        "active_months_lag3_std": ("active_months_lag3", "std"),
        "active_months_lag3_min": ("active_months_lag3", "min"),
        "active_months_lag3_max": ("active_months_lag3", "max"),
        "most_recent_sales_range_mean": ("most_recent_sales_range", "mean"),
        "most_recent_purchases_range_mean": ("most_recent_purchases_range", "mean"),
        "avg_sales_lag3_mean": ("avg_sales_lag3", "mean"),
        "avg_sales_lag3_std": ("avg_sales_lag3", "std"),
        "avg_sales_lag6_mean": ("avg_sales_lag6", "mean"),
        "avg_sales_lag6_std": ("avg_sales_lag6", "std"),
        "avg_sales_lag12_mean": ("avg_sales_lag12", "mean"),
        "avg_sales_lag12_std": ("avg_sales_lag12", "std"),
        "avg_purchases_lag3_mean": ("avg_purchases_lag3", "mean"),
        "avg_purchases_lag3_std": ("avg_purchases_lag3", "std"),
        "avg_purchases_lag6_mean": ("avg_purchases_lag6", "mean"),
        "avg_purchases_lag6_std": ("avg_purchases_lag6", "std"),
        "avg_purchases_lag12_mean": ("avg_purchases_lag12", "mean"),
        "avg_purchases_lag12_std": ("avg_purchases_lag12", "std"),
    }
)

merchant_new_agg.columns = [
    "_".join(str(c) for c in col).strip() if isinstance(col, tuple) else col
    for col in merchant_new_agg.columns.values
]
merchant_new_agg.reset_index(inplace=True)

card_features = pd.merge(card_features, merchant_hist_agg, on="card_id", how="left")
card_features = pd.merge(card_features, merchant_new_agg, on="card_id", how="left")

features_df = pd.merge(train, card_features, on="card_id", how="left")

numeric_cols = features_df.select_dtypes(include=[np.number]).columns.tolist()
numeric_cols = [col for col in numeric_cols if col not in ["target", "card_id"]]

for col in numeric_cols:
    features_df[col] = features_df[col].replace([np.inf, -np.inf], np.nan)
    features_df[col] = features_df[col].fillna(0)

for col in numeric_cols:
    features_df[col] = features_df[col].astype("float32")

exclude_cols = ["card_id", "first_active_month", "target"]
feature_cols = [col for col in features_df.columns if col not in exclude_cols]

X = features_df[feature_cols].values.astype("float32")
y = features_df["target"].values.astype("float32")


params = {
    "objective": "regression",
    "metric": "rmse",
    "num_leaves": 31,
    "learning_rate": 0.05,
    "n_estimators": 500,
    "min_child_samples": 20,
    "subsample": 0.8,
    "subsample_freq": 1,
    "colsample_bytree": 0.8,
    "reg_alpha": 0,
    "reg_lambda": 0,
    "max_depth": -1,
    "random_state": 42,
    "n_jobs": 1,
    "verbose": -1,
}

kf = KFold(n_splits=5, shuffle=True, random_state=42)
oof_preds = np.zeros(len(y))
rmse_scores = []

for fold, (train_idx, val_idx) in enumerate(kf.split(X)):
    X_train, X_val = X[train_idx], X[val_idx]
    y_train, y_val = y[train_idx], y[val_idx]

    train_data = lgb.Dataset(X_train, label=y_train)
    val_data = lgb.Dataset(X_val, label=y_val, reference=train_data)

    model = lgb.train(
        params,
        train_data,
        valid_sets=[val_data],
        callbacks=[lgb.log_evaluation(0)],
    )

    val_preds = model.predict(X_val)
    oof_preds[val_idx] = val_preds

    fold_rmse = np.sqrt(mean_squared_error(y_val, val_preds))
    rmse_scores.append(fold_rmse)
    print(f"Fold {fold+1} RMSE: {fold_rmse:.6f}")

pooled_rmse = np.sqrt(mean_squared_error(y, oof_preds))
print(f"Final Validation Score: {pooled_rmse:.6f}")
