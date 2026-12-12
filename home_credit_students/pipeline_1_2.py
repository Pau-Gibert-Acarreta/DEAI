from settings import DATA_ROOT, SAMPLE_FRACTION, SAMPLE_SEED
import os
import sys
import subprocess
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

SEED = 42
N_SPLITS = 5

app = pd.read_parquet("./input/lake/full/application_train")
if SAMPLE_FRACTION < 1:
    app = app.sample(frac=SAMPLE_FRACTION, random_state=SAMPLE_SEED).reset_index(drop=True)
applicant_ids = set(app["SK_ID_CURR"])

y = app["TARGET"].astype(int).to_numpy()
ids = app[["SK_ID_CURR"]].copy()
X = app.drop(columns=["TARGET", "SK_ID_CURR"])
del app

for col in X.columns:
    if not pd.api.types.is_numeric_dtype(X[col]):
        X[col] = X[col].astype("category").cat.codes


def add_ratio(df, num_col, den_col, name):
    """Guarded division: a zero or NaN denominator yields NaN, never inf."""
    if num_col in df.columns and den_col in df.columns:
        num = pd.to_numeric(df[num_col], errors="coerce").astype(np.float64)
        den = pd.to_numeric(df[den_col], errors="coerce").astype(np.float64)
        df[name] = num / den.mask(den == 0.0)


add_ratio(X, "AMT_CREDIT", "AMT_INCOME_TOTAL", "RATIO_CREDIT_TO_INCOME")
add_ratio(X, "AMT_ANNUITY", "AMT_INCOME_TOTAL", "RATIO_ANNUITY_TO_INCOME")
add_ratio(X, "AMT_CREDIT", "AMT_GOODS_PRICE", "RATIO_CREDIT_TO_GOODS")
add_ratio(X, "AMT_ANNUITY", "AMT_CREDIT", "RATIO_ANNUITY_TO_CREDIT")
add_ratio(X, "AMT_INCOME_TOTAL", "CNT_FAM_MEMBERS", "RATIO_INCOME_PER_PERSON")
add_ratio(X, "AMT_CREDIT", "CNT_FAM_MEMBERS", "RATIO_CREDIT_PER_PERSON")
add_ratio(X, "AMT_ANNUITY", "CNT_FAM_MEMBERS", "RATIO_ANNUITY_PER_PERSON")
add_ratio(X, "DAYS_EMPLOYED", "DAYS_BIRTH", "RATIO_EMPLOYED_TO_BIRTH")

bureau = pd.read_parquet("./input/lake/full/bureau")
bureau = bureau[bureau["SK_ID_CURR"].isin(applicant_ids)]

num_cols = [
    c
    for c in bureau.columns
    if c not in ("SK_ID_CURR", "SK_ID_BUREAU")
    and pd.api.types.is_numeric_dtype(bureau[c])
]

agg = (
    bureau[["SK_ID_CURR"] + num_cols]
    .groupby("SK_ID_CURR")
    .agg(["count", "mean", "max", "min", "sum"])
)
agg.columns = [f"BU_{c}_{s}" for c, s in agg.columns]
agg["BU_N_LOANS"] = bureau.groupby("SK_ID_CURR").size()
del bureau

bureau_feats = ids.merge(agg.reset_index(), on="SK_ID_CURR", how="left").drop(
    columns=["SK_ID_CURR"]
)
X = pd.concat([X.reset_index(drop=True), bureau_feats.reset_index(drop=True)], axis=1)
del bureau_feats, agg

prev = pd.read_parquet("./input/lake/full/previous_application")
prev = prev[prev["SK_ID_CURR"].isin(applicant_ids)]

pa_num_cols = [
    c
    for c in prev.columns
    if c not in ("SK_ID_CURR", "SK_ID_PREV") and pd.api.types.is_numeric_dtype(prev[c])
]

pa_agg = (
    prev[["SK_ID_CURR"] + pa_num_cols]
    .groupby("SK_ID_CURR")
    .agg(["count", "mean", "max", "min", "sum"])
)
pa_agg.columns = [f"PA_{c}_{s}" for c, s in pa_agg.columns]
pa_agg["PA_N_APPS"] = prev.groupby("SK_ID_CURR").size()
del prev

pa_feats = ids.merge(pa_agg.reset_index(), on="SK_ID_CURR", how="left").drop(
    columns=["SK_ID_CURR"]
)
X = pd.concat([X.reset_index(drop=True), pa_feats.reset_index(drop=True)], axis=1)
del pa_feats, pa_agg, ids

Xv = X.to_numpy(dtype=np.float64)
Xv[~np.isfinite(Xv)] = np.nan
del X

skf = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=SEED)
oof = np.full(Xv.shape[0], np.nan, dtype=np.float64)

for fold, (tr, va) in enumerate(skf.split(Xv, y), start=1):
    clf = HistGradientBoostingClassifier(
        max_iter=100,
        learning_rate=0.1,
        max_leaf_nodes=31,
        early_stopping=False,
        random_state=SEED,
    )
    clf.fit(Xv[tr], y[tr])
    oof[va] = clf.predict_proba(Xv[va])[:, 1]
    print(f"fold {fold}/{N_SPLITS}: AUC = {roc_auc_score(y[va], oof[va]):.6f}")

final_auc = roc_auc_score(y, oof)
print(f"Final Validation Score: {final_auc:.6f}")
