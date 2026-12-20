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

bu_cat_cols = [
    c
    for c in ["CREDIT_ACTIVE", "CREDIT_TYPE", "CREDIT_CURRENCY"]
    if c in bureau.columns
]
bu_cat_parts = []
for c in bu_cat_cols:
    ct = pd.crosstab(bureau["SK_ID_CURR"], bureau[c].astype(str))
    ct.columns = [f"BU_{c}_N_{v}" for v in ct.columns]
    bu_cat_parts.append(ct)
    del ct
if bu_cat_parts:
    bu_cat = pd.concat(bu_cat_parts, axis=1)
    bu_cat.index.name = "SK_ID_CURR"
    agg = agg.join(bu_cat)
    del bu_cat
del bu_cat_parts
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

pa_cat_cols = [
    c
    for c in [
        "NAME_CONTRACT_TYPE",
        "NAME_CONTRACT_STATUS",
        "NAME_CLIENT_TYPE",
        "NAME_PORTFOLIO",
        "NAME_PRODUCT_TYPE",
        "CHANNEL_TYPE",
        "NAME_PAYMENT_TYPE",
        "CODE_REJECT_REASON",
        "NAME_YIELD_GROUP",
    ]
    if c in prev.columns
]
pa_cat_parts = []
for c in pa_cat_cols:
    ct = pd.crosstab(prev["SK_ID_CURR"], prev[c].astype(str))
    ct.columns = [f"PA_{c}_N_{v}" for v in ct.columns]
    pa_cat_parts.append(ct)
    del ct
if pa_cat_parts:
    pa_cat = pd.concat(pa_cat_parts, axis=1)
    pa_cat.index.name = "SK_ID_CURR"
    pa_agg = pa_agg.join(pa_cat)
    del pa_cat
del pa_cat_parts
del prev

pa_feats = ids.merge(pa_agg.reset_index(), on="SK_ID_CURR", how="left").drop(
    columns=["SK_ID_CURR"]
)
X = pd.concat([X.reset_index(drop=True), pa_feats.reset_index(drop=True)], axis=1)
del pa_feats, pa_agg

inst = pd.read_parquet("./input/lake/full/installments_payments")
inst = inst[inst["SK_ID_CURR"].isin(applicant_ids)].copy()

ip_num_cols = [
    c
    for c in inst.columns
    if c not in ("SK_ID_CURR", "SK_ID_PREV") and pd.api.types.is_numeric_dtype(inst[c])
]

inst.drop(
    columns=[c for c in inst.columns if c not in ["SK_ID_CURR"] + ip_num_cols],
    inplace=True,
)

if "DAYS_ENTRY_PAYMENT" in inst.columns and "DAYS_INSTALMENT" in inst.columns:
    days_due = pd.to_numeric(inst["DAYS_INSTALMENT"], errors="coerce")
    days_paid = pd.to_numeric(inst["DAYS_ENTRY_PAYMENT"], errors="coerce")
    inst["PAYMENT_DELAY"] = days_paid - days_due
    del days_due, days_paid
if "AMT_PAYMENT" in inst.columns and "AMT_INSTALMENT" in inst.columns:
    amt_due = pd.to_numeric(inst["AMT_INSTALMENT"], errors="coerce")
    amt_paid = pd.to_numeric(inst["AMT_PAYMENT"], errors="coerce")
    inst["PAYMENT_RATIO"] = amt_paid / amt_due.mask(amt_due == 0.0)
    del amt_due, amt_paid

ip_agg = inst.groupby("SK_ID_CURR").agg(["count", "mean", "max", "min", "sum"])
ip_agg.columns = [f"IP_{c}_{s}" for c, s in ip_agg.columns]
ip_agg["IP_N_INST"] = inst.groupby("SK_ID_CURR").size()
del inst

ip_feats = ids.merge(ip_agg.reset_index(), on="SK_ID_CURR", how="left").drop(
    columns=["SK_ID_CURR"]
)
X = pd.concat([X.reset_index(drop=True), ip_feats.reset_index(drop=True)], axis=1)
del ip_feats, ip_agg

ccb = pd.read_parquet("./input/lake/full/credit_card_balance")
ccb = ccb[ccb["SK_ID_CURR"].isin(applicant_ids)]

cc_num_cols = [
    c
    for c in ccb.columns
    if c not in ("SK_ID_CURR", "SK_ID_PREV") and pd.api.types.is_numeric_dtype(ccb[c])
]

ccb = ccb[["SK_ID_CURR"] + cc_num_cols].copy()

if "AMT_BALANCE" in ccb.columns and "AMT_CREDIT_LIMIT_ACTUAL" in ccb.columns:
    bal = pd.to_numeric(ccb["AMT_BALANCE"], errors="coerce")
    lim = pd.to_numeric(ccb["AMT_CREDIT_LIMIT_ACTUAL"], errors="coerce")
    ccb["UTILIZATION"] = bal / lim.mask(lim == 0.0)
    del bal, lim
if "AMT_PAYMENT_CURRENT" in ccb.columns and "AMT_INST_MIN_REGULARITY" in ccb.columns:
    pay = pd.to_numeric(ccb["AMT_PAYMENT_CURRENT"], errors="coerce")
    mnd = pd.to_numeric(ccb["AMT_INST_MIN_REGULARITY"], errors="coerce")
    ccb["PAY_TO_MIN"] = pay / mnd.mask(mnd == 0.0)
    del pay, mnd

cc_agg = ccb.groupby("SK_ID_CURR").agg(["count", "mean", "max", "min", "sum"])
cc_agg.columns = [f"CC_{c}_{s}" for c, s in cc_agg.columns]
cc_agg["CC_N_ROWS"] = ccb.groupby("SK_ID_CURR").size()
del ccb

cc_feats = ids.merge(cc_agg.reset_index(), on="SK_ID_CURR", how="left").drop(
    columns=["SK_ID_CURR"]
)
X = pd.concat([X.reset_index(drop=True), cc_feats.reset_index(drop=True)], axis=1)
del cc_feats, cc_agg, ids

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
