from settings import DATA_ROOT, SAMPLE_FRACTION, SAMPLE_SEED
import gc
import re
import time
import warnings
import numpy as np
import pandas as pd
import lightgbm as lgb
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

warnings.filterwarnings("ignore")
np.random.seed(42)
BASE = DATA_ROOT / "lake" / "full"
applicant_ids = set()


def rd(name):
    df = pd.read_parquet(BASE / name)
    if name == "application_train":
        if SAMPLE_FRACTION < 1:
            df = df.sample(frac=SAMPLE_FRACTION, random_state=SAMPLE_SEED).reset_index(drop=True)
        applicant_ids.update(df["SK_ID_CURR"])
    elif "SK_ID_CURR" in df.columns:
        df = df[df["SK_ID_CURR"].isin(applicant_ids)]
    return df

def sd(num, den):
    """Guarded elementwise division: 0/0 and inf become NaN."""
    num = np.asarray(num, dtype=float)
    den = np.broadcast_to(np.asarray(den, dtype=float), num.shape)
    with np.errstate(divide="ignore", invalid="ignore"):
        res = num / den
    return np.where(np.isfinite(res), res, np.nan)


def pick(df, names):
    """First existing column among candidate names, else an all-NaN Series."""
    for n in names:
        if n in df.columns:
            return df[n]
    return pd.Series(np.nan, index=df.index, dtype=float)


def gcol(d, name):
    """Column by name if present, else all-NaN (used after the merges)."""
    if name in d.columns:
        return d[name]
    return pd.Series(np.nan, index=d.index, dtype=float)


def agg_spec(df, spec):
    """Keep only aggregations whose source column exists in df."""
    return {k: v for k, v in spec.items() if k in df.columns}


def flatten(g, prefix):
    g.columns = [f"{prefix}{str(a).upper()}_{str(b).upper()}" for a, b in g.columns]
    return g


app = rd("application_train")
y = app["TARGET"].to_numpy()
app = app.drop(columns=["TARGET"])
app_missing = app.isna().sum(axis=1).to_numpy()

app["DAYS_EMPLOYED_ANOM"] = (app["DAYS_EMPLOYED"] == 365243).astype(np.int8)
app["DAYS_EMPLOYED"] = app["DAYS_EMPLOYED"].replace(365243, np.nan)
app["AGE_YEARS"] = -app["DAYS_BIRTH"] / 365.25
app["EMP_YEARS"] = -app["DAYS_EMPLOYED"] / 365.25

ext = ["EXT_SOURCE_1", "EXT_SOURCE_2", "EXT_SOURCE_3"]
app["EXT_MEAN"] = app[ext].mean(axis=1)
app["EXT_STD"] = app[ext].std(axis=1)
app["EXT_MIN"] = app[ext].min(axis=1)
app["EXT_MAX"] = app[ext].max(axis=1)
app["EXT_PROD"] = app[ext].prod(axis=1)
app["EXT_23_MEAN"] = app[["EXT_SOURCE_2", "EXT_SOURCE_3"]].mean(axis=1)
app["EXT_13_MEAN"] = app[["EXT_SOURCE_1", "EXT_SOURCE_3"]].mean(axis=1)

app["CREDIT_INCOME"] = sd(app["AMT_CREDIT"], app["AMT_INCOME_TOTAL"])
app["ANNUITY_INCOME"] = sd(app["AMT_ANNUITY"], app["AMT_INCOME_TOTAL"])
app["ANNUITY_CREDIT"] = sd(app["AMT_ANNUITY"], app["AMT_CREDIT"])
app["CREDIT_TERM"] = sd(app["AMT_CREDIT"], app["AMT_ANNUITY"])
app["INCOME_PER_PERSON"] = sd(app["AMT_INCOME_TOTAL"], app["CNT_FAM_MEMBERS"])
app["CREDIT_PER_PERSON"] = sd(app["AMT_CREDIT"], app["CNT_FAM_MEMBERS"])
app["ANNUITY_PER_PERSON"] = sd(app["AMT_ANNUITY"], app["CNT_FAM_MEMBERS"])
app["GOODS_INCOME"] = sd(app["AMT_GOODS_PRICE"], app["AMT_INCOME_TOTAL"])
app["GOODS_CREDIT"] = sd(app["AMT_GOODS_PRICE"], app["AMT_CREDIT"])
app["CHILDREN_RATIO"] = sd(app["CNT_CHILDREN"], app["CNT_FAM_MEMBERS"])
app["EMP_TO_BIRTH"] = sd(app["DAYS_EMPLOYED"], app["DAYS_BIRTH"])
app["REG_TO_BIRTH"] = sd(app["DAYS_REGISTRATION"], app["DAYS_BIRTH"])
app["ID_TO_BIRTH"] = sd(app["DAYS_ID_PUBLISH"], app["DAYS_BIRTH"])
app["PHONE_TO_BIRTH"] = sd(app["DAYS_LAST_PHONE_CHANGE"], app["DAYS_BIRTH"])
app["CAR_AGE_TO_AGE"] = sd(app["OWN_CAR_AGE"], app["AGE_YEARS"])
app["DEF30_SHARE"] = sd(
    app["DEF_30_CNT_SOCIAL_CIRCLE"], app["OBS_30_CNT_SOCIAL_CIRCLE"]
)
app["DEF60_SHARE"] = sd(
    app["DEF_60_CNT_SOCIAL_CIRCLE"], app["OBS_60_CNT_SOCIAL_CIRCLE"]
)
doc_cols = [c for c in app.columns if c.startswith("FLAG_DOCUMENT_")]
app["DOC_COUNT"] = app[doc_cols].sum(axis=1)
req_cols = [c for c in app.columns if c.startswith("AMT_REQ_CREDIT_BUREAU")]
app["BUREAU_REQ_SUM"] = app[req_cols].sum(axis=1)
app["APP_MISSING_N"] = app_missing


bur = rd("bureau")
bb = rd("bureau_balance")
bb = bb[bb["SK_ID_BUREAU"].isin(set(bur["SK_ID_BUREAU"]))]
smap = {"C": 0.0, "0": 0.0, "1": 1.0, "2": 2.0, "3": 3.0, "4": 4.0, "5": 5.0}
bb["STATUS_NUM"] = bb["STATUS"].map(smap).astype(float)
bb["STATUS_DPD"] = bb["STATUS"].isin(["1", "2", "3", "4", "5"]).astype(np.int8)
bb = bb.sort_values(["SK_ID_BUREAU", "MONTHS_BALANCE"], kind="mergesort")
bbg = bb.groupby("SK_ID_BUREAU").agg(
    BB_MONTHS=("MONTHS_BALANCE", "size"),
    BB_DEPTH=("MONTHS_BALANCE", "min"),
    BB_LAST_STATUS=("STATUS_NUM", "last"),
    BB_MAX_STATUS=("STATUS_NUM", "max"),
    BB_MEAN_STATUS=("STATUS_NUM", "mean"),
    BB_DPD_MONTHS=("STATUS_DPD", "sum"),
)
bbg["BB_DPD_SHARE"] = sd(bbg["BB_DPD_MONTHS"], bbg["BB_MONTHS"])
bbg["BB_RECENT_MEAN"] = (
    bb[bb["MONTHS_BALANCE"] >= -12].groupby("SK_ID_BUREAU")["STATUS_NUM"].mean()
)
bbg["BB_OLDER_MEAN"] = (
    bb[bb["MONTHS_BALANCE"] < -12].groupby("SK_ID_BUREAU")["STATUS_NUM"].mean()
)
bbg["BB_TREND"] = bbg["BB_RECENT_MEAN"].fillna(0) - bbg["BB_OLDER_MEAN"].fillna(0)
bbg = bbg.reset_index()

bur = rd("bureau")
bur = bur.merge(bbg, on="SK_ID_BUREAU", how="left")
bur["DEBT_CREDIT"] = sd(
    pick(bur, ["AMT_CREDIT_SUM_DEBT"]), pick(bur, ["AMT_CREDIT_SUM"])
)
bur["OVERDUE_CREDIT"] = sd(
    pick(bur, ["AMT_CREDIT_SUM_OVERDUE"]), pick(bur, ["AMT_CREDIT_SUM"])
)
bur["ACTIVE_FLAG"] = (pick(bur, ["CREDIT_ACTIVE"]) == "Active").astype(np.int8)
bur["CLOSED_FLAG"] = (pick(bur, ["CREDIT_ACTIVE"]) == "Closed").astype(np.int8)
bur["BAD_FLAG"] = (pick(bur, ["CREDIT_ACTIVE"]) == "Bad debt").astype(np.int8)
bur["ENDDATE_TO_START"] = sd(
    pick(bur, ["DAYS_CREDIT_ENDDATE"]), pick(bur, ["DAYS_CREDIT"])
)
bur_agg = {
    "SK_ID_BUREAU": ["size"],
    "ACTIVE_FLAG": ["sum", "mean"],
    "CLOSED_FLAG": ["sum"],
    "BAD_FLAG": ["sum"],
    "DAYS_CREDIT": ["mean", "min", "max", "std"],
    "CREDIT_DAY_OVERDUE": ["max", "mean", "sum"],
    "DAYS_CREDIT_ENDDATE": ["max", "min", "mean"],
    "DAYS_ENDDATE_FACT": ["max", "mean"],
    "AMT_CREDIT_MAX_OVERDUE": ["max", "mean"],
    "AMT_CREDIT_SUM": ["sum", "mean", "max"],
    "AMT_CREDIT_SUM_DEBT": ["sum", "mean", "max"],
    "AMT_CREDIT_SUM_LIMIT": ["sum", "mean"],
    "AMT_CREDIT_SUM_OVERDUE": ["sum", "max"],
    "CNT_CREDIT_PROLONG": ["sum", "max"],
    "DAYS_CREDIT_UPDATE": ["max", "mean"],
    "AMT_ANNUITY": ["mean", "sum"],
    "DEBT_CREDIT": ["mean"],
    "OVERDUE_CREDIT": ["mean", "max"],
    "ENDDATE_TO_START": ["mean"],
    "BB_MONTHS": ["mean", "max"],
    "BB_DEPTH": ["mean", "max"],
    "BB_LAST_STATUS": ["mean", "max"],
    "BB_MAX_STATUS": ["max", "mean"],
    "BB_MEAN_STATUS": ["mean"],
    "BB_DPD_SHARE": ["mean", "max"],
    "BB_TREND": ["mean"],
}
bbur = flatten(bur.groupby("SK_ID_CURR").agg(agg_spec(bur, bur_agg)), "B_")
if "CREDIT_TYPE" in bur.columns:
    for t in ["Consumer credit", "Credit card"]:
        key = "B_TYPE_" + t.upper().replace(" ", "_")
        bbur = bbur.join(
            bur.loc[bur["CREDIT_TYPE"] == t].groupby("SK_ID_CURR").size().rename(key)
        )
bbur = bbur.reset_index()
del bb, bbg, bur
gc.collect()


prev = rd("previous_application")
for c in [
    "DAYS_FIRST_DRAWING",
    "DAYS_FIRST_DUE",
    "DAYS_LAST_DUE_1ST_VERSION",
    "DAYS_LAST_DUE",
    "DAYS_TERMINATION",
]:
    if c in prev.columns:
        prev[c] = prev[c].replace(365243, np.nan)
prev["APPROVED"] = (pick(prev, ["NAME_CONTRACT_STATUS"]) == "Approved").astype(np.int8)
prev["REFUSED"] = (pick(prev, ["NAME_CONTRACT_STATUS"]) == "Refused").astype(np.int8)
prev["DOWN_RATE"] = sd(
    pick(prev, ["AMT_DOWN_PAYMENT"]), pick(prev, ["AMT_APPLICATION"])
)
prev["CREDIT_TO_APP"] = sd(pick(prev, ["AMT_CREDIT"]), pick(prev, ["AMT_APPLICATION"]))
prev["ANNUITY_TO_CREDIT"] = sd(pick(prev, ["AMT_ANNUITY"]), pick(prev, ["AMT_CREDIT"]))
prev["GOODS_TO_CREDIT"] = sd(
    pick(prev, ["AMT_GOODS_PRICE"]), pick(prev, ["AMT_CREDIT"])
)
prev_agg = {
    "SK_ID_PREV": ["size"],
    "APPROVED": ["sum", "mean"],
    "REFUSED": ["sum", "mean"],
    "AMT_ANNUITY": ["mean", "max", "median"],
    "AMT_APPLICATION": ["mean", "max", "min"],
    "AMT_CREDIT": ["mean", "max", "sum"],
    "AMT_GOODS_PRICE": ["mean", "max"],
    "AMT_DOWN_PAYMENT": ["mean", "max", "sum"],
    "RATE_DOWN_PAYMENT": ["mean", "max"],
    "RATE_INTEREST_PRIMARY": ["count", "mean"],
    "RATE_INTEREST_PRIVILEGED": ["count"],
    "DAYS_DECISION": ["mean", "max", "min"],
    "CNT_PAYMENT": ["mean", "sum", "max"],
    "HOUR_APPR_PROCESS_START": ["mean"],
    "SELLERPLACE_AREA": ["nunique", "mean"],
    "DAYS_FIRST_DUE": ["max", "mean"],
    "DAYS_LAST_DUE_1ST_VERSION": ["min", "mean"],
    "DAYS_TERMINATION": ["max", "mean"],
    "NFLAG_INSURED_ON_APPROVAL": ["mean"],
    "DOWN_RATE": ["mean"],
    "CREDIT_TO_APP": ["mean"],
    "ANNUITY_TO_CREDIT": ["mean"],
    "GOODS_TO_CREDIT": ["mean"],
}
pagg = flatten(prev.groupby("SK_ID_CURR").agg(agg_spec(prev, prev_agg)), "P_")
for col, vals in [
    ("NAME_CLIENT_TYPE", ["Repeater", "New", "Refreshed"]),
    ("NAME_PORTFOLIO", ["Cash", "POS", "Cards"]),
    ("CHANNEL_TYPE", ["Country-wide", "Credit and cash outlets", "Stone"]),
]:
    if col in prev.columns:
        for v in vals:
            key = (
                "P_CNT_"
                + col.replace("NAME_", "")
                + "_"
                + v.upper().replace(" ", "_").replace("-", "_")
            )
            pagg = pagg.join(
                prev.loc[prev[col] == v].groupby("SK_ID_CURR").size().rename(key)
            )
pagg = pagg.reset_index()
del prev
gc.collect()


pos = rd("POS_CASH_balance")
pos = pos.sort_values(["SK_ID_CURR", "MONTHS_BALANCE"], kind="mergesort")
pos["DPD_FLAG"] = (pick(pos, ["SK_DPD"]) > 0).astype(np.int8)
pos["DPD_DEF_FLAG"] = (pick(pos, ["SK_DPD_DEF"]) > 0).astype(np.int8)
pos_agg = {
    "SK_ID_PREV": ["size"],
    "MONTHS_BALANCE": ["min", "max"],
    "CNT_INSTALMENT": ["mean", "max", "sum"],
    "CNT_INSTALMENT_FUTURE": ["mean", "max", "sum", "last"],
    "SK_DPD": ["max", "mean", "sum"],
    "SK_DPD_DEF": ["max", "mean", "sum"],
    "DPD_FLAG": ["sum", "mean"],
    "DPD_DEF_FLAG": ["sum", "mean"],
}
gpos = flatten(pos.groupby("SK_ID_CURR").agg(agg_spec(pos, pos_agg)), "POS_")
if "NAME_CONTRACT_STATUS" in pos.columns:
    for st in ["Active", "Completed", "Signed"]:
        gpos = gpos.join(
            pos.loc[pos["NAME_CONTRACT_STATUS"] == st]
            .groupby("SK_ID_CURR")
            .size()
            .rename("POS_STATUS_" + st.upper())
        )
gpos = gpos.reset_index()
del pos
gc.collect()


cc = rd("credit_card_balance")
if "AMT_INST_MIN_CURRENT" in cc.columns and "AMT_INST_MIN_REGULARITY" not in cc.columns:
    cc = cc.rename(columns={"AMT_INST_MIN_CURRENT": "AMT_INST_MIN_REGULARITY"})
if "AMT_RECEIVABLE" in cc.columns and "AMT_RECIVABLE" not in cc.columns:
    cc = cc.rename(columns={"AMT_RECEIVABLE": "AMT_RECIVABLE"})
cc = cc.sort_values(["SK_ID_CURR", "MONTHS_BALANCE"], kind="mergesort")
cc["UTIL"] = sd(pick(cc, ["AMT_BALANCE"]), pick(cc, ["AMT_CREDIT_LIMIT_ACTUAL"]))
cc["ATM_SHARE"] = sd(
    pick(cc, ["AMT_DRAWINGS_ATM_CURRENT"]), pick(cc, ["AMT_DRAWINGS_CURRENT"])
)
cc["PAY_TO_MIN"] = sd(
    pick(cc, ["AMT_PAYMENT_CURRENT"]), pick(cc, ["AMT_INST_MIN_REGULARITY"])
)
cc["DPD_FLAG"] = (pick(cc, ["SK_DPD"]) > 0).astype(np.int8)
cc["BAL_POS"] = (pick(cc, ["AMT_BALANCE"]) > 0).astype(np.int8)
cc_agg = {
    "SK_ID_PREV": ["size"],
    "MONTHS_BALANCE": ["min", "max"],
    "AMT_BALANCE": ["mean", "max", "last"],
    "AMT_CREDIT_LIMIT_ACTUAL": ["mean", "max", "last"],
    "AMT_DRAWINGS_CURRENT": ["sum", "mean", "max"],
    "AMT_DRAWINGS_ATM_CURRENT": ["sum", "mean"],
    "AMT_PAYMENT_CURRENT": ["mean", "sum"],
    "AMT_PAYMENT_TOTAL_CURRENT": ["mean", "sum"],
    "AMT_INST_MIN_REGULARITY": ["mean"],
    "AMT_RECEIVABLE_PRINCIPAL": ["mean", "max"],
    "AMT_RECIVABLE": ["mean", "max"],
    "CNT_DRAWINGS_CURRENT": ["sum", "mean"],
    "CNT_DRAWINGS_ATM_CURRENT": ["sum", "mean"],
    "CNT_INSTALMENT_MATURE_CUM": ["max", "last"],
    "SK_DPD": ["max", "mean", "sum"],
    "SK_DPD_DEF": ["max", "mean"],
    "UTIL": ["mean", "max", "last"],
    "ATM_SHARE": ["mean"],
    "PAY_TO_MIN": ["mean", "min"],
    "DPD_FLAG": ["sum", "mean"],
    "BAL_POS": ["mean"],
}
gcc = flatten(cc.groupby("SK_ID_CURR").agg(agg_spec(cc, cc_agg)), "CC_")
gcc = gcc.reset_index()
del cc
gc.collect()


inst = rd("installments_payments")
inst["PAY_RATIO"] = sd(pick(inst, ["AMT_PAYMENT"]), pick(inst, ["AMT_INSTALMENT"]))
inst["LATE_DAYS"] = pick(inst, ["DAYS_ENTRY_PAYMENT"]) - pick(inst, ["DAYS_INSTALMENT"])
inst["LATE_FLAG"] = (inst["LATE_DAYS"] > 0).astype(np.int8)
inst["UNDERPAID_FLAG"] = ((inst["PAY_RATIO"] < 1) & inst["PAY_RATIO"].notna()).astype(
    np.int8
)
inst["MISSED_FLAG"] = pick(inst, ["AMT_PAYMENT"]).isna().astype(np.int8)
inst_agg = {
    "SK_ID_PREV": ["size"],
    "AMT_INSTALMENT": ["sum", "mean", "max"],
    "AMT_PAYMENT": ["sum", "mean"],
    "PAY_RATIO": ["mean", "min", "max", "std"],
    "LATE_DAYS": ["mean", "max", "min", "std"],
    "LATE_FLAG": ["sum", "mean"],
    "UNDERPAID_FLAG": ["mean"],
    "MISSED_FLAG": ["sum", "mean"],
    "DAYS_INSTALMENT": ["max", "min"],
    "DAYS_ENTRY_PAYMENT": ["max", "min"],
}
ginst = flatten(inst.groupby("SK_ID_CURR").agg(agg_spec(inst, inst_agg)), "IN_")
ginst = ginst.reset_index()
del inst
gc.collect()


df = app.copy()
for extra in [bbur, pagg, gpos, gcc, ginst]:
    df = df.merge(extra, on="SK_ID_CURR", how="left")
del bbur, pagg, gpos, gcc, ginst, app
gc.collect()

df["B_DEBT_TO_INCOME"] = sd(
    gcol(df, "B_AMT_CREDIT_SUM_DEBT_SUM"), gcol(df, "AMT_INCOME_TOTAL")
)
df["B_CREDIT_TO_INCOME"] = sd(
    gcol(df, "B_AMT_CREDIT_SUM_SUM"), gcol(df, "AMT_INCOME_TOTAL")
)
df["B_OVERDUE_TO_INCOME"] = sd(
    gcol(df, "B_AMT_CREDIT_SUM_OVERDUE_SUM"), gcol(df, "AMT_INCOME_TOTAL")
)
df["P_CREDIT_TO_INCOME"] = sd(
    gcol(df, "P_AMT_CREDIT_SUM"), gcol(df, "AMT_INCOME_TOTAL")
)
df["P_ANNUITY_TO_INCOME"] = sd(
    gcol(df, "P_AMT_ANNUITY_MEAN"), gcol(df, "AMT_INCOME_TOTAL")
)
df["IN_PAYMENT_TO_INCOME"] = sd(
    gcol(df, "IN_AMT_PAYMENT_SUM"), gcol(df, "AMT_INCOME_TOTAL")
)
df["CC_BAL_TO_INCOME"] = sd(
    gcol(df, "CC_AMT_BALANCE_MEAN"), gcol(df, "AMT_INCOME_TOTAL")
)
df["CUR_TO_B_CREDIT"] = sd(gcol(df, "AMT_CREDIT"), gcol(df, "B_AMT_CREDIT_SUM_SUM"))
df["TOTAL_LOANS"] = gcol(df, "B_SK_ID_BUREAU_SIZE").fillna(0) + gcol(
    df, "P_SK_ID_PREV_SIZE"
).fillna(0)
df["APPROVED_TO_BUREAU"] = sd(
    gcol(df, "P_APPROVED_SUM"), gcol(df, "B_SK_ID_BUREAU_SIZE")
)
df["DPD_ANY"] = (
    (gcol(df, "POS_SK_DPD_MAX").fillna(0) > 0)
    | (gcol(df, "CC_SK_DPD_MAX").fillna(0) > 0)
).astype(np.int8)

seen = {}
new_cols = []
for c in df.columns:
    c = re.sub(r"[^A-Za-z0-9_]", "_", str(c))
    if c in seen:
        seen[c] += 1
        c = f"{c}_{seen[c]}"
    else:
        seen[c] = 0
    new_cols.append(c)
df.columns = new_cols

X = df.drop(columns=["SK_ID_CURR"]).copy()
num_cols, cat_cols = [], []
for c in X.columns:
    if pd.api.types.is_numeric_dtype(X[c].dtype):
        num_cols.append(c)
    else:
        cat_cols.append(c)
for c in cat_cols:
    X[c] = X[c].astype("category")
X[num_cols] = X[num_cols].astype(np.float32)
X = X.replace([np.inf, -np.inf], np.nan)


params = dict(
    objective="binary",
    n_estimators=700,
    learning_rate=0.07,
    num_leaves=31,
    min_child_samples=60,
    subsample=0.8,
    subsample_freq=1,
    colsample_bytree=0.4,
    reg_lambda=5.0,
    max_bin=127,
    random_state=42,
    n_jobs=1,
    deterministic=True,
    force_row_wise=True,
    verbosity=-1,
)

oof = np.zeros(len(X))
skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
for fold, (tr, va) in enumerate(skf.split(X, y)):
    clf = lgb.LGBMClassifier(**params)
    clf.fit(X.iloc[tr], y[tr])
    oof[va] = clf.predict_proba(X.iloc[va])[:, 1]
    print(
        f"fold {fold}: AUC={roc_auc_score(y[va], oof[va]):.6f} "
    )

auc = roc_auc_score(y, oof)
print(f"Final Validation Score: {auc:.6f}")
