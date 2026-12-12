from settings import DATA_ROOT, SAMPLE_FRACTION, SAMPLE_SEED
import gc
import re

import numpy as np
import pandas as pd
import xgboost as xgb
import lightgbm as lgb
from catboost import CatBoostClassifier
from scipy.stats import rankdata
from sklearn.calibration import CalibratedClassifierCV
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, QuantileTransformer
from sklearn.svm import LinearSVC

np.random.seed(42)
LAKE = DATA_ROOT / "lake" / "full"

def sdiv(num, den):
    num = pd.Series(num, dtype="float64")
    den = pd.Series(den, dtype="float64")
    den = den.mask(den.abs() < 1e-12)
    return (num / den).astype("float32")


def getc(df, name):
    if name in df.columns:
        return df[name].astype("float64")
    return pd.Series(np.nan, index=df.index, dtype="float64")


def do_agg(df, spec, key):
    spec = {o: (c, f) for o, (c, f) in spec.items() if c in df.columns}
    if not spec:
        return None
    return df.groupby(key).agg(**spec).reset_index()


def cat_counts(df, key, colname, prefix, k=6):
    if colname not in df.columns:
        return None
    cnt = df.groupby([key, colname], observed=True).size().rename("n").reset_index()
    if not len(cnt):
        return None
    top = (
        cnt.groupby(colname)["n"]
        .sum()
        .sort_values(ascending=False)
        .head(k)
        .index.tolist()
    )
    cnt = cnt[cnt[colname].isin(top)]
    wide = cnt.pivot(index=key, columns=colname, values="n").reset_index()
    wide.columns = [key] + [f"{prefix}_{i}" for i in range(wide.shape[1] - 1)]
    return wide


app = pd.read_parquet(LAKE / "application_train")
if SAMPLE_FRACTION < 1:
    app = app.sample(frac=SAMPLE_FRACTION, random_state=SAMPLE_SEED).reset_index(drop=True)
applicant_ids = set(app["SK_ID_CURR"])

inc = getc(app, "AMT_INCOME_TOTAL")
cre = getc(app, "AMT_CREDIT")
ann = getc(app, "AMT_ANNUITY")
goods = getc(app, "AMT_GOODS_PRICE")
fam = getc(app, "CNT_FAM_MEMBERS")
ch = getc(app, "CNT_CHILDREN")
birth = getc(app, "DAYS_BIRTH")
emp = getc(app, "DAYS_EMPLOYED")
if "DAYS_EMPLOYED" in app.columns:
    emp = emp.where(emp != 365243)

app["R_CREDIT_INCOME"] = sdiv(cre, inc)
app["R_ANNUITY_INCOME"] = sdiv(ann, inc)
app["R_ANNUITY_CREDIT"] = sdiv(ann, cre)
app["R_CREDIT_TERM"] = sdiv(cre, ann)
app["R_GOODS_INCOME"] = sdiv(goods, inc)
app["R_GOODS_CREDIT"] = sdiv(goods, cre)
app["R_INCOME_PER_FAM"] = sdiv(inc, fam)
app["R_INCOME_PER_PERSON"] = sdiv(inc, fam + ch + 1.0)
app["R_ANNUITY_PER_FAM"] = sdiv(ann, fam)
app["R_CHILD_PER_FAM"] = sdiv(ch, fam)
app["R_GOODS_PERSON"] = sdiv(goods, fam + ch + 1.0)
app["R_EMP_BIRTH"] = sdiv(emp, birth)

ext = [c for c in ["EXT_SOURCE_1", "EXT_SOURCE_2", "EXT_SOURCE_3"] if c in app.columns]
if ext:
    E = app[ext].astype("float64")
    app["EXT_MEAN"] = E.mean(axis=1).astype("float32")
    app["EXT_STD"] = E.std(axis=1).astype("float32")
    app["EXT_MIN"] = E.min(axis=1).astype("float32")
    app["EXT_MAX"] = E.max(axis=1).astype("float32")
    app["EXT_PROD"] = E.prod(axis=1).astype("float32")
    for i in range(len(ext)):
        for j in range(i + 1, len(ext)):
            app["EXT_PAIR_%d%d_P" % (i, j)] = (E[ext[i]] * E[ext[j]]).astype("float32")
            app["EXT_PAIR_%d%d_M" % (i, j)] = ((E[ext[i]] + E[ext[j]]) / 2.0).astype(
                "float32"
            )
    app["EXT_X_AGE"] = (E.mean(axis=1) * (-birth / 365.25)).astype("float32")

doc_cols = [
    c
    for c in app.columns
    if c.startswith("FLAG_DOCUMENT_") and app[c].dtype.kind in "fib"
]
if doc_cols:
    app["DOC_FLAG_SUM"] = app[doc_cols].fillna(0).sum(axis=1).astype("float32")
flag_cols = [
    c
    for c in app.columns
    if c.startswith("FLAG_") and c not in doc_cols and app[c].dtype.kind in "fib"
]
if flag_cols:
    app["OTHER_FLAG_SUM"] = app[flag_cols].fillna(0).sum(axis=1).astype("float32")

for a, b in [
    ("DEF_30_CNT_SOCIAL_CIRCLE", "OBS_30_CNT_SOCIAL_CIRCLE"),
    ("DEF_60_CNT_SOCIAL_CIRCLE", "OBS_60_CNT_SOCIAL_CIRCLE"),
]:
    if a in app.columns and b in app.columns:
        app["R_" + a] = sdiv(getc(app, a), getc(app, b))

req_cols = [
    c
    for c in app.columns
    if c.startswith("AMT_REQ_CREDIT_BUREAU") and app[c].dtype.kind in "fi"
]
if req_cols:
    app["BUREAU_REQ_SUM"] = app[req_cols].fillna(0).sum(axis=1).astype("float32")
    app["BUREAU_REQ_MAX"] = app[req_cols].max(axis=1).astype("float32")

bld_cols = [
    c
    for c in app.columns
    if c.endswith(("_AVG", "_MEDI", "_MODE")) and app[c].dtype.kind in "fi"
]
if bld_cols:
    B = app[bld_cols].astype("float64")
    app["BUILD_MEAN"] = B.mean(axis=1).astype("float32")
    app["BUILD_STD"] = B.std(axis=1).astype("float32")
    app["BUILD_CNT"] = B.notna().sum(axis=1).astype("float32")

bureau_raw = pd.read_parquet(LAKE / "bureau")
if SAMPLE_FRACTION < 1:
    bureau_raw = bureau_raw[bureau_raw["SK_ID_CURR"].isin(applicant_ids)].copy()
bb = pd.read_parquet(LAKE / "bureau_balance")
if SAMPLE_FRACTION < 1:
    bb = bb[bb["SK_ID_BUREAU"].isin(set(bureau_raw["SK_ID_BUREAU"]))].copy()
dpd_map = {"C": 0.0, "0": 0.0, "1": 1.0, "2": 2.0, "3": 3.0, "4": 4.0, "5": 5.0}
bb["DPD"] = bb["STATUS"].map(dpd_map).astype("float32")
bb["IS_C"] = (bb["STATUS"] == "C").astype("float32")
bb["IS_0"] = (bb["STATUS"] == "0").astype("float32")
bb["IS_LATE"] = (bb["DPD"].fillna(0) > 0).astype("float32")
bb["IS_5"] = (bb["STATUS"] == "5").astype("float32")
bb_g = (
    bb.groupby("SK_ID_BUREAU")
    .agg(
        BB_MONTHS=("MONTHS_BALANCE", "size"),
        BB_RECENT=("MONTHS_BALANCE", "max"),
        BB_EARLIEST=("MONTHS_BALANCE", "min"),
        BB_MAX_DPD=("DPD", "max"),
        BB_MEAN_DPD=("DPD", "mean"),
        BB_C_SHARE=("IS_C", "mean"),
        BB_0_SHARE=("IS_0", "mean"),
        BB_LATE_SHARE=("IS_LATE", "mean"),
        BB_S5=("IS_5", "sum"),
    )
    .reset_index()
)
del bb
gc.collect()

bureau = bureau_raw.merge(bb_g, on="SK_ID_BUREAU", how="left")
del bb_g, bureau_raw
gc.collect()

if "CREDIT_ACTIVE" in bureau.columns:
    bureau["IS_ACTIVE"] = (bureau["CREDIT_ACTIVE"] == "Active").astype("float32")
else:
    bureau["IS_ACTIVE"] = np.nan
bureau["DEBT_CREDIT"] = sdiv(
    getc(bureau, "AMT_CREDIT_SUM_DEBT"), getc(bureau, "AMT_CREDIT_SUM")
)
ovr = getc(bureau, "AMT_CREDIT_SUM_OVERDUE")
bureau["HAS_OVERDUE"] = (ovr.fillna(0) > 0).astype("float32")
bureau["ANNUITY_CREDIT"] = sdiv(
    getc(bureau, "AMT_ANNUITY"), getc(bureau, "AMT_CREDIT_SUM")
)
bureau["REMAIN_TERM"] = (
    getc(bureau, "DAYS_CREDIT_ENDDATE") - getc(bureau, "DAYS_CREDIT")
).astype("float32")
if "CREDIT_TYPE" in bureau.columns:
    bureau["IS_CONSUMER"] = (bureau["CREDIT_TYPE"] == "Consumer credit").astype(
        "float32"
    )
    bureau["IS_CCTYPE"] = (bureau["CREDIT_TYPE"] == "Credit card").astype("float32")
else:
    bureau["IS_CONSUMER"] = np.nan
    bureau["IS_CCTYPE"] = np.nan

bu_g = do_agg(
    bureau,
    {
        "BU_N": ("SK_ID_BUREAU", "size"),
        "BU_ACTIVE_N": ("IS_ACTIVE", "sum"),
        "BU_ACTIVE_SHARE": ("IS_ACTIVE", "mean"),
        "BU_SUM_CREDIT": ("AMT_CREDIT_SUM", "sum"),
        "BU_MEAN_CREDIT": ("AMT_CREDIT_SUM", "mean"),
        "BU_MAX_CREDIT": ("AMT_CREDIT_SUM", "max"),
        "BU_MIN_CREDIT": ("AMT_CREDIT_SUM", "min"),
        "BU_STD_CREDIT": ("AMT_CREDIT_SUM", "std"),
        "BU_SUM_DEBT": ("AMT_CREDIT_SUM_DEBT", "sum"),
        "BU_MEAN_DEBT": ("AMT_CREDIT_SUM_DEBT", "mean"),
        "BU_MAX_DEBT": ("AMT_CREDIT_SUM_DEBT", "max"),
        "BU_DEBT_CREDIT_MEAN": ("DEBT_CREDIT", "mean"),
        "BU_DEBT_CREDIT_MAX": ("DEBT_CREDIT", "max"),
        "BU_MEAN_LIMIT": ("AMT_CREDIT_SUM_LIMIT", "mean"),
        "BU_OVERDUE_N": ("HAS_OVERDUE", "sum"),
        "BU_OVERDUE_SUM": ("AMT_CREDIT_SUM_OVERDUE", "sum"),
        "BU_DAY_OVERDUE_MAX": ("CREDIT_DAY_OVERDUE", "max"),
        "BU_DAY_OVERDUE_MEAN": ("CREDIT_DAY_OVERDUE", "mean"),
        "BU_DAYS_CREDIT_MAX": ("DAYS_CREDIT", "max"),
        "BU_DAYS_CREDIT_MIN": ("DAYS_CREDIT", "min"),
        "BU_DAYS_CREDIT_MEAN": ("DAYS_CREDIT", "mean"),
        "BU_DAYS_CREDIT_STD": ("DAYS_CREDIT", "std"),
        "BU_ENDDATE_MAX": ("DAYS_CREDIT_ENDDATE", "max"),
        "BU_ENDDATE_MEAN": ("DAYS_CREDIT_ENDDATE", "mean"),
        "BU_REMAIN_TERM_MAX": ("REMAIN_TERM", "max"),
        "BU_REMAIN_TERM_MEAN": ("REMAIN_TERM", "mean"),
        "BU_UPDATE_MAX": ("DAYS_CREDIT_UPDATE", "max"),
        "BU_PROLONG_N": ("CNT_CREDIT_PROLONG", "sum"),
        "BU_ANNUITY_SUM": ("AMT_ANNUITY", "sum"),
        "BU_ANNUITY_MEAN": ("AMT_ANNUITY", "mean"),
        "BU_ANNUITY_CREDIT_MEAN": ("ANNUITY_CREDIT", "mean"),
        "BU_CONSUMER_N": ("IS_CONSUMER", "sum"),
        "BU_CCTYPE_N": ("IS_CCTYPE", "sum"),
        "BU_BB_MAX_DPD": ("BB_MAX_DPD", "max"),
        "BU_BB_MEAN_DPD": ("BB_MEAN_DPD", "mean"),
        "BU_BB_LATE_SHARE": ("BB_LATE_SHARE", "mean"),
        "BU_BB_S5_SUM": ("BB_S5", "sum"),
        "BU_BB_MONTHS_MEAN": ("BB_MONTHS", "mean"),
        "BU_BB_MONTHS_MAX": ("BB_MONTHS", "max"),
        "BU_BB_RECENT_MAX": ("BB_RECENT", "max"),
    },
    "SK_ID_CURR",
)
act = bureau[bureau["IS_ACTIVE"] == 1.0]
bu_act = do_agg(
    act,
    {
        "BU_ACT_N": ("SK_ID_BUREAU", "size"),
        "BU_ACT_DEBT": ("AMT_CREDIT_SUM_DEBT", "sum"),
        "BU_ACT_CREDIT": ("AMT_CREDIT_SUM", "sum"),
        "BU_ACT_ANNUITY": ("AMT_ANNUITY", "sum"),
        "BU_ACT_DAY_OVERDUE_MAX": ("CREDIT_DAY_OVERDUE", "max"),
        "BU_ACT_ENDDATE_MAX": ("DAYS_CREDIT_ENDDATE", "max"),
        "BU_ACT_BB_LATE_SHARE": ("BB_LATE_SHARE", "mean"),
    },
    "SK_ID_CURR",
)
bu_type = cat_counts(bureau, "SK_ID_CURR", "CREDIT_TYPE", "BU_TYPE", k=6)
del bureau, act
gc.collect()

prev = pd.read_parquet(LAKE / "previous_application")        
if SAMPLE_FRACTION < 1:
    prev = prev[prev["SK_ID_CURR"].isin(applicant_ids)].copy()
for nm, val in [
    ("APPROVED", "Approved"),
    ("REFUSED", "Refused"),
    ("CANCELED", "Canceled"),
    ("UNUSED", "Unused offer"),
]:
    if "NAME_CONTRACT_STATUS" in prev.columns:
        prev[nm] = (prev["NAME_CONTRACT_STATUS"] == val).astype("float32")
    else:
        prev[nm] = np.nan
prev["APP_TO_CREDIT"] = sdiv(getc(prev, "AMT_APPLICATION"), getc(prev, "AMT_CREDIT"))
prev["ANNUITY_CREDIT"] = sdiv(getc(prev, "AMT_ANNUITY"), getc(prev, "AMT_CREDIT"))
prev["DOWN_RATE"] = sdiv(getc(prev, "AMT_DOWN_PAYMENT"), getc(prev, "AMT_CREDIT"))
prev["GOODS_CREDIT"] = sdiv(getc(prev, "AMT_GOODS_PRICE"), getc(prev, "AMT_CREDIT"))
prev["INSURED"] = (
    getc(prev, "NFLAG_INSURED_ON_APPROVAL")
    if "NFLAG_INSURED_ON_APPROVAL" in prev.columns
    else np.nan
)
if "NAME_YIELD_GROUP" in prev.columns:
    prev["HIGH_YIELD"] = (prev["NAME_YIELD_GROUP"] == "high").astype("float32")
else:
    prev["HIGH_YIELD"] = np.nan

pr_g = do_agg(
    prev,
    {
        "PR_N": ("SK_ID_PREV", "size"),
        "PR_LOAN_N": ("SK_ID_PREV", "nunique"),
        "PR_APPROVED_N": ("APPROVED", "sum"),
        "PR_REFUSED_N": ("REFUSED", "sum"),
        "PR_CANCELED_N": ("CANCELED", "sum"),
        "PR_UNUSED_N": ("UNUSED", "sum"),
        "PR_APPROVED_SHARE": ("APPROVED", "mean"),
        "PR_REFUSED_SHARE": ("REFUSED", "mean"),
        "PR_CREDIT_MEAN": ("AMT_CREDIT", "mean"),
        "PR_CREDIT_MAX": ("AMT_CREDIT", "max"),
        "PR_CREDIT_SUM": ("AMT_CREDIT", "sum"),
        "PR_ANNUITY_MEAN": ("AMT_ANNUITY", "mean"),
        "PR_ANNUITY_SUM": ("AMT_ANNUITY", "sum"),
        "PR_GOODS_MEAN": ("AMT_GOODS_PRICE", "mean"),
        "PR_DOWN_MEAN": ("RATE_DOWN_PAYMENT", "mean"),
        "PR_DOWN_RATE_MEAN": ("DOWN_RATE", "mean"),
        "PR_DAYS_DECISION_MAX": ("DAYS_DECISION", "max"),
        "PR_DAYS_DECISION_MIN": ("DAYS_DECISION", "min"),
        "PR_DAYS_DECISION_MEAN": ("DAYS_DECISION", "mean"),
        "PR_APP_TO_CREDIT_MEAN": ("APP_TO_CREDIT", "mean"),
        "PR_ANNUITY_CREDIT_MEAN": ("ANNUITY_CREDIT", "mean"),
        "PR_GOODS_CREDIT_MEAN": ("GOODS_CREDIT", "mean"),
        "PR_TERMINATION_MAX": ("DAYS_TERMINATION", "max"),
        "PR_INSURED_MEAN": ("INSURED", "mean"),
        "PR_HIGH_YIELD_N": ("HIGH_YIELD", "sum"),
        "PR_SELLER_N": ("SELLERPLACE_AREA", "nunique"),
        "PR_COMB_N": ("PRODUCT_COMBINATION", "nunique"),
        "PR_INT_RATE_MEAN": ("RATE_INTEREST_PRIMARY", "mean"),
    },
    "SK_ID_CURR",
)
pr_type = cat_counts(prev, "SK_ID_CURR", "NAME_CONTRACT_TYPE", "PR_TYPE", k=4)
del prev
gc.collect()

pos = pd.read_parquet(LAKE / "POS_CASH_balance")            
if SAMPLE_FRACTION < 1:
    pos = pos[pos["SK_ID_CURR"].isin(applicant_ids)].copy()
pos["IS_DPD"] = (getc(pos, "SK_DPD").fillna(0) > 0).astype("float32")
pos["IS_DPD_DEF"] = (getc(pos, "SK_DPD_DEF").fillna(0) > 0).astype("float32")
if "NAME_CONTRACT_STATUS" in pos.columns:
    pos["IS_ACTIVE_ST"] = (pos["NAME_CONTRACT_STATUS"] == "Active").astype("float32")
else:
    pos["IS_ACTIVE_ST"] = np.nan
remf = getc(pos, "CNT_INSTALMENT_FUTURE")
pos["DONE"] = ((remf == 0) & remf.notna()).astype("float32")

pc_g = do_agg(
    pos,
    {
        "PC_N": ("SK_ID_PREV", "size"),
        "PC_LOAN_N": ("SK_ID_PREV", "nunique"),
        "PC_RECENT": ("MONTHS_BALANCE", "max"),
        "PC_EARLIEST": ("MONTHS_BALANCE", "min"),
        "PC_TENOR_MEAN": ("CNT_INSTALMENT", "mean"),
        "PC_TENOR_MAX": ("CNT_INSTALMENT", "max"),
        "PC_REMAIN_MEAN": ("CNT_INSTALMENT_FUTURE", "mean"),
        "PC_REMAIN_MAX": ("CNT_INSTALMENT_FUTURE", "max"),
        "PC_DONE_SHARE": ("DONE", "mean"),
        "PC_ACTIVE_ST_SHARE": ("IS_ACTIVE_ST", "mean"),
        "PC_DPD_MEAN": ("SK_DPD", "mean"),
        "PC_DPD_MAX": ("SK_DPD", "max"),
        "PC_DPD_SHARE": ("IS_DPD", "mean"),
        "PC_DPDDEF_MEAN": ("SK_DPD_DEF", "mean"),
        "PC_DPDDEF_MAX": ("SK_DPD_DEF", "max"),
        "PC_DPDDEF_SHARE": ("IS_DPD_DEF", "mean"),
    },
    "SK_ID_CURR",
)
prec = pos[pos["MONTHS_BALANCE"] >= -12]
pc_rec = do_agg(
    prec,
    {
        "PC_REC_N": ("SK_ID_PREV", "size"),
        "PC_REC_DPD_MEAN": ("SK_DPD", "mean"),
        "PC_REC_DPD_SHARE": ("IS_DPD", "mean"),
        "PC_REC_DPDDEF_SHARE": ("IS_DPD_DEF", "mean"),
        "PC_REC_REMAIN_MEAN": ("CNT_INSTALMENT_FUTURE", "mean"),
    },
    "SK_ID_CURR",
)
del pos, prec
gc.collect()

ins = pd.read_parquet(LAKE / "installments_payments")        
if SAMPLE_FRACTION < 1:
    ins = ins[ins["SK_ID_CURR"].isin(applicant_ids)].copy()
ins["PAY_RATIO"] = sdiv(getc(ins, "AMT_PAYMENT"), getc(ins, "AMT_INSTALMENT"))
ins["LATE"] = (getc(ins, "DAYS_ENTRY_PAYMENT") - getc(ins, "DAYS_INSTALMENT")).astype(
    "float32"
)
ins["LATE_POS"] = ins["LATE"].clip(lower=0)
ins["LATE_FLAG"] = (ins["LATE"] > 0).astype("float32")
ai = getc(ins, "AMT_INSTALMENT")
ap = getc(ins, "AMT_PAYMENT")
ins["SHORT"] = (ai - ap).clip(lower=0).astype("float32")
ins["UNDERPAY"] = ((ap < ai) & ap.notna() & ai.notna()).astype("float32")

in_g = do_agg(
    ins,
    {
        "IN_N": ("SK_ID_PREV", "size"),
        "IN_LOAN_N": ("SK_ID_PREV", "nunique"),
        "IN_PAY_RATIO_MEAN": ("PAY_RATIO", "mean"),
        "IN_PAY_RATIO_MIN": ("PAY_RATIO", "min"),
        "IN_SHORT_MEAN": ("SHORT", "mean"),
        "IN_SHORT_SUM": ("SHORT", "sum"),
        "IN_UNDERPAY_SHARE": ("UNDERPAY", "mean"),
        "IN_LATE_MEAN": ("LATE", "mean"),
        "IN_LATE_MAX": ("LATE", "max"),
        "IN_LATE_POS_MEAN": ("LATE_POS", "mean"),
        "IN_LATE_POS_MAX": ("LATE_POS", "max"),
        "IN_LATE_N": ("LATE_FLAG", "sum"),
        "IN_LATE_SHARE": ("LATE_FLAG", "mean"),
    },
    "SK_ID_CURR",
)
if "DAYS_INSTALMENT" in ins.columns:
    irec = ins[ins["DAYS_INSTALMENT"] >= -365]
else:
    irec = ins.iloc[0:0]
in_rec = do_agg(
    irec,
    {
        "IN_REC_N": ("SK_ID_PREV", "size"),
        "IN_REC_PAY_RATIO_MEAN": ("PAY_RATIO", "mean"),
        "IN_REC_LATE_MEAN": ("LATE", "mean"),
        "IN_REC_LATE_SHARE": ("LATE_FLAG", "mean"),
        "IN_REC_UNDERPAY_SHARE": ("UNDERPAY", "mean"),
    },
    "SK_ID_CURR",
)
del ins, irec
gc.collect()

cc = pd.read_parquet(LAKE / "credit_card_balance")          
if SAMPLE_FRACTION < 1:
    cc = cc[cc["SK_ID_CURR"].isin(applicant_ids)].copy()
bal = getc(cc, "AMT_BALANCE")
lim = getc(cc, "AMT_CREDIT_LIMIT_ACTUAL")
cc["UTIL"] = sdiv(bal, lim)
cc["IS_DPD"] = (getc(cc, "SK_DPD").fillna(0) > 0).astype("float32")
cc["IS_DPD_DEF"] = (getc(cc, "SK_DPD_DEF").fillna(0) > 0).astype("float32")
cc["OVERLIMIT"] = ((bal > lim) & bal.notna() & (lim > 0)).astype("float32")
cc["MIN_PAY_RATIO"] = sdiv(
    getc(cc, "AMT_PAYMENT_CURRENT"), getc(cc, "AMT_INST_MIN_REGULARITY")
)
cc["TOT_PAY_RATIO"] = sdiv(
    getc(cc, "AMT_PAYMENT_TOTAL_CURRENT"), getc(cc, "AMT_INST_MIN_REGULARITY")
)
cc["BAL_DRAW_RATIO"] = sdiv(bal, getc(cc, "AMT_DRAWINGS_CURRENT"))

cc_g = do_agg(
    cc,
    {
        "CC_N": ("SK_ID_PREV", "size"),
        "CC_LOAN_N": ("SK_ID_PREV", "nunique"),
        "CC_RECENT": ("MONTHS_BALANCE", "max"),
        "CC_EARLIEST": ("MONTHS_BALANCE", "min"),
        "CC_BAL_MEAN": ("AMT_BALANCE", "mean"),
        "CC_BAL_MAX": ("AMT_BALANCE", "max"),
        "CC_BAL_MIN": ("AMT_BALANCE", "min"),
        "CC_LIM_MEAN": ("AMT_CREDIT_LIMIT_ACTUAL", "mean"),
        "CC_LIM_MAX": ("AMT_CREDIT_LIMIT_ACTUAL", "max"),
        "CC_UTIL_MEAN": ("UTIL", "mean"),
        "CC_UTIL_MAX": ("UTIL", "max"),
        "CC_UTIL_STD": ("UTIL", "std"),
        "CC_DRAW_MEAN": ("AMT_DRAWINGS_CURRENT", "mean"),
        "CC_DRAW_MAX": ("AMT_DRAWINGS_CURRENT", "max"),
        "CC_DRAW_SUM": ("AMT_DRAWINGS_CURRENT", "sum"),
        "CC_ATM_DRAW_SUM": ("AMT_DRAWINGS_ATM_CURRENT", "sum"),
        "CC_PAY_MEAN": ("AMT_PAYMENT_CURRENT", "mean"),
        "CC_TOTPAY_MEAN": ("AMT_PAYMENT_TOTAL_CURRENT", "mean"),
        "CC_TOTPAY_SUM": ("AMT_PAYMENT_TOTAL_CURRENT", "sum"),
        "CC_MINPAY_MEAN": ("AMT_INST_MIN_REGULARITY", "mean"),
        "CC_MINPAYRATIO_MEAN": ("MIN_PAY_RATIO", "mean"),
        "CC_TOTPAYRATIO_MEAN": ("TOT_PAY_RATIO", "mean"),
        "CC_BALDRAWRATIO_MEAN": ("BAL_DRAW_RATIO", "mean"),
        "CC_RECIV_MEAN": ("AMT_TOTAL_RECEIVABLE", "mean"),
        "CC_RECIV_MAX": ("AMT_TOTAL_RECEIVABLE", "max"),
        "CC_CNTDRAW_MEAN": ("CNT_DRAWINGS_CURRENT", "mean"),
        "CC_CNTINST_MEAN": ("CNT_INSTALMENT_MATURE_CUM", "mean"),
        "CC_CNTINST_MAX": ("CNT_INSTALMENT_MATURE_CUM", "max"),
        "CC_OVERLIMIT_SHARE": ("OVERLIMIT", "mean"),
        "CC_DPD_MEAN": ("SK_DPD", "mean"),
        "CC_DPD_MAX": ("SK_DPD", "max"),
        "CC_DPD_SHARE": ("IS_DPD", "mean"),
        "CC_DPDDEF_SHARE": ("IS_DPD_DEF", "mean"),
    },
    "SK_ID_CURR",
)
crec = cc[cc["MONTHS_BALANCE"] >= -12]
cc_rec = do_agg(
    crec,
    {
        "CC_REC_N": ("SK_ID_PREV", "size"),
        "CC_REC_BAL_MEAN": ("AMT_BALANCE", "mean"),
        "CC_REC_UTIL_MEAN": ("UTIL", "mean"),
        "CC_REC_DPD_MEAN": ("SK_DPD", "mean"),
        "CC_REC_DPD_SHARE": ("IS_DPD", "mean"),
        "CC_REC_DRAW_SUM": ("AMT_DRAWINGS_CURRENT", "sum"),
        "CC_REC_TOTPAY_SUM": ("AMT_PAYMENT_TOTAL_CURRENT", "sum"),
    },
    "SK_ID_CURR",
)
del cc, crec
gc.collect()

for g in (
    bu_g,
    bu_act,
    bu_type,
    pr_g,
    pr_type,
    pc_g,
    pc_rec,
    in_g,
    in_rec,
    cc_g,
    cc_rec,
):
    if g is not None and len(g) > 0:
        app = app.merge(g, on="SK_ID_CURR", how="left")
gc.collect()

app["X_BU_ANNUITY_INCOME"] = sdiv(getc(app, "BU_ANNUITY_SUM"), inc)
app["X_BU_DEBT_INCOME"] = sdiv(getc(app, "BU_SUM_DEBT"), inc)
app["X_BU_CREDIT_INCOME"] = sdiv(getc(app, "BU_SUM_CREDIT"), inc)
app["X_BU_ACT_DEBT_INCOME"] = sdiv(getc(app, "BU_ACT_DEBT"), inc)
app["X_BU_DEBT_CREDIT"] = sdiv(getc(app, "BU_SUM_DEBT"), getc(app, "BU_SUM_CREDIT"))
app["X_PR_CREDIT_INCOME"] = sdiv(getc(app, "PR_CREDIT_SUM"), inc)
app["X_PR_ANNUITY_INCOME"] = sdiv(getc(app, "PR_ANNUITY_SUM"), inc)
app["X_TOT_ANNUITY_INCOME"] = sdiv(
    getc(app, "BU_ANNUITY_SUM").fillna(0.0) + ann.fillna(0.0), inc
)
app["X_BU_ANNUITY_APP"] = sdiv(getc(app, "BU_ANNUITY_SUM"), ann)
app["X_IN_PER_LOAN"] = sdiv(getc(app, "IN_N"), getc(app, "IN_LOAN_N"))
app["X_INS_PER_PREV"] = sdiv(getc(app, "IN_N"), getc(app, "PR_N"))
app["X_PC_PER_PREV"] = sdiv(getc(app, "PC_N"), getc(app, "PR_N"))
app["X_CC_PER_PREV"] = sdiv(getc(app, "CC_N"), getc(app, "PR_N"))

y = app["TARGET"].values
X = app.drop(columns=["TARGET", "SK_ID_CURR"])
cat_name_set = set()
for c in X.columns:
    d = X[c].dtype
    if d == object or str(d) == "category" or pd.api.types.is_string_dtype(d):
        cat_name_set.add(c)
        X[c] = X[c].astype("category").cat.codes
X = X.replace([np.inf, -np.inf], np.nan).astype("float32")
del app
gc.collect()

names, seen = [], {}
for c in X.columns:
    n = re.sub(r"[^0-9a-zA-Z_]+", "_", str(c))
    if not re.match(r"^[A-Za-z_]", n):
        n = "F_" + n
    if n in seen:
        seen[n] += 1
        n = f"{n}_{seen[n]}"
    else:
        seen[n] = 0
    names.append(n)
X.columns = names
if X.columns.duplicated().any():
    X = X.loc[:, ~X.columns.duplicated()]

cat_pos = [i for i, c in enumerate(X.columns) if c in cat_name_set]
cat_pos_set = set(cat_pos)
num_pos = [i for i in range(X.shape[1]) if i not in cat_pos_set]

xparams = dict(
    n_estimators=500,
    learning_rate=0.05,
    max_depth=6,
    min_child_weight=10,
    subsample=0.8,
    colsample_bytree=0.5,
    reg_lambda=2.0,
    reg_alpha=0.1,
    tree_method="hist",
    objective="binary:logistic",
    nthread=1,
    random_state=42,
    verbosity=0,
)

lparams = dict(
    n_estimators=1500,
    learning_rate=0.03,
    num_leaves=40,
    min_child_samples=60,
    subsample=0.8,
    subsample_freq=1,
    colsample_bytree=0.5,
    reg_lambda=2.0,
    random_state=42,
    n_jobs=1,
    verbose=-1,
)

cparams = dict(
    iterations=900,
    learning_rate=0.06,
    depth=6,
    l2_leaf_reg=3.0,
    loss_function="Logloss",
    random_seed=42,
    thread_count=1,
    verbose=0,
    allow_writing_files=False,
)

hparams = dict(
    learning_rate=0.08,
    max_iter=300,
    max_leaf_nodes=31,
    min_samples_leaf=40,
    l2_regularization=1.0,
    early_stopping=False,
    random_state=42,
)


def make_linear():
    steps = []
    if num_pos:
        steps.append(
            (
                "num",
                Pipeline(
                    [
                        ("imp", SimpleImputer(strategy="median")),
                        (
                            "qt",
                            QuantileTransformer(
                                n_quantiles=1000,
                                output_distribution="normal",
                                random_state=42,
                            ),
                        ),
                    ]
                ),
                num_pos,
            )
        )
    if cat_pos:
        steps.append(("cat", OneHotEncoder(handle_unknown="ignore"), cat_pos))
    pre = ColumnTransformer(steps)
    return Pipeline(
        [
            ("pre", pre),
            (
                "clf",
                CalibratedClassifierCV(
                    LinearSVC(
                        C=0.1,
                        class_weight="balanced",
                        dual=False,
                        max_iter=5000,
                        random_state=42,
                    ),
                    method="sigmoid",
                    cv=3,
                ),
            ),
        ]
    )


skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
oof_x = np.zeros(len(y))
oof_l = np.zeros(len(y))
oof_c = np.zeros(len(y))
oof_h = np.zeros(len(y))
oof_s = np.zeros(len(y))

for fold, (tr, va) in enumerate(skf.split(X, y)):
    Xtr, Xva, ytr = X.iloc[tr], X.iloc[va], y[tr]

    mx = xgb.XGBClassifier(**xparams)
    mx.fit(Xtr, ytr)
    px = mx.predict_proba(Xva)[:, 1]

    ml = lgb.LGBMClassifier(**lparams)
    ml.fit(Xtr, ytr)
    pl = ml.predict_proba(Xva)[:, 1]

    mc = CatBoostClassifier(**cparams)
    mc.fit(Xtr, ytr)
    pc = mc.predict_proba(Xva)[:, 1]

    mh = HistGradientBoostingClassifier(**hparams)
    mh.fit(Xtr, ytr)
    ph = mh.predict_proba(Xva)[:, 1]

    msv = make_linear()
    msv.fit(Xtr, ytr)
    ps = msv.predict_proba(Xva)[:, 1]

    oof_x[va] = px
    oof_l[va] = pl
    oof_c[va] = pc
    oof_h[va] = ph
    oof_s[va] = ps
    print(
        "fold %d auc xgb %.6f lgb %.6f cat %.6f hgb %.6f lin %.6f"
        % (
            fold,
            roc_auc_score(y[va], px),
            roc_auc_score(y[va], pl),
            roc_auc_score(y[va], pc),
            roc_auc_score(y[va], ph),
            roc_auc_score(y[va], ps),
        )
    )

    del mx, ml, mc, mh, msv, Xtr, Xva
    gc.collect()


ens3 = (rankdata(oof_x) + rankdata(oof_l) + rankdata(oof_c)) / 3.0

ens = (
    rankdata(oof_x)
    + rankdata(oof_l)
    + rankdata(oof_c)
    + rankdata(oof_h)
    + rankdata(oof_s)
) / 5.0
auc = roc_auc_score(y, ens)
print(f"Final Validation Score: {auc:.6f}")
