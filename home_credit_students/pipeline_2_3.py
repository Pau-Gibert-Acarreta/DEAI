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


def last_time(df, key, tcol, mask, out):
    """Most recent tcol value among rows where mask is True, per key."""
    if tcol not in df.columns or key not in df.columns:
        return None
    m = np.asarray(mask, dtype=bool)
    if not m.any():
        return None
    sub = df.loc[m]
    g = sub.groupby(key)[tcol].max().rename(out).reset_index()
    return g


def slope_frame(df, key, mcol, vcols, prefix):
    """OLS slope of each value column against mcol, computed per key."""
    frames = []
    m = df[mcol].astype("float64")
    mm = m.fillna(0.0)
    for v in vcols:
        if v not in df.columns:
            continue
        s = df[v].astype("float64")
        ok = (s.notna() & m.notna()).astype("float64")
        vv = s.fillna(0.0)
        tmp = pd.DataFrame(
            {
                key: df[key].values,
                "_ok": ok.values,
                "_m": (mm * ok).values,
                "_v": vv.values,
                "_mv": (mm * vv).values,
                "_m2": ((mm * mm) * ok).values,
            }
        )
        g = tmp.groupby(key).agg(
            _n=("_ok", "sum"),
            _sm=("_m", "sum"),
            _sv=("_v", "sum"),
            _smv=("_mv", "sum"),
            _sm2=("_m2", "sum"),
        )
        den = g["_n"] * g["_sm2"] - g["_sm"] * g["_sm"]
        num = g["_n"] * g["_smv"] - g["_sm"] * g["_sv"]
        den = den.where(den.abs() > 1e-9)
        slope = (num / den).where(g["_n"] > 1)
        frames.append(
            pd.DataFrame({key: g.index, prefix + v: slope.astype("float32").values})
        )
    if not frames:
        return None
    res = frames[0]
    for f in frames[1:]:
        res = res.merge(f, on=key, how="outer")
    return res


def latest_by(df, key, tcol):
    """One row per key: the record with the maximum tcol (most recent)."""
    if tcol not in df.columns or key not in df.columns:
        return None
    idx = df.groupby(key)[tcol].idxmax()
    idx = idx.dropna()
    if not len(idx):
        return None
    return df.loc[idx.astype(np.int64)]


def rec_weighted(df, key, tcol, specs, decay=0.9):
    """Exponentially recency-weighted means per key (tcol: more negative = older)."""
    if tcol not in df.columns or key not in df.columns:
        return None
    m_ago = (-df[tcol].astype("float64")).clip(lower=0.0)
    w = np.power(decay, m_ago)
    frames = []
    for out, col in specs:
        if col not in df.columns:
            continue
        v = df[col].astype("float64")
        ok = v.notna()
        ww = w.where(ok, 0.0)
        tmp = pd.DataFrame(
            {
                key: df[key].values,
                "_wv": (ww * v.fillna(0.0)).values,
                "_w": ww.values,
            }
        )
        g = tmp.groupby(key).agg(_swv=("_wv", "sum"), _sw=("_w", "sum"))
        val = (g["_swv"] / g["_sw"].where(g["_sw"] > 1e-12)).astype("float32")
        frames.append(pd.DataFrame({key: g.index.values, out: val.values}))
    if not frames:
        return None
    res = frames[0]
    for f in frames[1:]:
        res = res.merge(f, on=key, how="outer")
    return res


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
    app["EMP_ANOM"] = (app["DAYS_EMPLOYED"] == 365243).astype("float32")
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
app["R_ID_AGE"] = sdiv(getc(app, "DAYS_ID_PUBLISH"), birth)
app["R_REG_AGE"] = sdiv(getc(app, "DAYS_REGISTRATION"), birth)
app["R_PHONE_AGE"] = sdiv(getc(app, "DAYS_LAST_PHONE_CHANGE"), birth)
app["R_CAR_AGE"] = sdiv(getc(app, "OWN_CAR_AGE"), -birth / 365.25)
app["REGION_DIFF"] = (
    getc(app, "REGION_RATING_CLIENT_W_CITY") - getc(app, "REGION_RATING_CLIENT")
).astype("float32")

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
    EM = E.mean(axis=1)
    app["I_EXT_CREDINC"] = (EM * getc(app, "R_CREDIT_INCOME")).astype("float32")
    app["I_EXT_ANNINC"] = (EM * getc(app, "R_ANNUITY_INCOME")).astype("float32")
    app["I_EXT_FAM"] = (EM * fam).astype("float32")
    app["I_EXT_EMP"] = (EM * getc(app, "R_EMP_BIRTH")).astype("float32")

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
bb_r = bb[bb["MONTHS_BALANCE"] >= -12]
bb_rg = (
    bb_r.groupby("SK_ID_BUREAU")
    .agg(
        BBR_MONTHS=("MONTHS_BALANCE", "size"),
        BBR_MAX_DPD=("DPD", "max"),
        BBR_LATE_SHARE=("IS_LATE", "mean"),
        BBR_S5=("IS_5", "sum"),
    )
    .reset_index()
)
del bb, bb_r
gc.collect()

bureau = (
    bureau_raw
    .merge(bb_g, on="SK_ID_BUREAU", how="left")
    .merge(bb_rg, on="SK_ID_BUREAU", how="left")
)
del bb_g, bb_rg, bureau_raw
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
bureau["NEW1Y"] = (getc(bureau, "DAYS_CREDIT") >= -365).astype("float32")
bureau["NEW2Y"] = (getc(bureau, "DAYS_CREDIT") >= -730).astype("float32")
bureau["ENDPAST"] = (
    (getc(bureau, "DAYS_CREDIT_ENDDATE") < 0) & (bureau["IS_ACTIVE"] == 1.0)
).astype("float32")
_en = getc(bureau, "DAYS_CREDIT_ENDDATE")
bureau["END90"] = ((_en >= 0) & (_en <= 90)).astype("float32")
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
        "BU_UPDATE_MIN": ("DAYS_CREDIT_UPDATE", "min"),
        "BU_PROLONG_N": ("CNT_CREDIT_PROLONG", "sum"),
        "BU_ANNUITY_SUM": ("AMT_ANNUITY", "sum"),
        "BU_ANNUITY_MEAN": ("AMT_ANNUITY", "mean"),
        "BU_ANNUITY_CREDIT_MEAN": ("ANNUITY_CREDIT", "mean"),
        "BU_CONSUMER_N": ("IS_CONSUMER", "sum"),
        "BU_CCTYPE_N": ("IS_CCTYPE", "sum"),
        "BU_NEW1Y_N": ("NEW1Y", "sum"),
        "BU_NEW2Y_N": ("NEW2Y", "sum"),
        "BU_ENDPAST_N": ("ENDPAST", "sum"),
        "BU_END90_N": ("END90", "sum"),
        "BU_BB_MAX_DPD": ("BB_MAX_DPD", "max"),
        "BU_BB_MEAN_DPD": ("BB_MEAN_DPD", "mean"),
        "BU_BB_LATE_SHARE": ("BB_LATE_SHARE", "mean"),
        "BU_BB_S5_SUM": ("BB_S5", "sum"),
        "BU_BB_MONTHS_MEAN": ("BB_MONTHS", "mean"),
        "BU_BB_MONTHS_MAX": ("BB_MONTHS", "max"),
        "BU_BB_RECENT_MAX": ("BB_RECENT", "max"),
        "BU_BBR_MAX_DPD": ("BBR_MAX_DPD", "max"),
        "BU_BBR_LATE_SHARE": ("BBR_LATE_SHARE", "mean"),
        "BU_BBR_LATE_MAX": ("BBR_LATE_SHARE", "max"),
        "BU_BBR_S5": ("BBR_S5", "sum"),
        "BU_BBR_MONTHS_MEAN": ("BBR_MONTHS", "mean"),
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
bu_st = cat_counts(bureau, "SK_ID_CURR", "CREDIT_ACTIVE", "BU_ST", k=4)
bu_lastov = last_time(
    bureau, "SK_ID_CURR", "DAYS_CREDIT", bureau["HAS_OVERDUE"] == 1.0, "BU_LASTOV_DAY"
)
bu_last = latest_by(bureau, "SK_ID_CURR", "DAYS_CREDIT")
bu_lastg = (
    do_agg(
        bu_last,
        {
            "BUL_CREDIT": ("AMT_CREDIT_SUM", "mean"),
            "BUL_DEBT": ("AMT_CREDIT_SUM_DEBT", "mean"),
            "BUL_DEBT_CREDIT": ("DEBT_CREDIT", "mean"),
            "BUL_DAY_OVERDUE": ("CREDIT_DAY_OVERDUE", "mean"),
            "BUL_ACTIVE": ("IS_ACTIVE", "mean"),
            "BUL_ENDDATE": ("DAYS_CREDIT_ENDDATE", "mean"),
            "BUL_BB_MAX_DPD": ("BB_MAX_DPD", "max"),
            "BUL_BB_LATE_SHARE": ("BB_LATE_SHARE", "mean"),
        },
        "SK_ID_CURR",
    )
    if bu_last is not None
    else None
)
del bureau, act, bu_last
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
dd = getc(prev, "DAYS_DECISION")
if "DAYS_DECISION" in prev.columns:
    prev["APP1Y"] = (dd >= -365).astype("float32")
    prev["REF1Y"] = ((prev["REFUSED"] == 1.0) & (dd >= -365)).astype("float32")
else:
    prev["APP1Y"] = np.nan
    prev["REF1Y"] = np.nan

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
        "PR_APP1Y_N": ("APP1Y", "sum"),
        "PR_REF1Y_N": ("REF1Y", "sum"),
    },
    "SK_ID_CURR",
)
pr_type = cat_counts(prev, "SK_ID_CURR", "NAME_CONTRACT_TYPE", "PR_TYPE", k=4)
pr_rej = cat_counts(prev, "SK_ID_CURR", "CODE_REJECT_REASON", "PR_REJ", k=5)
pr_cli = cat_counts(prev, "SK_ID_CURR", "NAME_CLIENT_TYPE", "PR_CLI", k=4)
pr_port = cat_counts(prev, "SK_ID_CURR", "NAME_PORTFOLIO", "PR_PORT", k=4)
pr_chan = cat_counts(prev, "SK_ID_CURR", "CHANNEL_TYPE", "PR_CHAN", k=4)
pr_goods = cat_counts(prev, "SK_ID_CURR", "NAME_GOODS_CATEGORY", "PR_GOODS", k=5)
pr_last = latest_by(prev, "SK_ID_CURR", "DAYS_DECISION")
pr_lastg = (
    do_agg(
        pr_last,
        {
            "PRL_CREDIT": ("AMT_CREDIT", "mean"),
            "PRL_ANNUITY": ("AMT_ANNUITY", "mean"),
            "PRL_APPROVED": ("APPROVED", "mean"),
            "PRL_REFUSED": ("REFUSED", "mean"),
            "PRL_DAYS_DECISION": ("DAYS_DECISION", "mean"),
            "PRL_HIGH_YIELD": ("HIGH_YIELD", "mean"),
        },
        "SK_ID_CURR",
    )
    if pr_last is not None
    else None
)
del prev, pr_last
gc.collect()

pos = pd.read_parquet(LAKE / "POS_CASH_balance")             
if SAMPLE_FRACTION < 1:
    pos = pos[pos["SK_ID_CURR"].isin(applicant_ids)].copy()
pos["IS_DPD"] = (getc(pos, "SK_DPD").fillna(0) > 0).astype("float32")
pos["IS_DPD_DEF"] = (getc(pos, "SK_DPD_DEF").fillna(0) > 0).astype("float32")
pos["IS_DPD30"] = (getc(pos, "SK_DPD") > 30).astype("float32")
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
        "PC_DPD30_SHARE": ("IS_DPD30", "mean"),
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
p6 = pos[pos["MONTHS_BALANCE"] >= -6]
pc_rec6 = do_agg(
    p6,
    {
        "PC6_N": ("SK_ID_PREV", "size"),
        "PC6_DPD_MEAN": ("SK_DPD", "mean"),
        "PC6_DPDDEF_MEAN": ("SK_DPD_DEF", "mean"),
        "PC6_REMAIN_MEAN": ("CNT_INSTALMENT_FUTURE", "mean"),
    },
    "SK_ID_CURR",
)
pos_slope = slope_frame(
    pos,
    "SK_ID_CURR",
    "MONTHS_BALANCE",
    ["CNT_INSTALMENT_FUTURE", "SK_DPD", "SK_DPD_DEF"],
    "SL_PC_",
)
pos_last = latest_by(pos, "SK_ID_PREV", "MONTHS_BALANCE")
pc_last = (
    do_agg(
        pos_last,
        {
            "PCL_LOAN_N": ("SK_ID_PREV", "size"),
            "PCL_REMAIN_MEAN": ("CNT_INSTALMENT_FUTURE", "mean"),
            "PCL_REMAIN_SUM": ("CNT_INSTALMENT_FUTURE", "sum"),
            "PCL_DPD_MAX": ("SK_DPD", "max"),
            "PCL_DPDDEF_MEAN": ("SK_DPD_DEF", "mean"),
            "PCL_ACTIVE_SHARE": ("IS_ACTIVE_ST", "mean"),
            "PCL_STALE_MIN": ("MONTHS_BALANCE", "min"),
        },
        "SK_ID_CURR",
    )
    if pos_last is not None
    else None
)
pc_tdone = None
if pos_last is not None and "CNT_INSTALMENT" in pos.columns:
    t0 = pos.groupby("SK_ID_PREV")["CNT_INSTALMENT"].max().rename("T0").reset_index()
    tl = pos_last[["SK_ID_PREV", "SK_ID_CURR", "CNT_INSTALMENT_FUTURE"]].rename(
        columns={"CNT_INSTALMENT_FUTURE": "TF"}
    )
    tf = t0.merge(tl, on="SK_ID_PREV", how="inner")
    tf["TDONE"] = 1.0 - sdiv(tf["TF"], tf["T0"])
    tf["REM"] = (tf["T0"].astype("float64") - tf["TF"].astype("float64")).clip(
        lower=0.0
    )
    pc_tdone = do_agg(
        tf,
        {
            "PCL_TDONE_MEAN": ("TDONE", "mean"),
            "PCL_TDONE_MIN": ("TDONE", "min"),
            "PCL_REMSUM": ("REM", "sum"),
            "PCL_T0SUM": ("T0", "sum"),
        },
        "SK_ID_CURR",
    )
pos_w = rec_weighted(
    pos,
    "SK_ID_CURR",
    "MONTHS_BALANCE",
    [("W_PC_REMAIN", "CNT_INSTALMENT_FUTURE"), ("W_PC_DPDDEF", "SK_DPD_DEF")],
    0.9,
)
pos_st = cat_counts(pos, "SK_ID_CURR", "NAME_CONTRACT_STATUS", "PC_ST", k=6)
pos_lastdpd = last_time(
    pos, "SK_ID_CURR", "MONTHS_BALANCE", pos["IS_DPD"] == 1.0, "PC_LASTDPD_M"
)
pos_lastdpdd = last_time(
    pos, "SK_ID_CURR", "MONTHS_BALANCE", pos["IS_DPD_DEF"] == 1.0, "PC_LASTDPDDEF_M"
)
del pos, prec, p6, pos_last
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
ins["LATE30"] = (ins["LATE_POS"] > 30).astype("float32")
ins["LATE90"] = (ins["LATE_POS"] > 90).astype("float32")
ai = getc(ins, "AMT_INSTALMENT")
ap = getc(ins, "AMT_PAYMENT")
ins["SHORT"] = (ai - ap).clip(lower=0).astype("float32")
ins["UNDERPAY"] = ((ap < ai) & ap.notna() & ai.notna()).astype("float32")
if "AMT_PAYMENT" in ins.columns:
    ins["MISSPAY"] = ins["AMT_PAYMENT"].isna().astype("float32")

in_g = do_agg(
    ins,
    {
        "IN_N": ("SK_ID_PREV", "size"),
        "IN_LOAN_N": ("SK_ID_PREV", "nunique"),
        "IN_PAY_RATIO_MEAN": ("PAY_RATIO", "mean"),
        "IN_PAY_RATIO_MIN": ("PAY_RATIO", "min"),
        "IN_PAY_RATIO_STD": ("PAY_RATIO", "std"),
        "IN_SHORT_MEAN": ("SHORT", "mean"),
        "IN_SHORT_SUM": ("SHORT", "sum"),
        "IN_UNDERPAY_SHARE": ("UNDERPAY", "mean"),
        "IN_MISS_N": ("MISSPAY", "sum"),
        "IN_LAST_PAY_DAY": ("DAYS_ENTRY_PAYMENT", "max"),
        "IN_LATE_MEAN": ("LATE", "mean"),
        "IN_LATE_MAX": ("LATE", "max"),
        "IN_LATE_POS_MEAN": ("LATE_POS", "mean"),
        "IN_LATE_POS_MAX": ("LATE_POS", "max"),
        "IN_LATE_N": ("LATE_FLAG", "sum"),
        "IN_LATE_SHARE": ("LATE_FLAG", "mean"),
        "IN_LATE30_N": ("LATE30", "sum"),
        "IN_LATE90_N": ("LATE90", "sum"),
        "IN_PAY_SUM": ("AMT_PAYMENT", "sum"),
        "IN_INST_SUM": ("AMT_INSTALMENT", "sum"),
    },
    "SK_ID_CURR",
)
if "DAYS_INSTALMENT" in ins.columns:
    irec = ins[ins["DAYS_INSTALMENT"] >= -365]
    i180 = ins[ins["DAYS_INSTALMENT"] >= -180]
    ins = ins.assign(_TMIN=ins["DAYS_INSTALMENT"].astype("float64") / 30.0)
else:
    irec = ins.iloc[0:0]
    i180 = ins.iloc[0:0]
in_rec = do_agg(
    irec,
    {
        "IN_REC_N": ("SK_ID_PREV", "size"),
        "IN_REC_PAY_RATIO_MEAN": ("PAY_RATIO", "mean"),
        "IN_REC_LATE_MEAN": ("LATE", "mean"),
        "IN_REC_LATE_SHARE": ("LATE_FLAG", "mean"),
        "IN_REC_UNDERPAY_SHARE": ("UNDERPAY", "mean"),
        "IN_REC_PAY_SUM": ("AMT_PAYMENT", "sum"),
        "IN_REC_INST_SUM": ("AMT_INSTALMENT", "sum"),
    },
    "SK_ID_CURR",
)
in_rec180 = do_agg(
    i180,
    {
        "IN180_N": ("SK_ID_PREV", "size"),
        "IN180_PAY_RATIO_MEAN": ("PAY_RATIO", "mean"),
        "IN180_LATE_SHARE": ("LATE_FLAG", "mean"),
        "IN180_UNDERPAY_SHARE": ("UNDERPAY", "mean"),
        "IN180_PAY_SUM": ("AMT_PAYMENT", "sum"),
        "IN180_INST_SUM": ("AMT_INSTALMENT", "sum"),
    },
    "SK_ID_CURR",
)
in_fut = None
if "DAYS_INSTALMENT" in ins.columns:
    ifut = ins[ins["DAYS_INSTALMENT"] >= 0]
    in_fut = do_agg(
        ifut,
        {
            "FUT_INS_N": ("SK_ID_PREV", "size"),
            "FUT_INS_AMT": ("AMT_INSTALMENT", "sum"),
            "FUT_INS_AMT_MEAN": ("AMT_INSTALMENT", "mean"),
            "FUT_HORIZON": ("DAYS_INSTALMENT", "max"),
            "FUT_HORIZON_MEAN": ("DAYS_INSTALMENT", "mean"),
        },
        "SK_ID_CURR",
    )
    del ifut
ins_slope = slope_frame(
    ins,
    "SK_ID_CURR",
    "DAYS_INSTALMENT",
    ["PAY_RATIO", "LATE"],
    "SL_IN_",
)
ins_last = latest_by(ins, "SK_ID_PREV", "DAYS_INSTALMENT")
in_last = (
    do_agg(
        ins_last,
        {
            "INL_PAY_RATIO_MEAN": ("PAY_RATIO", "mean"),
            "INL_PAY_RATIO_MIN": ("PAY_RATIO", "min"),
            "INL_LATE_MEAN": ("LATE", "mean"),
            "INL_LATE_MAX": ("LATE", "max"),
            "INL_LAST_INST_DAY": ("DAYS_INSTALMENT", "max"),
        },
        "SK_ID_CURR",
    )
    if ins_last is not None
    else None
)
in_w = rec_weighted(
    ins,
    "SK_ID_CURR",
    "_TMIN",
    [("W_IN_PAYRATIO", "PAY_RATIO")],
    0.95,
)
in_lastlate = last_time(
    ins, "SK_ID_CURR", "DAYS_INSTALMENT", ins["LATE_FLAG"] == 1.0, "IN_LASTLATE_DAY"
)
del ins, irec, i180, ins_last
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
        "CC_PAY_SUM": ("AMT_PAYMENT_CURRENT", "sum"),
        "CC_MINPAY_SUM": ("AMT_INST_MIN_REGULARITY", "sum"),
        "CC_BAL_SUM_ALL": ("AMT_BALANCE", "sum"),
        "CC_LIM_SUM_ALL": ("AMT_CREDIT_LIMIT_ACTUAL", "sum"),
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
        "CC_REC_MINPAY_SUM": ("AMT_INST_MIN_REGULARITY", "sum"),
        "CC_REC_BAL_SUM": ("AMT_BALANCE", "sum"),
        "CC_REC_LIM_SUM": ("AMT_CREDIT_LIMIT_ACTUAL", "sum"),
    },
    "SK_ID_CURR",
)
c6 = cc[cc["MONTHS_BALANCE"] >= -6]
cc_rec6 = do_agg(
    c6,
    {
        "CC6_N": ("SK_ID_PREV", "size"),
        "CC6_BAL_MEAN": ("AMT_BALANCE", "mean"),
        "CC6_UTIL_MEAN": ("UTIL", "mean"),
        "CC6_DRAW_SUM": ("AMT_DRAWINGS_CURRENT", "sum"),
        "CC6_TOTPAY_SUM": ("AMT_PAYMENT_TOTAL_CURRENT", "sum"),
    },
    "SK_ID_CURR",
)
cc_slope = slope_frame(
    cc,
    "SK_ID_CURR",
    "MONTHS_BALANCE",
    ["AMT_BALANCE", "UTIL", "AMT_TOTAL_RECEIVABLE"],
    "SL_CC_",
)
cc_last = latest_by(cc, "SK_ID_PREV", "MONTHS_BALANCE")
cc_lastg = (
    do_agg(
        cc_last,
        {
            "CCL_LOAN_N": ("SK_ID_PREV", "size"),
            "CCL_BAL_SUM": ("AMT_BALANCE", "sum"),
            "CCL_UTIL_MEAN": ("UTIL", "mean"),
            "CCL_UTIL_MAX": ("UTIL", "max"),
            "CCL_RECIV_MEAN": ("AMT_TOTAL_RECEIVABLE", "mean"),
            "CCL_LIM_SUM": ("AMT_CREDIT_LIMIT_ACTUAL", "sum"),
            "CCL_DPD_MEAN": ("SK_DPD", "mean"),
            "CCL_STALE_MIN": ("MONTHS_BALANCE", "min"),
        },
        "SK_ID_CURR",
    )
    if cc_last is not None
    else None
)
cc_w = rec_weighted(
    cc,
    "SK_ID_CURR",
    "MONTHS_BALANCE",
    [("W_CC_UTIL", "UTIL"), ("W_CC_BAL", "AMT_BALANCE")],
    0.9,
)
cc_st = cat_counts(cc, "SK_ID_CURR", "NAME_CONTRACT_STATUS", "CC_ST", k=6)
cc_lastdpd = last_time(
    cc, "SK_ID_CURR", "MONTHS_BALANCE", cc["IS_DPD"] == 1.0, "CC_LASTDPD_M"
)
cc_lastdpdd = last_time(
    cc, "SK_ID_CURR", "MONTHS_BALANCE", cc["IS_DPD_DEF"] == 1.0, "CC_LASTDPDDEF_M"
)
del cc, crec, c6, cc_last
gc.collect()

for g in (
    bu_g,
    bu_act,
    bu_type,
    bu_st,
    bu_lastg,
    bu_lastov,
    pr_g,
    pr_type,
    pr_lastg,
    pr_rej,
    pr_cli,
    pr_port,
    pr_chan,
    pr_goods,
    pc_g,
    pc_rec,
    pc_rec6,
    pos_slope,
    pc_last,
    pc_tdone,
    pos_w,
    pos_st,
    pos_lastdpd,
    pos_lastdpdd,
    in_g,
    in_rec,
    in_rec180,
    in_fut,
    ins_slope,
    in_last,
    in_w,
    in_lastlate,
    cc_g,
    cc_rec,
    cc_rec6,
    cc_slope,
    cc_lastg,
    cc_w,
    cc_st,
    cc_lastdpd,
    cc_lastdpdd,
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
app["X_CC_DRAW_PAY"] = sdiv(getc(app, "CC_DRAW_SUM"), getc(app, "CC_TOTPAY_SUM"))
app["X_CC_REC_TOT"] = sdiv(getc(app, "CC_REC_BAL_MEAN"), getc(app, "CC_BAL_MEAN"))
app["X_PR_CREDITMAX_INC"] = sdiv(getc(app, "PR_CREDIT_MAX"), inc)
app["X_BU_NEW1Y_SHARE"] = sdiv(getc(app, "BU_NEW1Y_N"), getc(app, "BU_N"))
app["X_BU_ANN_DEBT"] = sdiv(getc(app, "BU_ANNUITY_SUM"), getc(app, "BU_SUM_DEBT"))
app["X_LAST_DEBT_INC"] = sdiv(
    getc(app, "BUL_DEBT").fillna(0.0) + getc(app, "CCL_BAL_SUM").fillna(0.0), inc
)
app["X_LAST_ANN_INC"] = sdiv(
    getc(app, "PRL_ANNUITY").fillna(0.0) + ann.fillna(0.0), inc
)
app["X_PRL_CREDIT_INC"] = sdiv(getc(app, "PRL_CREDIT"), inc)
app["X_BU_SPAN_Y"] = (
    (getc(app, "BU_DAYS_CREDIT_MAX") - getc(app, "BU_DAYS_CREDIT_MIN")) / 365.25
).astype("float32")
app["X_BU_INTENSITY"] = sdiv(getc(app, "BU_N"), app["X_BU_SPAN_Y"])
app["X_PR_SPAN_Y"] = (
    (getc(app, "PR_DAYS_DECISION_MAX") - getc(app, "PR_DAYS_DECISION_MIN")) / 365.25
).astype("float32")
app["X_PR_INTENSITY"] = sdiv(getc(app, "PR_N"), app["X_PR_SPAN_Y"])
app["X_POS_SPAN_M"] = (getc(app, "PC_RECENT") - getc(app, "PC_EARLIEST")).astype(
    "float32"
)
app["X_POS_INTENSITY"] = sdiv(getc(app, "PC_N"), app["X_POS_SPAN_M"])
app["X_CC_SPAN_M"] = (getc(app, "CC_RECENT") - getc(app, "CC_EARLIEST")).astype(
    "float32"
)
app["X_CC_INTENSITY"] = sdiv(getc(app, "CC_N"), app["X_CC_SPAN_M"])
app["X_BU_ACT_DEBT_CREDIT"] = sdiv(getc(app, "BU_ACT_DEBT"), getc(app, "BU_ACT_CREDIT"))
app["X_BU_CREDIT_APPCREDIT"] = sdiv(getc(app, "BU_SUM_CREDIT"), cre)
app["X_PR_ANNUITY_APP"] = sdiv(getc(app, "PR_ANNUITY_SUM"), ann)
if "EXT_MEAN" in app.columns:
    EM = getc(app, "EXT_MEAN")
    app["X_EXT_BUDEBT_INC"] = (EM * getc(app, "X_BU_DEBT_INCOME")).astype("float32")
    app["X_EXT_TOTANN_INC"] = (EM * getc(app, "X_TOT_ANNUITY_INCOME")).astype("float32")

app["X_IN_POOL_PAY"] = sdiv(getc(app, "IN_PAY_SUM"), getc(app, "IN_INST_SUM"))
app["X_IN_REC_POOL_PAY"] = sdiv(
    getc(app, "IN_REC_PAY_SUM"), getc(app, "IN_REC_INST_SUM")
)
app["X_IN180_POOL_PAY"] = sdiv(getc(app, "IN180_PAY_SUM"), getc(app, "IN180_INST_SUM"))
app["X_CC_POOL_PAY"] = sdiv(getc(app, "CC_PAY_SUM"), getc(app, "CC_MINPAY_SUM"))
app["X_CC_REC_POOL_PAY"] = sdiv(
    getc(app, "CC_REC_TOTPAY_SUM"), getc(app, "CC_REC_MINPAY_SUM")
)
app["X_CC_POOL_UTIL"] = sdiv(getc(app, "CC_BAL_SUM_ALL"), getc(app, "CC_LIM_SUM_ALL"))
app["X_CC_REC_POOL_UTIL"] = sdiv(
    getc(app, "CC_REC_BAL_SUM"), getc(app, "CC_REC_LIM_SUM")
)
app["X_CCL_POOL_UTIL"] = sdiv(getc(app, "CCL_BAL_SUM"), getc(app, "CCL_LIM_SUM"))
app["X_BU_POOL_DC"] = sdiv(getc(app, "BU_SUM_DEBT"), getc(app, "BU_SUM_CREDIT"))
app["X_BU_ACT_POOL_DC"] = sdiv(getc(app, "BU_ACT_DEBT"), getc(app, "BU_ACT_CREDIT"))
app["X_PC_POOL_DONE"] = sdiv(getc(app, "PCL_REMSUM"), getc(app, "PCL_T0SUM"))

app["D_CC_UTIL"] = (getc(app, "CC_REC_UTIL_MEAN") - getc(app, "CC_UTIL_MEAN")).astype(
    "float32"
)
app["D_CC6_UTIL"] = (getc(app, "CC6_UTIL_MEAN") - getc(app, "CC_UTIL_MEAN")).astype(
    "float32"
)
app["D_CC_DPD"] = (getc(app, "CC_REC_DPD_SHARE") - getc(app, "CC_DPD_SHARE")).astype(
    "float32"
)
app["D_CC_BAL"] = (getc(app, "CC_REC_BAL_MEAN") - getc(app, "CC_BAL_MEAN")).astype(
    "float32"
)
app["D_PC_DPD"] = (getc(app, "PC_REC_DPD_SHARE") - getc(app, "PC_DPD_SHARE")).astype(
    "float32"
)
app["D_PC6_DPD"] = (getc(app, "PC6_DPD_MEAN") - getc(app, "PC_DPD_MEAN")).astype(
    "float32"
)
app["D_PC_REMAIN"] = (
    getc(app, "PC_REC_REMAIN_MEAN") - getc(app, "PC_REMAIN_MEAN")
).astype("float32")
app["D_IN_PAY"] = (
    getc(app, "IN_REC_PAY_RATIO_MEAN") - getc(app, "IN_PAY_RATIO_MEAN")
).astype("float32")
app["D_IN180_PAY"] = (
    getc(app, "IN180_PAY_RATIO_MEAN") - getc(app, "IN_PAY_RATIO_MEAN")
).astype("float32")
app["D_IN_LATE"] = (getc(app, "IN_REC_LATE_SHARE") - getc(app, "IN_LATE_SHARE")).astype(
    "float32"
)
app["D_IN_UNDER"] = (
    getc(app, "IN_REC_UNDERPAY_SHARE") - getc(app, "IN_UNDERPAY_SHARE")
).astype("float32")
app["D_BUB_LATE"] = (
    getc(app, "BU_BBR_LATE_SHARE") - getc(app, "BU_BB_LATE_SHARE")
).astype("float32")
app["R_CC_UTIL_TREND"] = sdiv(getc(app, "CC_REC_UTIL_MEAN"), getc(app, "CC_UTIL_MEAN"))
app["R_IN_PAY_TREND"] = sdiv(
    getc(app, "IN_REC_PAY_RATIO_MEAN"), getc(app, "IN_PAY_RATIO_MEAN")
)

app["X_CC_REC_SHARE"] = sdiv(getc(app, "CC_REC_N"), getc(app, "CC_N"))
app["X_CC6_SHARE"] = sdiv(getc(app, "CC6_N"), getc(app, "CC_N"))
app["X_PC_REC_SHARE"] = sdiv(getc(app, "PC_REC_N"), getc(app, "PC_N"))
app["X_IN_REC_SHARE"] = sdiv(getc(app, "IN_REC_N"), getc(app, "IN_N"))
app["X_CC_DRAW_TREND"] = sdiv(getc(app, "CC_REC_DRAW_SUM"), getc(app, "CC_DRAW_SUM"))
app["X_CC_PAY_TREND"] = sdiv(getc(app, "CC_REC_TOTPAY_SUM"), getc(app, "CC_TOTPAY_SUM"))

app["X_FUT_INS_INC"] = sdiv(getc(app, "FUT_INS_AMT"), inc)
app["X_FUT_HORIZON_M"] = (
    (getc(app, "FUT_HORIZON") / 30.0).clip(lower=0.0).astype("float32")
)
app["X_FUT_MONTHLY"] = sdiv(
    getc(app, "FUT_INS_AMT"), (getc(app, "FUT_HORIZON") / 30.0).clip(lower=1.0)
)
app["X_FUT_MONTHLY_INC"] = sdiv(app["X_FUT_MONTHLY"], inc)
app["X_FUT_DEBT_INC"] = sdiv(
    getc(app, "BU_ACT_DEBT").fillna(0.0) + getc(app, "FUT_INS_AMT").fillna(0.0), inc
)
app["X_FUT_N_PER_PREV"] = sdiv(getc(app, "FUT_INS_N"), getc(app, "PR_N"))

age_y = (-birth / 365.25).astype("float64")
app["X_BU_HIST_SHARE"] = sdiv(-getc(app, "BU_DAYS_CREDIT_MIN") / 365.25, age_y)
app["X_PR_HIST_SHARE"] = sdiv(-getc(app, "PR_DAYS_DECISION_MIN") / 365.25, age_y)

D30 = 30.0

_act = pd.concat(
    [
        getc(app, "BU_UPDATE_MAX"),
        getc(app, "PR_DAYS_DECISION_MAX"),
        getc(app, "PC_RECENT") * D30,
        getc(app, "CC_RECENT") * D30,
        getc(app, "IN_LAST_PAY_DAY"),
    ],
    axis=1,
)
U_LAST_ACT_D = _act.max(axis=1)
app["U_LAST_ACT_D"] = U_LAST_ACT_D.astype("float32")
app["U_MONTHS_SINCE_ACT"] = (-U_LAST_ACT_D / D30).astype("float32")

_hist = pd.concat(
    [
        getc(app, "BU_DAYS_CREDIT_MIN"),
        getc(app, "PR_DAYS_DECISION_MIN"),
        getc(app, "PC_EARLIEST") * D30,
        getc(app, "CC_EARLIEST") * D30,
    ],
    axis=1,
)
U_HIST_D = _hist.min(axis=1)
app["U_HIST_SPAN_D"] = (U_LAST_ACT_D - U_HIST_D).astype("float32")
app["U_HIST_SPAN_Y"] = ((U_LAST_ACT_D - U_HIST_D) / 365.25).astype("float32")

_dpd = pd.concat(
    [
        getc(app, "PC_LASTDPD_M") * D30,
        getc(app, "PC_LASTDPDDEF_M") * D30,
        getc(app, "CC_LASTDPD_M") * D30,
        getc(app, "CC_LASTDPDDEF_M") * D30,
        getc(app, "IN_LASTLATE_DAY"),
    ],
    axis=1,
)
U_LAST_DPD_D = _dpd.max(axis=1)
app["U_LAST_DPD_D"] = U_LAST_DPD_D.astype("float32")
app["U_MONTHS_SINCE_DPD"] = (-U_LAST_DPD_D / D30).astype("float32")
app["U_ANY_DPD"] = _dpd.notna().any(axis=1).astype("float32")
app["U_DPD_TABLES"] = _dpd.notna().sum(axis=1).astype("float32")
app["U_RECOVERY_D"] = (U_LAST_ACT_D - U_LAST_DPD_D).astype("float32")

_rd = pd.concat(
    [
        (getc(app, "PC_REC_DPD_SHARE") > 0) | (getc(app, "PC_REC_DPDDEF_SHARE") > 0),
        (getc(app, "CC_REC_DPD_SHARE") > 0) | (getc(app, "CC_REC_DPDDEF_SHARE") > 0),
        getc(app, "IN_REC_LATE_SHARE") > 0,
        (getc(app, "BU_BBR_LATE_SHARE") > 0) | (getc(app, "BU_BBR_S5") > 0),
        getc(app, "BU_DAY_OVERDUE_MAX") > 0,
    ],
    axis=1,
)
app["U_REC_DPD_TABLES"] = _rd.sum(axis=1).astype("float32")
app["U_REC_ANY_DPD"] = _rd.any(axis=1).astype("float32")

_has = pd.concat(
    [
        getc(app, "PC_RECENT").notna(),
        getc(app, "CC_RECENT").notna(),
        getc(app, "IN_LAST_PAY_DAY").notna(),
        getc(app, "BU_UPDATE_MAX").notna(),
        getc(app, "PR_DAYS_DECISION_MAX").notna(),
    ],
    axis=1,
)
_act3 = pd.concat(
    [
        getc(app, "PC_RECENT") >= -3.0,
        getc(app, "CC_RECENT") >= -3.0,
        getc(app, "IN_LAST_PAY_DAY") >= -90.0,
        getc(app, "BU_UPDATE_MAX") >= -90.0,
        getc(app, "PR_DAYS_DECISION_MAX") >= -90.0,
    ],
    axis=1,
)
app["U_N_TABLES"] = _has.sum(axis=1).astype("float32")
app["U_ACTIVE_TABLES"] = _act3.sum(axis=1).astype("float32")
app["U_ACTIVE_SHARE"] = sdiv(app["U_ACTIVE_TABLES"], app["U_N_TABLES"])

_stale = pd.concat(
    [
        -getc(app, "PC_RECENT"),
        -getc(app, "CC_RECENT"),
        -getc(app, "IN_LAST_PAY_DAY") / D30,
        -getc(app, "BU_UPDATE_MAX") / D30,
        -getc(app, "PR_DAYS_DECISION_MAX") / D30,
    ],
    axis=1,
)
app["U_STALE_MAX_M"] = _stale.max(axis=1).astype("float32")
app["U_STALE_MIN_M"] = _stale.min(axis=1).astype("float32")
app["U_STALE_SPREAD_M"] = (_stale.max(axis=1) - _stale.min(axis=1)).astype("float32")

_spanY = app["U_HIST_SPAN_Y"].astype("float64").clip(lower=0.0)
app["U_ACT_REC_HIST"] = sdiv(app["U_MONTHS_SINCE_ACT"], _spanY)
app["U_DPD_REC_HIST"] = sdiv(app["U_MONTHS_SINCE_DPD"], _spanY)
app["U_HIST_AGE"] = sdiv(app["U_HIST_SPAN_Y"], age_y)
app["U_ACT_AGE"] = sdiv(app["U_MONTHS_SINCE_ACT"], age_y * 12.0)

app["U_TOT_RECORDS"] = (
    getc(app, "PC_N").fillna(0.0)
    + getc(app, "CC_N").fillna(0.0)
    + getc(app, "IN_N").fillna(0.0)
    + getc(app, "BU_N").fillna(0.0)
    + getc(app, "PR_N").fillna(0.0)
).astype("float32")
app["U_REC_RECORDS"] = (
    getc(app, "PC_REC_N").fillna(0.0)
    + getc(app, "CC_REC_N").fillna(0.0)
    + getc(app, "IN_REC_N").fillna(0.0)
).astype("float32")
app["U_REC_RECORD_SHARE"] = sdiv(app["U_REC_RECORDS"], app["U_TOT_RECORDS"])
app["U_RECORDS_PER_YEAR"] = sdiv(app["U_TOT_RECORDS"], _spanY)
app["U_RECORDS_PER_LOAN"] = sdiv(
    app["U_TOT_RECORDS"],
    getc(app, "PR_N").fillna(0.0) + getc(app, "BU_N").fillna(0.0),
)

_tot_debt = (
    getc(app, "BU_ACT_DEBT").fillna(0.0)
    + getc(app, "CCL_BAL_SUM").fillna(0.0)
    + getc(app, "FUT_INS_AMT").fillna(0.0)
)
_tot_credit = getc(app, "BU_ACT_CREDIT").fillna(0.0) + getc(app, "CCL_LIM_SUM").fillna(
    0.0
)
_tot_oblig = (
    ann.fillna(0.0)
    + getc(app, "BU_ANNUITY_SUM").fillna(0.0)
    + getc(app, "X_FUT_MONTHLY").fillna(0.0)
)
app["U_TOT_DEBT_INC"] = sdiv(_tot_debt, inc)
app["U_TOT_DEBT_CREDIT"] = sdiv(_tot_debt, _tot_credit)
app["U_TOT_OBLIG_INC"] = sdiv(_tot_oblig, inc)
app["U_TOT_OBLIG_CREDIT"] = sdiv(_tot_oblig, _tot_credit)
app["U_TOT_OBLIG_ANNUITY"] = sdiv(_tot_oblig, ann)

if "EXT_MEAN" in app.columns:
    _em = getc(app, "EXT_MEAN")
    app["U_EXT_TOTDEBT_INC"] = (_em * getc(app, "U_TOT_DEBT_INC")).astype("float32")
    app["U_EXT_TOTOBLIG_INC"] = (_em * getc(app, "U_TOT_OBLIG_INC")).astype("float32")
    app["U_EXT_MONTHS_DPD"] = (_em * getc(app, "U_MONTHS_SINCE_DPD")).astype("float32")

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

nn = X.notna().sum()
nu = X.nunique(dropna=True)
keep = (nn >= 50) & (nu >= 2)

X = X.loc[:, keep]

cat_pos = [i for i, c in enumerate(X.columns) if c in cat_name_set]
cat_pos_set = set(cat_pos)
num_pos = [i for i in range(X.shape[1]) if i not in cat_pos_set]

cat_cols = [X.columns[i] for i in cat_pos]
X_lgb = X.copy()
X_cb = X.copy()
for c in cat_cols:
    codes = X[c].fillna(-1.0).astype("int32")
    X_lgb[c] = pd.Categorical(codes + 1)
    X_cb[c] = codes
if cat_cols:
    del codes
gc.collect()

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

x2params = dict(
    n_estimators=550,
    learning_rate=0.035,
    max_depth=4,
    min_child_weight=20,
    subsample=0.7,
    colsample_bytree=0.35,
    reg_lambda=5.0,
    reg_alpha=0.2,
    tree_method="hist",
    objective="binary:logistic",
    nthread=1,
    random_state=42,
    verbosity=0,
)

lparams = dict(
    n_estimators=1200,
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

l2params = dict(
    n_estimators=900,
    learning_rate=0.04,
    num_leaves=64,
    min_child_samples=30,
    subsample=0.7,
    subsample_freq=1,
    colsample_bytree=0.35,
    reg_lambda=5.0,
    random_state=42,
    n_jobs=1,
    verbose=-1,
)

cparams = dict(
    iterations=620,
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
    max_iter=250,
    max_leaf_nodes=31,
    min_samples_leaf=40,
    l2_regularization=1.0,
    early_stopping=False,
    random_state=42,
)

X_xgb = X_lgb
xgb_cat_ok = False
try:
    chk = xgb.XGBClassifier(
        n_estimators=4,
        max_depth=3,
        tree_method="hist",
        objective="binary:logistic",
        enable_categorical=True,
        nthread=1,
        random_state=42,
        verbosity=0,
    )
    chk.fit(X_xgb.iloc[:400], y[:400])
    pchk = chk.predict_proba(X_xgb.iloc[400:800])[:, 1]
    xgb_cat_ok = bool(len(pchk) == 400 and np.isfinite(pchk).all())
    del chk, pchk
except Exception as e:
    xgb_cat_ok = False
    print("xgb enable_categorical check failed:", repr(e))
if xgb_cat_ok:
    xparams["enable_categorical"] = True
    x2params["enable_categorical"] = True

hgb_cat_ok = False
try:
    hm_all = [c in cat_name_set for c in X.columns]
    Tchk = X.iloc[:400].copy()
    for c, isc in zip(X.columns, hm_all):
        if isc:
            Tchk[c] = Tchk[c] + 1.0
    mchk = HistGradientBoostingClassifier(
        max_iter=5, random_state=42, categorical_features=hm_all
    )
    mchk.fit(Tchk, y[:400])
    hgb_cat_ok = True
    del Tchk, mchk
except Exception as e:
    hgb_cat_ok = False
    print("hgb categorical_features check failed:", repr(e))
gc.collect()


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
                    cv=2,
                ),
            ),
        ]
    )


def learn_weights(R, yv, steps=(0.04, 0.10, 0.25), rounds=20, thr=3e-4):
    """Hill-climb non-negative member weights (summing to 1) maximizing the
    AUC of the weighted rank average, starting from equal weights."""
    m = R.shape[1]
    w = np.full(m, 1.0 / m)
    best = roc_auc_score(yv, R.dot(w))
    for _ in range(rounds):
        bw, ba, found = w, best, False
        for j in range(m):
            for d in steps:
                w2 = w.copy()
                w2[j] += d
                w2 = w2 / w2.sum()
                a = roc_auc_score(yv, R.dot(w2))
                if a > ba + thr:
                    ba, bw, found = a, w2, True
        if not found:
            break
        w, best = bw, ba
    return w


model_names = ["xgb", "xgb2", "lgb", "lgb2", "cat", "hgb", "lin"]
M = len(model_names)
oof = {k: np.zeros(len(y)) for k in model_names}

fold_weights = []
fold_rows = []
filled = np.zeros(len(y), dtype=bool)
seq_pred = np.zeros(len(y))

skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

for fold, (tr, va) in enumerate(skf.split(X, y)):
    Xtr, Xva, ytr = X.iloc[tr], X.iloc[va], y[tr]
    Xtr_l, Xva_l = X_lgb.iloc[tr], X_lgb.iloc[va]
    Xtr_c, Xva_c = X_cb.iloc[tr], X_cb.iloc[va]

    if xgb_cat_ok:
        Xtr_x, Xva_x = Xtr_l, Xva_l
    else:
        Xtr_x, Xva_x = Xtr, Xva

    hgb_cols = Xtr.columns[Xtr.nunique(dropna=True) > 1]
    Xtr_h, Xva_h = Xtr[hgb_cols].copy(), Xva[hgb_cols].copy()
    hgb_mask = None
    if hgb_cat_ok:
        hm = [c in cat_name_set for c in hgb_cols]
        if any(hm):
            hgb_mask = hm
            for c, isc in zip(hgb_cols, hm):
                if isc:
                    Xtr_h[c] = Xtr_h[c] + 1.0
                    Xva_h[c] = Xva_h[c] + 1.0

    done = []

    def fallback():
        if done:
            return np.mean(done, axis=0)
        return np.full(len(va), float(ytr.mean()))

    def attempt(name, A, B, make):
        try:
            m = make()
            m.fit(A, ytr)
            p = m.predict_proba(B)[:, 1]
        except Exception as e:
            print("  [warn] model %s failed in fold %d: %s" % (name, fold, e))
            p = fallback()
        oof[name][va] = p
        done.append(p)

    def make_hgb():
        if hgb_mask is not None:
            return HistGradientBoostingClassifier(
                categorical_features=hgb_mask, **hparams
            )
        return HistGradientBoostingClassifier(**hparams)

    attempt("xgb", Xtr_x, Xva_x, lambda: xgb.XGBClassifier(**xparams))
    attempt("xgb2", Xtr_x, Xva_x, lambda: xgb.XGBClassifier(**x2params))
    attempt("lgb", Xtr_l, Xva_l, lambda: lgb.LGBMClassifier(**lparams))
    attempt("lgb2", Xtr_l, Xva_l, lambda: lgb.LGBMClassifier(**l2params))
    attempt(
        "cat",
        Xtr_c,
        Xva_c,
        lambda: CatBoostClassifier(cat_features=cat_cols, **cparams),
    )
    attempt("hgb", Xtr_h, Xva_h, make_hgb)
    attempt("lin", Xtr, Xva, make_linear)

    if fold == 0 or not filled.any():
        w = np.full(M, 1.0 / M)
    else:
        pri = np.where(filled)[0]
        R = np.column_stack([rankdata(oof[m][pri]) for m in model_names]) / float(
            len(pri)
        )
        try:
            w = learn_weights(R, y[pri])
        except Exception as e:
            print("  [warn] weight learning failed in fold %d: %s" % (fold, e))
            w = np.full(M, 1.0 / M)
    fold_weights.append(w)
    fold_rows.append(va)

    V = np.column_stack([rankdata(oof[m][va]) for m in model_names]) / float(len(va))
    seq_pred[va] = V.dot(w)

    filled[va] = True

    del Xtr, Xva, Xtr_l, Xva_l, Xtr_c, Xva_c, Xtr_x, Xva_x, Xtr_h, Xva_h
    gc.collect()

gc.collect()
for k in model_names:
    print("pooled %s auc %.6f" % (k, roc_auc_score(y, oof[k])))

rankf = np.column_stack([rankdata(oof[m]) for m in model_names])
ens_eq = rankf.mean(axis=1)

Wmat = np.zeros((len(y), M))
for k in range(len(fold_rows)):
    Wmat[fold_rows[k], :] = fold_weights[k]
ens_st = np.sum(rankf * Wmat, axis=1)
auc = roc_auc_score(y, ens_st)
print(f"Final Validation Score: {auc:.6f}")
