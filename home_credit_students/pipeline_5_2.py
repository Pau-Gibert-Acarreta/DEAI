from settings import DATA_ROOT, SAMPLE_FRACTION, SAMPLE_SEED
import gc
import numpy as np
import pandas as pd
import xgboost as xgb
import lightgbm as lgb
from catboost import CatBoostClassifier
from scipy.stats import rankdata
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score

np.random.seed(42)
LAKE = DATA_ROOT / "lake" / "full"


def sdiv(num, den):
    num = pd.Series(num, dtype=float)
    den = pd.Series(den, dtype=float)
    den = den.mask(den.abs() < 1e-12)
    return num / den


app = pd.read_parquet(LAKE / "application_train")
if SAMPLE_FRACTION < 1:
    app = app.sample(frac=SAMPLE_FRACTION, random_state=SAMPLE_SEED).reset_index(drop=True)
applicant_ids = set(app["SK_ID_CURR"])

app["CREDIT_INCOME"] = sdiv(app["AMT_CREDIT"], app["AMT_INCOME_TOTAL"])
app["ANNUITY_INCOME"] = sdiv(app["AMT_ANNUITY"], app["AMT_INCOME_TOTAL"])
app["ANNUITY_CREDIT"] = sdiv(app["AMT_ANNUITY"], app["AMT_CREDIT"])
app["INCOME_PER_FAM"] = sdiv(app["AMT_INCOME_TOTAL"], app["CNT_FAM_MEMBERS"])
emp = app["DAYS_EMPLOYED"].astype(float).where(app["DAYS_EMPLOYED"] != 365243)
app["EMP_BIRTH"] = sdiv(emp, app["DAYS_BIRTH"])
ext = [c for c in ["EXT_SOURCE_1", "EXT_SOURCE_2", "EXT_SOURCE_3"] if c in app.columns]
app["EXT_MEAN"] = app[ext].mean(axis=1)
app["EXT_STD"] = app[ext].std(axis=1)

bureau_raw = pd.read_parquet(LAKE / "bureau")
if SAMPLE_FRACTION < 1:
    bureau_raw = bureau_raw[bureau_raw["SK_ID_CURR"].isin(applicant_ids)].copy()
bb = pd.read_parquet(LAKE / "bureau_balance")
if SAMPLE_FRACTION < 1:
    bb = bb[bb["SK_ID_BUREAU"].isin(set(bureau_raw["SK_ID_BUREAU"]))].copy()
dpd_map = {"C": 0.0, "0": 0.0, "1": 1.0, "2": 2.0, "3": 3.0, "4": 4.0, "5": 5.0}
bb["DPD"] = bb["STATUS"].map(dpd_map)
bb["IS_C"] = (bb["STATUS"] == "C").astype(float)
bb["IS_LATE"] = (bb["DPD"].fillna(0) > 0).astype(float)
bb_g = (
    bb.groupby("SK_ID_BUREAU")
    .agg(
        BB_MONTHS=("MONTHS_BALANCE", "size"),
        BB_RECENT=("MONTHS_BALANCE", "max"),
        BB_MAX_DPD=("DPD", "max"),
        BB_MEAN_DPD=("DPD", "mean"),
        BB_C_SHARE=("IS_C", "mean"),
        BB_LATE_SHARE=("IS_LATE", "mean"),
    )
    .reset_index()
)
del bb
gc.collect()

bureau = bureau_raw.merge(bb_g, on="SK_ID_BUREAU", how="left")
del bb_g, bureau_raw
gc.collect()
bureau["IS_ACTIVE"] = (bureau["CREDIT_ACTIVE"] == "Active").astype(float)
bureau["DEBT_CREDIT"] = sdiv(bureau["AMT_CREDIT_SUM_DEBT"], bureau["AMT_CREDIT_SUM"])
bureau["HAS_OVERDUE"] = (bureau["AMT_CREDIT_SUM_OVERDUE"].fillna(0) > 0).astype(float)
bu_g = (
    bureau.groupby("SK_ID_CURR")
    .agg(
        BU_N=("SK_ID_BUREAU", "size"),
        BU_ACTIVE=("IS_ACTIVE", "sum"),
        BU_ACTIVE_SHARE=("IS_ACTIVE", "mean"),
        BU_SUM_CREDIT=("AMT_CREDIT_SUM", "sum"),
        BU_SUM_DEBT=("AMT_CREDIT_SUM_DEBT", "sum"),
        BU_DEBT_CREDIT_MEAN=("DEBT_CREDIT", "mean"),
        BU_OVERDUE_N=("HAS_OVERDUE", "sum"),
        BU_DAYS_CREDIT_MAX=("DAYS_CREDIT", "max"),
        BU_DAYS_CREDIT_MEAN=("DAYS_CREDIT", "mean"),
        BU_ENDDATE_MAX=("DAYS_CREDIT_ENDDATE", "max"),
        BU_PROLONG_N=("CNT_CREDIT_PROLONG", "sum"),
        BU_BB_MAX_DPD=("BB_MAX_DPD", "max"),
        BU_BB_LATE_SHARE=("BB_LATE_SHARE", "mean"),
        BU_BB_MONTHS_MEAN=("BB_MONTHS", "mean"),
    )
    .reset_index()
)
del bureau
gc.collect()

prev = pd.read_parquet(LAKE / "previous_application")
if SAMPLE_FRACTION < 1:
    prev = prev[prev["SK_ID_CURR"].isin(applicant_ids)].copy()
prev["APPROVED"] = (prev["NAME_CONTRACT_STATUS"] == "Approved").astype(float)
prev["REFUSED"] = (prev["NAME_CONTRACT_STATUS"] == "Refused").astype(float)
prev["APP_TO_CREDIT"] = sdiv(prev["AMT_APPLICATION"], prev["AMT_CREDIT"])
prev["ANNUITY_CREDIT"] = sdiv(prev["AMT_ANNUITY"], prev["AMT_CREDIT"])
pr_g = (
    prev.groupby("SK_ID_CURR")
    .agg(
        PR_N=("SK_ID_PREV", "size"),
        PR_APPROVED_N=("APPROVED", "sum"),
        PR_REFUSED_N=("REFUSED", "sum"),
        PR_CREDIT_MEAN=("AMT_CREDIT", "mean"),
        PR_ANNUITY_MEAN=("AMT_ANNUITY", "mean"),
        PR_GOODS_MEAN=("AMT_GOODS_PRICE", "mean"),
        PR_DOWN_MEAN=("RATE_DOWN_PAYMENT", "mean"),
        PR_DAYS_DECISION_MAX=("DAYS_DECISION", "max"),
        PR_APP_TO_CREDIT_MEAN=("APP_TO_CREDIT", "mean"),
        PR_ANNUITY_CREDIT_MEAN=("ANNUITY_CREDIT", "mean"),
    )
    .reset_index()
)
del prev
gc.collect()

pos = pd.read_parquet(LAKE / "POS_CASH_balance")             
if SAMPLE_FRACTION < 1:
    pos = pos[pos["SK_ID_CURR"].isin(applicant_ids)].copy()
pos["IS_DPD"] = (pos["SK_DPD"] > 0).astype(float)
pc_g = (
    pos.groupby("SK_ID_CURR")
    .agg(
        PC_N=("SK_ID_PREV", "size"),
        PC_MONTHS=("MONTHS_BALANCE", "size"),
        PC_RECENT=("MONTHS_BALANCE", "max"),
        PC_TENOR_MEAN=("CNT_INSTALMENT", "mean"),
        PC_REMAIN_MEAN=("CNT_INSTALMENT_FUTURE", "mean"),
        PC_DPD_MEAN=("SK_DPD", "mean"),
        PC_DPD_MAX=("SK_DPD", "max"),
        PC_DPDDEF_MEAN=("SK_DPD_DEF", "mean"),
        PC_DPD_SHARE=("IS_DPD", "mean"),
    )
    .reset_index()
)
del pos
gc.collect()

ins = pd.read_parquet(LAKE / "installments_payments")       
if SAMPLE_FRACTION < 1:
    ins = ins[ins["SK_ID_CURR"].isin(applicant_ids)].copy()
ins["PAY_RATIO"] = sdiv(ins["AMT_PAYMENT"], ins["AMT_INSTALMENT"])
ins["LATE"] = ins["DAYS_ENTRY_PAYMENT"] - ins["DAYS_INSTALMENT"]
ins["LATE_POS"] = ins["LATE"].clip(lower=0)
ins["LATE_FLAG"] = (ins["LATE"] > 0).astype(float)
in_g = (
    ins.groupby("SK_ID_CURR")
    .agg(
        IN_N=("SK_ID_PREV", "size"),
        IN_PAY_RATIO_MEAN=("PAY_RATIO", "mean"),
        IN_PAY_RATIO_MIN=("PAY_RATIO", "min"),
        IN_LATE_MEAN=("LATE", "mean"),
        IN_LATE_MAX=("LATE", "max"),
        IN_LATE_POS_MEAN=("LATE_POS", "mean"),
        IN_LATE_N=("LATE_FLAG", "sum"),
    )
    .reset_index()
)
del ins
gc.collect()

cc = pd.read_parquet(LAKE / "credit_card_balance")          
if SAMPLE_FRACTION < 1:
    cc = cc[cc["SK_ID_CURR"].isin(applicant_ids)].copy()
cc["UTIL"] = sdiv(cc["AMT_BALANCE"], cc["AMT_CREDIT_LIMIT_ACTUAL"])
cc["IS_DPD"] = (cc["SK_DPD"] > 0).astype(float)
cc_g = (
    cc.groupby("SK_ID_CURR")
    .agg(
        CC_N=("SK_ID_PREV", "size"),
        CC_RECENT=("MONTHS_BALANCE", "max"),
        CC_BAL_MEAN=("AMT_BALANCE", "mean"),
        CC_BAL_MAX=("AMT_BALANCE", "max"),
        CC_LIM_MEAN=("AMT_CREDIT_LIMIT_ACTUAL", "mean"),
        CC_UTIL_MEAN=("UTIL", "mean"),
        CC_UTIL_MAX=("UTIL", "max"),
        CC_DRAW_MEAN=("AMT_DRAWINGS_CURRENT", "mean"),
        CC_PAY_MEAN=("AMT_PAYMENT_CURRENT", "mean"),
        CC_DPD_MEAN=("SK_DPD", "mean"),
        CC_DPD_MAX=("SK_DPD", "max"),
        CC_DPD_SHARE=("IS_DPD", "mean"),
    )
    .reset_index()
)
del cc
gc.collect()

for g in (bu_g, pr_g, pc_g, in_g, cc_g):
    app = app.merge(g, on="SK_ID_CURR", how="left")
    del g
gc.collect()

y = app["TARGET"].values
X = app.drop(columns=["TARGET", "SK_ID_CURR"])
for c in X.columns:
    if X[c].dtype == object or str(X[c].dtype) == "category" or pd.api.types.is_string_dtype(X[c].dtype):
        X[c] = X[c].astype("category").cat.codes
X = X.replace([np.inf, -np.inf], np.nan).astype("float32")
del app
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
    eval_metric="auc"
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

skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
oof_x = np.zeros(len(y))
oof_l = np.zeros(len(y))
oof_c = np.zeros(len(y))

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

    oof_x[va] = px
    oof_l[va] = pl
    oof_c[va] = pc
    ens_f = (rankdata(px) + rankdata(pl) + rankdata(pc)) / 3.0
    print(
        "fold %d auc xgb %.6f lgb %.6f cat %.6f ens %.6f"
        % (
            fold,
            roc_auc_score(y[va], px),
            roc_auc_score(y[va], pl),
            roc_auc_score(y[va], pc),
            roc_auc_score(y[va], ens_f),
        )
    )

    del mx, ml, mc, Xtr, Xva
    gc.collect()


ens = (rankdata(oof_x) + rankdata(oof_l) + rankdata(oof_c)) / 3.0
auc = roc_auc_score(y, ens)
print(f"Final Validation Score: {auc:.6f}")
