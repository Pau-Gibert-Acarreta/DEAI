from settings import DATA_ROOT, SAMPLE_FRACTION, SAMPLE_SEED
import os
import random
import time
import warnings
import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline

warnings.filterwarnings("ignore")
random.seed(42)
np.random.seed(42)
T0 = time.time()
LAKE = DATA_ROOT / "lake" / "full"


def safe_div(a, b):
    """Element-wise a/b with zero / NaN / inf denominators guarded to NaN."""
    a = pd.Series(a).astype("float64")
    b = pd.Series(b).astype("float64")
    b = b.replace([np.inf, -np.inf], np.nan)
    out = a / b.mask(b.abs() < 1e-9)
    return out.replace([np.inf, -np.inf], np.nan)


def num_col(df, name, default=np.nan):
    """Numeric column fetch that tolerates schema drift (default Series if absent)."""
    if name in df.columns:
        return pd.to_numeric(df[name], errors="coerce")
    return pd.Series(float(default), index=df.index, dtype="float64")


def flag_eq(df, col, value):
    """(df[col] == value) as int8; all zeros when the column is absent."""
    if col in df.columns:
        return (df[col] == value).astype("int8")
    return pd.Series(0, index=df.index, dtype="int8")


def group_agg(df, key, specs):
    """Named groupby aggregation; specs whose input column is absent are skipped."""
    specs = [s for s in specs if s[1] in df.columns]
    if not specs:
        return pd.DataFrame({key: df[key].drop_duplicates().reset_index(drop=True)})
    return df.groupby(key).agg(**{o: (c, f) for o, c, f in specs}).reset_index()


app = pd.read_parquet(LAKE / "application_train")
if SAMPLE_FRACTION < 1:
    app = app.sample(frac=SAMPLE_FRACTION, random_state=SAMPLE_SEED).reset_index(drop=True)
applicant_ids = set(app["SK_ID_CURR"])
y = app["TARGET"].to_numpy(dtype=np.int8)
feat = app.drop(columns=["TARGET"]).copy()

feat["CREDIT_INCOME"] = safe_div(feat["AMT_CREDIT"], feat["AMT_INCOME_TOTAL"])
feat["ANNUITY_INCOME"] = safe_div(feat["AMT_ANNUITY"], feat["AMT_INCOME_TOTAL"])
feat["CREDIT_ANNUITY"] = safe_div(feat["AMT_CREDIT"], feat["AMT_ANNUITY"])
feat["GOODS_INCOME"] = safe_div(feat["AMT_GOODS_PRICE"], feat["AMT_INCOME_TOTAL"])
feat["ANNUITY_GOODS"] = safe_div(feat["AMT_ANNUITY"], feat["AMT_GOODS_PRICE"])
feat["INCOME_PER_PERSON"] = safe_div(feat["AMT_INCOME_TOTAL"], feat["CNT_FAM_MEMBERS"])
feat["INCOME_PER_CHILD"] = safe_div(feat["AMT_INCOME_TOTAL"], feat["CNT_CHILDREN"])
feat["CREDIT_PER_PERSON"] = safe_div(feat["AMT_CREDIT"], feat["CNT_FAM_MEMBERS"])
feat["EMPLOYED_ANOM"] = (feat["DAYS_EMPLOYED"] == 365243).astype("int8")
feat["DAYS_EMPLOYED"] = feat["DAYS_EMPLOYED"].where(feat["DAYS_EMPLOYED"] != 365243)
feat["EMPLOYED_AGE"] = safe_div(feat["DAYS_EMPLOYED"], feat["DAYS_BIRTH"])
feat["REG_AGE"] = safe_div(feat["DAYS_REGISTRATION"], feat["DAYS_BIRTH"])
feat["PHONE_AGE"] = safe_div(feat["DAYS_LAST_PHONE_CHANGE"], feat["DAYS_BIRTH"])
ext = [c for c in ("EXT_SOURCE_1", "EXT_SOURCE_2", "EXT_SOURCE_3") if c in feat.columns]
feat["EXT_MEAN"] = feat[ext].mean(axis=1)
feat["EXT_STD"] = feat[ext].std(axis=1)
feat["EXT_MIN"] = feat[ext].min(axis=1)
feat["EXT_MAX"] = feat[ext].max(axis=1)

doc_cols = [c for c in feat.columns if c.startswith("FLAG_DOCUMENT")]
feat["DOC_SUM"] = feat[doc_cols].sum(axis=1)
feat = feat.drop(columns=doc_cols)

for c in feat.select_dtypes(exclude=[np.number]).columns:
    feat[c] = feat[c].astype("category").cat.codes.astype("float32")

bur = pd.read_parquet(LAKE / "bureau")
if SAMPLE_FRACTION < 1:
    bur = bur[bur["SK_ID_CURR"].isin(applicant_ids)].copy()
bb = pd.read_parquet(LAKE / "bureau_balance")
if SAMPLE_FRACTION < 1:
    bb = bb[bb["SK_ID_BUREAU"].isin(set(bur["SK_ID_BUREAU"]))].copy()
bb["STATUS_NUM"] = num_col(bb, "STATUS")
bb["bb_bad"] = (bb["STATUS_NUM"] >= 1).astype("int8")
bb["bb_closed"] = flag_eq(bb, "STATUS", "C")
bb_agg = group_agg(
    bb,
    "SK_ID_BUREAU",
    [
        ("bb_months", "MONTHS_BALANCE", "size"),
        ("bb_recent", "MONTHS_BALANCE", "max"),
        ("bb_bad_share", "bb_bad", "mean"),
        ("bb_closed_share", "bb_closed", "mean"),
    ],
)
del bb

bur = pd.read_parquet(os.path.join(LAKE, "bureau"))
bur = bur.merge(bb_agg, on="SK_ID_BUREAU", how="left")
bur["active"] = flag_eq(bur, "CREDIT_ACTIVE", "Active")
bur["debt_to_credit"] = safe_div(
    num_col(bur, "AMT_CREDIT_SUM_DEBT"), num_col(bur, "AMT_CREDIT_SUM")
)
bur["overdue_amt"] = num_col(bur, "AMT_CREDIT_SUM_OVERDUE", 0.0).fillna(0.0)
bur["overdue_flag"] = (bur["overdue_amt"] > 0).astype("int8")
bur_agg = group_agg(
    bur,
    "SK_ID_CURR",
    [
        ("bur_n", "SK_ID_CURR", "size"),
        ("bur_active_share", "active", "mean"),
        ("bur_recency", "DAYS_CREDIT", "max"),
        ("bur_days_credit_mean", "DAYS_CREDIT", "mean"),
        ("bur_credit_sum", "AMT_CREDIT_SUM", "sum"),
        ("bur_credit_mean", "AMT_CREDIT_SUM", "mean"),
        ("bur_debt_sum", "AMT_CREDIT_SUM_DEBT", "sum"),
        ("bur_debt_to_credit", "debt_to_credit", "mean"),
        ("bur_day_overdue_max", "CREDIT_DAY_OVERDUE", "max"),
        ("bur_overdue_amt", "overdue_amt", "sum"),
        ("bur_overdue_share", "overdue_flag", "mean"),
        ("bur_prolong_sum", "CNT_CREDIT_PROLONG", "sum"),
        ("bur_type_nunique", "CREDIT_TYPE", "nunique"),
        ("bur_upd_recency", "DAYS_CREDIT_UPDATE", "max"),
        ("bb_recent_max", "bb_recent", "max"),
        ("bb_bad_share_mean", "bb_bad_share", "mean"),
        ("bb_months_sum", "bb_months", "sum"),
    ],
)
del bur

prev = pd.read_parquet(LAKE / "previous_application")        
if SAMPLE_FRACTION < 1:
    prev = prev[prev["SK_ID_CURR"].isin(applicant_ids)].copy()
prev["approved"] = flag_eq(prev, "NAME_CONTRACT_STATUS", "Approved")
prev["refused"] = flag_eq(prev, "NAME_CONTRACT_STATUS", "Refused")
prev["ann_to_app"] = safe_div(
    num_col(prev, "AMT_ANNUITY"), num_col(prev, "AMT_APPLICATION")
)
prev["cred_to_app"] = safe_div(
    num_col(prev, "AMT_CREDIT"), num_col(prev, "AMT_APPLICATION")
)
prev["down_ratio"] = safe_div(
    num_col(prev, "AMT_DOWN_PAYMENT"), num_col(prev, "AMT_CREDIT")
)
prev_agg = group_agg(
    prev,
    "SK_ID_CURR",
    [
        ("prev_n", "SK_ID_CURR", "size"),
        ("prev_approved_share", "approved", "mean"),
        ("prev_refused_share", "refused", "mean"),
        ("prev_amt_app_mean", "AMT_APPLICATION", "mean"),
        ("prev_amt_cred_mean", "AMT_CREDIT", "mean"),
        ("prev_amt_ann_mean", "AMT_ANNUITY", "mean"),
        ("prev_days_dec_mean", "DAYS_DECISION", "mean"),
        ("prev_days_dec_recency", "DAYS_DECISION", "max"),
        ("prev_ann_to_app", "ann_to_app", "mean"),
        ("prev_cred_to_app", "cred_to_app", "mean"),
        ("prev_down_ratio", "down_ratio", "mean"),
    ],
)
del prev

pos = pd.read_parquet(LAKE / "POS_CASH_balance")             
if SAMPLE_FRACTION < 1:
    pos = pos[pos["SK_ID_CURR"].isin(applicant_ids)].copy()
pos["completed"] = flag_eq(pos, "NAME_CONTRACT_STATUS", "Completed")
pos["live"] = flag_eq(pos, "NAME_CONTRACT_STATUS", "Active")
pos_agg = group_agg(
    pos,
    "SK_ID_CURR",
    [
        ("pos_n", "SK_ID_CURR", "size"),
        ("pos_months_recent", "MONTHS_BALANCE", "max"),
        ("pos_months_oldest", "MONTHS_BALANCE", "min"),
        ("pos_dpd_max", "SK_DPD", "max"),
        ("pos_dpd_mean", "SK_DPD", "mean"),
        ("pos_dpd_def_mean", "SK_DPD_DEF", "mean"),
        ("pos_future_mean", "CNT_INSTALMENT_FUTURE", "mean"),
        ("pos_completed_share", "completed", "mean"),
        ("pos_active_share", "live", "mean"),
    ],
)
del pos

ccb = pd.read_parquet(LAKE / "credit_card_balance")       
if SAMPLE_FRACTION < 1:
    ccb = ccb[ccb["SK_ID_CURR"].isin(applicant_ids)].copy()
ccb["util"] = safe_div(
    num_col(ccb, "AMT_BALANCE"), num_col(ccb, "AMT_CREDIT_LIMIT_ACTUAL")
)
ccb["pay_ratio"] = safe_div(
    num_col(ccb, "AMT_PAYMENT_CURRENT"), num_col(ccb, "AMT_DRAWINGS_CURRENT")
)
ccb_agg = group_agg(
    ccb,
    "SK_ID_CURR",
    [
        ("ccb_n", "SK_ID_CURR", "size"),
        ("ccb_months_recent", "MONTHS_BALANCE", "max"),
        ("ccb_balance_mean", "AMT_BALANCE", "mean"),
        ("ccb_limit_mean", "AMT_CREDIT_LIMIT_ACTUAL", "mean"),
        ("ccb_util_mean", "util", "mean"),
        ("ccb_util_max", "util", "max"),
        ("ccb_drawings_mean", "AMT_DRAWINGS_CURRENT", "mean"),
        ("ccb_dpd_max", "SK_DPD", "max"),
        ("ccb_pay_ratio_mean", "pay_ratio", "mean"),
    ],
)
del ccb

inst = pd.read_parquet(LAKE / "installments_payments")       
if SAMPLE_FRACTION < 1:
    inst = inst[inst["SK_ID_CURR"].isin(applicant_ids)].copy()
inst["pay_ratio"] = safe_div(
    num_col(inst, "AMT_PAYMENT"), num_col(inst, "AMT_INSTALMENT")
)
inst["days_late"] = num_col(inst, "DAYS_ENTRY_PAYMENT") - num_col(
    inst, "DAYS_INSTALMENT"
)
inst["late_flag"] = (inst["days_late"] > 0).astype("int8")
inst["unpaid_flag"] = num_col(inst, "DAYS_ENTRY_PAYMENT").isna().astype("int8")
inst_agg = group_agg(
    inst,
    "SK_ID_CURR",
    [
        ("inst_n", "SK_ID_CURR", "size"),
        ("inst_amt_sum", "AMT_INSTALMENT", "sum"),
        ("inst_amt_mean", "AMT_INSTALMENT", "mean"),
        ("inst_pay_ratio_mean", "pay_ratio", "mean"),
        ("inst_pay_ratio_min", "pay_ratio", "min"),
        ("inst_days_late_mean", "days_late", "mean"),
        ("inst_late_share", "late_flag", "mean"),
        ("inst_unpaid_share", "unpaid_flag", "mean"),
    ],
)
del inst

df = feat
for block in (bur_agg, prev_agg, pos_agg, ccb_agg, inst_agg):
    df = df.merge(block, on="SK_ID_CURR", how="left")

X = df.drop(columns=["SK_ID_CURR"])
X = X.replace([np.inf, -np.inf], np.nan)

skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
oof = np.zeros(len(X), dtype=np.float64)
for fold, (tr, va) in enumerate(skf.split(X, y), 1):
    clf = Pipeline(
        [
            ("impute", SimpleImputer(strategy="median")),
            (
                "model",
                GradientBoostingClassifier(
                    n_estimators=180,
                    learning_rate=0.07,
                    max_depth=3,
                    subsample=0.7,
                    min_samples_leaf=30,
                    max_features=0.3,
                    random_state=42,
                ),
            ),
        ]
    )
    clf.fit(X.iloc[tr], y[tr])
    oof[va] = clf.predict_proba(X.iloc[va])[:, 1]
    print(
        "fold %d AUC = %.6f (%.0fs)"
        % (fold, roc_auc_score(y[va], oof[va]), time.time() - T0)
    )

auc = roc_auc_score(y, oof)
print("Final Validation Score: %.6f" % auc)
