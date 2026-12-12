from settings import DATA_ROOT, SAMPLE_FRACTION, SAMPLE_SEED
import warnings
warnings.filterwarnings("ignore")
import time
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.kernel_approximation import Nystroem
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, QuantileTransformer

SEED = 42
np.random.seed(SEED)
LAKE = DATA_ROOT / "lake" / "full"
T0 = time.time()

applicant_ids = set()


def read_table(name):
    df = pd.read_parquet(LAKE / name)
    if name == "application_train":
        if SAMPLE_FRACTION < 1:
            df = df.sample(frac=SAMPLE_FRACTION, random_state=SAMPLE_SEED).reset_index(drop=True)
        applicant_ids.update(df["SK_ID_CURR"])
    elif "SK_ID_CURR" in df.columns:
        df = df[df["SK_ID_CURR"].isin(applicant_ids)]
    return df


def safe_div(num, den):
    """Guarded division: zero/NaN denominators and non-finite results become NaN."""
    num = pd.to_numeric(num, errors="coerce").astype("float64")
    den = pd.to_numeric(den, errors="coerce").astype("float64")
    out = num / den.replace(0.0, np.nan)
    return out.replace([np.inf, -np.inf], np.nan)


def pick(df, *names):
    """Return the first column name among the aliases that actually exists."""
    for n in names:
        if n in df.columns:
            return n
    return None


def agg_existing(df, key, spec):
    """Named aggregation per key, dropping entries whose source column is missing."""
    spec = {out: pair for out, pair in spec.items() if pair[0] in df.columns}
    return df.groupby(key, sort=False).agg(**spec)

app = read_table("application_train")
y = app["TARGET"].astype(int).values

inc = app["AMT_INCOME_TOTAL"]
app["ratio_credit_income"] = safe_div(app["AMT_CREDIT"], inc)
app["ratio_annuity_income"] = safe_div(app["AMT_ANNUITY"], inc)
app["ratio_annuity_credit"] = safe_div(app["AMT_ANNUITY"], app["AMT_CREDIT"])
app["ratio_goods_income"] = safe_div(app["AMT_GOODS_PRICE"], inc)
app["ratio_goods_credit"] = safe_div(app["AMT_GOODS_PRICE"], app["AMT_CREDIT"])
app["ratio_emp_age"] = safe_div(app["DAYS_EMPLOYED"], app["DAYS_BIRTH"])
app["income_per_person"] = safe_div(inc, app["CNT_FAM_MEMBERS"])
app["credit_per_person"] = safe_div(app["AMT_CREDIT"], app["CNT_FAM_MEMBERS"])
ext_cols = [
    c for c in ("EXT_SOURCE_1", "EXT_SOURCE_2", "EXT_SOURCE_3") if c in app.columns
]
if ext_cols:
    app["ext_mean"] = app[ext_cols].mean(axis=1)
    app["ext_std"] = app[ext_cols].std(axis=1)
    app["ext_min"] = app[ext_cols].min(axis=1)
    app["ext_max"] = app[ext_cols].max(axis=1)
    app["ext_mean_x_credit_ratio"] = app["ext_mean"] * app["ratio_credit_income"]
    if "EXT_SOURCE_2" in app.columns and "EXT_SOURCE_3" in app.columns:
        app["ext_prod_23"] = app["EXT_SOURCE_2"] * app["EXT_SOURCE_3"]
doc_cols = [c for c in app.columns if c.startswith("FLAG_DOCUMENT_")]
app["n_documents"] = app[doc_cols].sum(axis=1)
contact_cols = [
    c
    for c in (
        "FLAG_MOBIL",
        "FLAG_EMP_PHONE",
        "FLAG_WORK_PHONE",
        "FLAG_CONT_MOBILE",
        "FLAG_PHONE",
        "FLAG_EMAIL",
    )
    if c in app.columns
]
app["n_contact_channels"] = app[contact_cols].sum(axis=1)

bur = read_table("bureau")
bb = read_table("bureau_balance")
bb = bb[bb["SK_ID_BUREAU"].isin(set(bur["SK_ID_BUREAU"]))]
smap = {"C": 0, "0": 0, "1": 1, "2": 2, "3": 3, "4": 4, "5": 5}
bb["status_num"] = bb["STATUS"].map(smap).fillna(0).astype("int8")
bb["bad_month"] = (bb["status_num"] >= 1).astype("int8")
bb_g = agg_existing(
    bb,
    "SK_ID_BUREAU",
    dict(
        bb_months=("MONTHS_BALANCE", "size"),
        bb_last_month=("MONTHS_BALANCE", "max"),
        bb_worst_status=("status_num", "max"),
        bb_bad_share=("bad_month", "mean"),
    ),
)
del bb

bur = read_table("bureau")
bur = bur.merge(bb_g, left_on="SK_ID_BUREAU", right_index=True, how="left")
del bb_g
bur["is_active"] = (bur["CREDIT_ACTIVE"] == "Active").astype("int8")
bur["has_overdue"] = (bur["CREDIT_DAY_OVERDUE"] > 0).astype("int8")
bur["debt_over_credit"] = safe_div(bur["AMT_CREDIT_SUM_DEBT"], bur["AMT_CREDIT_SUM"])
bur_g = agg_existing(
    bur,
    "SK_ID_CURR",
    dict(
        bureau_loans=("SK_ID_BUREAU", "size"),
        bureau_active_loans=("is_active", "sum"),
        bureau_credit_total=("AMT_CREDIT_SUM", "sum"),
        bureau_credit_mean=("AMT_CREDIT_SUM", "mean"),
        bureau_debt_total=("AMT_CREDIT_SUM_DEBT", "sum"),
        bureau_overdue_days_max=("CREDIT_DAY_OVERDUE", "max"),
        bureau_overdue_loans=("has_overdue", "sum"),
        bureau_overdue_amount=("AMT_CREDIT_SUM_OVERDUE", "sum"),
        bureau_prolong_total=("CNT_CREDIT_PROLONG", "sum"),
        bureau_first_seen=("DAYS_CREDIT", "min"),
        bureau_days_credit_mean=("DAYS_CREDIT", "mean"),
        bureau_last_update=("DAYS_CREDIT_UPDATE", "min"),
        bureau_debt_ratio_mean=("debt_over_credit", "mean"),
        bureau_bb_months_mean=("bb_months", "mean"),
        bureau_bb_worst_max=("bb_worst_status", "max"),
        bureau_bb_bad_share_mean=("bb_bad_share", "mean"),
        bureau_bb_last_month_max=("bb_last_month", "max"),
    ),
)
del bur

prev = read_table("previous_application")
prev["approved"] = (prev["NAME_CONTRACT_STATUS"] == "Approved").astype("int8")
prev["refused"] = (prev["NAME_CONTRACT_STATUS"] == "Refused").astype("int8")
prev["app_vs_credit"] = safe_div(prev["AMT_APPLICATION"], prev["AMT_CREDIT"])
prev_g = agg_existing(
    prev,
    "SK_ID_CURR",
    dict(
        prev_applications=("SK_ID_PREV", "size"),
        prev_approved=("approved", "sum"),
        prev_refused=("refused", "sum"),
        prev_amt_application_mean=("AMT_APPLICATION", "mean"),
        prev_amt_application_max=("AMT_APPLICATION", "max"),
        prev_amt_credit_mean=("AMT_CREDIT", "mean"),
        prev_amt_down_mean=("AMT_DOWN_PAYMENT", "mean"),
        prev_rate_down_mean=("RATE_DOWN_PAYMENT", "mean"),
        prev_term_mean=("CNT_PAYMENT", "mean"),
        prev_first_decision=("DAYS_DECISION", "min"),
        prev_decision_mean=("DAYS_DECISION", "mean"),
        prev_app_vs_credit_mean=("app_vs_credit", "mean"),
    ),
)
del prev

pos = read_table("POS_CASH_balance")
pos_g = agg_existing(
    pos,
    "SK_ID_CURR",
    dict(
        pos_rows=("SK_ID_PREV", "size"),
        pos_last_month=("MONTHS_BALANCE", "max"),
        pos_first_month=("MONTHS_BALANCE", "min"),
        pos_dpd_max=("SK_DPD", "max"),
        pos_dpd_mean=("SK_DPD", "mean"),
        pos_dpd_def_max=("SK_DPD_DEF", "max"),
        pos_dpd_def_mean=("SK_DPD_DEF", "mean"),
        pos_term_mean=("CNT_INSTALMENT", "mean"),
        pos_remaining_mean=("CNT_INSTALMENT_FUTURE", "mean"),
    ),
)
del pos

ccb = read_table("credit_card_balance")
if {"AMT_BALANCE", "AMT_CREDIT_LIMIT_ACTUAL"} <= set(ccb.columns):
    ccb["utilization"] = safe_div(ccb["AMT_BALANCE"], ccb["AMT_CREDIT_LIMIT_ACTUAL"])
ccb_g = agg_existing(
    ccb,
    "SK_ID_CURR",
    dict(
        ccb_rows=("SK_ID_PREV", "size"),
        ccb_last_month=("MONTHS_BALANCE", "max"),
        ccb_balance_mean=("AMT_BALANCE", "mean"),
        ccb_balance_max=("AMT_BALANCE", "max"),
        ccb_limit_mean=("AMT_CREDIT_LIMIT_ACTUAL", "mean"),
        ccb_utilization_mean=("utilization", "mean"),
        ccb_drawings_total=("AMT_DRAWINGS_CURRENT", "sum"),
        ccb_dpd_max=("SK_DPD", "max"),
        ccb_dpd_mean=("SK_DPD", "mean"),
        ccb_min_payment_mean=("AMT_PAYMENT_CURRENT", "mean"),
    ),
)
del ccb

ins = read_table("installments_payments")
amt_pay = pick(ins, "AMT_PAYMENT", "AMT_PAYMENT")
amt_ins = pick(ins, "AMT_INSTALMENT", "AMT_INSTALLMENT")
ins["pay_ratio"] = (
    safe_div(ins[amt_pay], ins[amt_ins]) if (amt_pay and amt_ins) else np.nan
)
ins["underpaid"] = (
    (ins[amt_pay] < ins[amt_ins]).astype("int8")
    if (amt_pay and amt_ins)
    else np.zeros(len(ins), dtype="int8")
)
day_pay = pick(ins, "DAYS_ENTRY_PAYMENT", "DAYS_PAYMENT")
day_due = pick(ins, "DAYS_INSTALMENT", "DAYS_INSTALLMENT")
ins["days_late"] = (ins[day_pay] - ins[day_due]) if (day_pay and day_due) else np.nan
ins_g = agg_existing(
    ins,
    "SK_ID_CURR",
    dict(
        ins_rows=("SK_ID_PREV", "size"),
        ins_pay_ratio_mean=("pay_ratio", "mean"),
        ins_pay_ratio_min=("pay_ratio", "min"),
        ins_late_mean=("days_late", "mean"),
        ins_late_max=("days_late", "max"),
        ins_underpaid_share=("underpaid", "mean"),
        ins_instalment_total=(amt_ins, "sum"),
        ins_paid_total=(amt_pay, "sum"),
    ),
)
del ins

X = app.drop(columns=["TARGET"]).copy()
for g in (bur_g, prev_g, pos_g, ccb_g, ins_g):
    X = X.merge(g, left_on="SK_ID_CURR", right_index=True, how="left")
X = X.drop(columns=["SK_ID_CURR"])

num_cols = [c for c in X.columns if pd.api.types.is_numeric_dtype(X[c])]
cat_cols = [c for c in X.columns if c not in num_cols]
for c in cat_cols:
    X[c] = X[c].astype(object)
X[num_cols] = X[num_cols].replace([np.inf, -np.inf], np.nan).astype("float32")


def make_model():
    num_pipe = Pipeline(
        [
            ("imp", SimpleImputer(strategy="median")),
            (
                "qt",
                QuantileTransformer(
                    n_quantiles=1000,
                    output_distribution="normal",
                    subsample=10000,
                    random_state=SEED,
                ),
            ),
        ]
    )
    cat_pipe = Pipeline(
        [
            ("imp", SimpleImputer(strategy="constant", fill_value="missing")),
            ("ohe", OneHotEncoder(handle_unknown="ignore")),
        ]
    )
    pre = ColumnTransformer(
        [("num", num_pipe, num_cols), ("cat", cat_pipe, cat_cols)], sparse_threshold=0.0
    )
    return Pipeline(
        [
            ("pre", pre),
            ("nys", Nystroem(kernel="rbf", n_components=600, random_state=SEED)),
            ("lr", LogisticRegression(C=1.0, max_iter=2000, solver="lbfgs")),
        ]
    )


skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
oof = np.zeros(X.shape[0], dtype="float64")
for fold, (tr_idx, va_idx) in enumerate(skf.split(X, y), 1):
    t = time.time()
    model = make_model()
    model.fit(X.iloc[tr_idx], y[tr_idx])
    proba = model.predict_proba(X.iloc[va_idx])[:, 1]
    oof[va_idx] = proba
    print(
        f"fold {fold}: auc = {roc_auc_score(y[va_idx], proba):.5f} "
        f"({time.time() - t:.1f}s)",
        flush=True,
    )

final_auc = roc_auc_score(y, oof)
print(f"Final Validation Score: {final_auc:.6f}")
