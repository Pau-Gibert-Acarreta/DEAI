from settings import DATA_ROOT, SAMPLE_FRACTION, SAMPLE_SEED
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from scipy import sparse
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, QuantileTransformer

np.random.seed(42)
torch.manual_seed(42)
torch.set_num_threads(1)


LAKE = DATA_ROOT / "lake" / "full"
app = pd.read_parquet(LAKE / "application_train")
if SAMPLE_FRACTION < 1:
    app = app.sample(frac=SAMPLE_FRACTION, random_state=SAMPLE_SEED).reset_index(drop=True)
applicant_ids = set(app["SK_ID_CURR"])


def read_filtered(table):
    df = pd.read_parquet(LAKE / table)
    return df[df["SK_ID_CURR"].isin(applicant_ids)]


bureau = read_filtered("bureau")
prev = read_filtered("previous_application")
pos = read_filtered("POS_CASH_balance")
cc = read_filtered("credit_card_balance")
inst = read_filtered("installments_payments")

bureau_bal = pd.read_parquet(LAKE / "bureau_balance")
bureau_bal = bureau_bal[bureau_bal["SK_ID_BUREAU"].isin(set(bureau["SK_ID_BUREAU"]))]

bb = bureau_bal.copy()
smap = {"0": 0, "1": 1, "2": 2, "3": 3, "4": 4, "5": 5, "C": -1, "X": -1}
code = bb["STATUS"].astype(str)
bb["STATUS_CODE"] = code.map(smap).fillna(-1).astype("int8")
bb["IS_C"] = (code == "C").astype("int8")
bb["IS_BAD"] = (bb["STATUS_CODE"] >= 1).astype("int8")
bb_agg = bb.groupby("SK_ID_BUREAU").agg(
    BB_MONTHS=("MONTHS_BALANCE", "size"),
    BB_MONTHS_MIN=("MONTHS_BALANCE", "min"),
    BB_MONTHS_MAX=("MONTHS_BALANCE", "max"),
    BB_STATUS_MAX=("STATUS_CODE", "max"),
    BB_STATUS_MEAN=("STATUS_CODE", "mean"),
    BB_C_SHARE=("IS_C", "mean"),
    BB_BAD_SHARE=("IS_BAD", "mean"),
)

bur = bureau.copy()
bur["DEBT_CREDIT"] = bur["AMT_CREDIT_SUM_DEBT"] / bur["AMT_CREDIT_SUM"].replace(
    0, np.nan
)
bur["OVERDUE_CREDIT"] = bur["AMT_CREDIT_SUM_OVERDUE"] / bur["AMT_CREDIT_SUM"].replace(
    0, np.nan
)
bur["IS_ACTIVE"] = (bur["CREDIT_ACTIVE"] == "Active").astype("int8")
bur["IS_BADDEBT"] = bur["CREDIT_ACTIVE"].isin(["Bad debt", "Sold"]).astype("int8")
bur = bur.merge(bb_agg, on="SK_ID_BUREAU", how="left")
bur_agg = bur.groupby("SK_ID_CURR").agg(
    BUR_CNT=("SK_ID_BUREAU", "size"),
    BUR_ACTIVE_CNT=("IS_ACTIVE", "sum"),
    BUR_ACTIVE_SHARE=("IS_ACTIVE", "mean"),
    BUR_BADDEBT_SHARE=("IS_BADDEBT", "mean"),
    BUR_DAYS_CREDIT_MIN=("DAYS_CREDIT", "min"),
    BUR_DAYS_CREDIT_MEAN=("DAYS_CREDIT", "mean"),
    BUR_CREDIT_SUM_MEAN=("AMT_CREDIT_SUM", "mean"),
    BUR_CREDIT_SUM_MAX=("AMT_CREDIT_SUM", "max"),
    BUR_CREDIT_SUM_SUM=("AMT_CREDIT_SUM", "sum"),
    BUR_DEBT_SUM=("AMT_CREDIT_SUM_DEBT", "sum"),
    BUR_DEBT_MEAN=("AMT_CREDIT_SUM_DEBT", "mean"),
    BUR_OVERDUE_MAX=("AMT_CREDIT_SUM_OVERDUE", "max"),
    BUR_OVERDUE_MEAN=("AMT_CREDIT_SUM_OVERDUE", "mean"),
    BUR_DAY_OVERDUE_MAX=("CREDIT_DAY_OVERDUE", "max"),
    BUR_PROLONG_SUM=("CNT_CREDIT_PROLONG", "sum"),
    BUR_ENDDATE_FACT_MEAN=("DAYS_ENDDATE_FACT", "mean"),
    BUR_DEBT_CREDIT_MEAN=("DEBT_CREDIT", "mean"),
    BUR_OVERDUE_CREDIT_MAX=("OVERDUE_CREDIT", "max"),
    BUR_BB_MONTHS_SUM=("BB_MONTHS", "sum"),
    BUR_BB_STATUS_MAX_MEAN=("BB_STATUS_MAX", "mean"),
    BUR_BB_BAD_SHARE_MEAN=("BB_BAD_SHARE", "mean"),
    BUR_BB_C_SHARE_MEAN=("BB_C_SHARE", "mean"),
)

pv = prev.copy()
pv["APPROVED"] = (pv["NAME_CONTRACT_STATUS"] == "Approved").astype("int8")
pv["REFUSED"] = (pv["NAME_CONTRACT_STATUS"] == "Refused").astype("int8")
pv["CANCELED"] = (pv["NAME_CONTRACT_STATUS"] == "Canceled").astype("int8")
pv["CREDIT_APP_RATIO"] = pv["AMT_CREDIT"] / pv["AMT_APPLICATION"].replace(0, np.nan)
pv["GOODS_CREDIT_DIFF"] = pv["AMT_GOODS_PRICE"] - pv["AMT_CREDIT"]
pv["DOWN_RATE"] = pv["AMT_DOWN_PAYMENT"] / pv["AMT_CREDIT"].replace(0, np.nan)
prev_agg = pv.groupby("SK_ID_CURR").agg(
    PREV_CNT=("SK_ID_PREV", "size"),
    PREV_APPROVED_SUM=("APPROVED", "sum"),
    PREV_APPROVED_SHARE=("APPROVED", "mean"),
    PREV_REFUSED_SHARE=("REFUSED", "mean"),
    PREV_CANCELED_SHARE=("CANCELED", "mean"),
    PREV_AMT_APP_MEAN=("AMT_APPLICATION", "mean"),
    PREV_AMT_CREDIT_MEAN=("AMT_CREDIT", "mean"),
    PREV_AMT_CREDIT_MAX=("AMT_CREDIT", "max"),
    PREV_AMT_CREDIT_SUM=("AMT_CREDIT", "sum"),
    PREV_CREDIT_APP_RATIO_MEAN=("CREDIT_APP_RATIO", "mean"),
    PREV_GOODS_CREDIT_DIFF_MEAN=("GOODS_CREDIT_DIFF", "mean"),
    PREV_DOWN_RATE_MEAN=("DOWN_RATE", "mean"),
    PREV_DAYS_DECISION_MIN=("DAYS_DECISION", "min"),
    PREV_DAYS_DECISION_MEAN=("DAYS_DECISION", "mean"),
    PREV_CNT_PAYMENT_MEAN=("CNT_PAYMENT", "mean"),
    PREV_HOUR_MEAN=("HOUR_APPR_PROCESS_START", "mean"),
)

pc = pos.copy()
pc["IS_ACTIVE"] = (pc["NAME_CONTRACT_STATUS"] == "Active").astype("int8")
pc["DPD_FLAG"] = (pc["SK_DPD"] > 0).astype("int8")
pos_agg = pc.groupby("SK_ID_CURR").agg(
    POS_CNT=("SK_ID_PREV", "size"),
    POS_ACTIVE_SHARE=("IS_ACTIVE", "mean"),
    POS_MONTHS_MIN=("MONTHS_BALANCE", "min"),
    POS_MONTHS_MAX=("MONTHS_BALANCE", "max"),
    POS_INSTALMENT_MEAN=("CNT_INSTALMENT", "mean"),
    POS_INSTALMENT_MAX=("CNT_INSTALMENT", "max"),
    POS_INSTALMENT_FUTURE_MEAN=("CNT_INSTALMENT_FUTURE", "mean"),
    POS_INSTALMENT_FUTURE_MAX=("CNT_INSTALMENT_FUTURE", "max"),
    POS_DPD_MAX=("SK_DPD", "max"),
    POS_DPD_MEAN=("SK_DPD", "mean"),
    POS_DPD_DEF_MAX=("SK_DPD_DEF", "max"),
    POS_DPD_DEF_MEAN=("SK_DPD_DEF", "mean"),
    POS_DPD_SHARE=("DPD_FLAG", "mean"),
)

cb = cc.copy()
cb["UTIL"] = cb["AMT_BALANCE"] / cb["AMT_CREDIT_LIMIT_ACTUAL"].replace(0, np.nan)
cb["PAY_LIMIT_RATIO"] = cb["AMT_PAYMENT_CURRENT"] / cb[
    "AMT_CREDIT_LIMIT_ACTUAL"
].replace(0, np.nan)
cc_agg = cb.groupby("SK_ID_CURR").agg(
    CC_CNT=("SK_ID_PREV", "size"),
    CC_MONTHS=("MONTHS_BALANCE", "size"),
    CC_MONTHS_MIN=("MONTHS_BALANCE", "min"),
    CC_MONTHS_MAX=("MONTHS_BALANCE", "max"),
    CC_BALANCE_MEAN=("AMT_BALANCE", "mean"),
    CC_BALANCE_MAX=("AMT_BALANCE", "max"),
    CC_LIMIT_MEAN=("AMT_CREDIT_LIMIT_ACTUAL", "mean"),
    CC_LIMIT_MAX=("AMT_CREDIT_LIMIT_ACTUAL", "max"),
    CC_UTIL_MEAN=("UTIL", "mean"),
    CC_UTIL_MAX=("UTIL", "max"),
    CC_DPD_MAX=("SK_DPD", "max"),
    CC_DPD_MEAN=("SK_DPD", "mean"),
    CC_DPD_DEF_MAX=("SK_DPD_DEF", "max"),
    CC_DPD_DEF_MEAN=("SK_DPD_DEF", "mean"),
    CC_DRAWINGS_MEAN=("AMT_DRAWINGS_CURRENT", "mean"),
    CC_DRAWINGS_SUM=("AMT_DRAWINGS_CURRENT", "sum"),
    CC_PAYMENT_MEAN=("AMT_PAYMENT_CURRENT", "mean"),
    CC_PAYMENT_TOTAL_MEAN=("AMT_PAYMENT_TOTAL_CURRENT", "mean"),
    CC_CNT_DRAWINGS_MEAN=("CNT_DRAWINGS_CURRENT", "mean"),
    CC_PAY_LIMIT_MEAN=("PAY_LIMIT_RATIO", "mean"),
    CC_RECEIVABLE_MEAN=("AMT_TOTAL_RECEIVABLE", "mean"),
)

ip = inst.copy()
ip["PAY_RATIO"] = ip["AMT_PAYMENT"] / ip["AMT_INSTALMENT"].replace(0, np.nan)
lag = ip["DAYS_ENTRY_PAYMENT"] - ip["DAYS_INSTALMENT"]
ip["DAYS_LATE"] = lag.clip(lower=0)
ip["DAYS_EARLY"] = (-lag).clip(lower=0)
ip["IS_LATE"] = (lag > 0).astype("int8")
ip["UNDERPAID"] = (ip["PAY_RATIO"] < 0.9).fillna(False).astype("int8")
inst_agg = ip.groupby("SK_ID_CURR").agg(
    INST_CNT=("SK_ID_PREV", "size"),
    INST_AMT_INSTALMENT_SUM=("AMT_INSTALMENT", "sum"),
    INST_AMT_PAYMENT_SUM=("AMT_PAYMENT", "sum"),
    INST_PAY_RATIO_MEAN=("PAY_RATIO", "mean"),
    INST_PAY_RATIO_MIN=("PAY_RATIO", "min"),
    INST_PAY_RATIO_MAX=("PAY_RATIO", "max"),
    INST_DAYS_LATE_MEAN=("DAYS_LATE", "mean"),
    INST_DAYS_LATE_MAX=("DAYS_LATE", "max"),
    INST_DAYS_EARLY_MEAN=("DAYS_EARLY", "mean"),
    INST_LATE_SHARE=("IS_LATE", "mean"),
    INST_UNDERPAID_SHARE=("UNDERPAID", "mean"),
)

A = app.copy()
income = A["AMT_INCOME_TOTAL"].replace(0, np.nan)
A["CREDIT_INCOME_RATIO"] = A["AMT_CREDIT"] / income
A["ANNUITY_INCOME_RATIO"] = A["AMT_ANNUITY"] / income
A["ANNUITY_CREDIT_RATIO"] = A["AMT_ANNUITY"] / A["AMT_CREDIT"].replace(0, np.nan)
A["CREDIT_GOODS_RATIO"] = A["AMT_CREDIT"] / A["AMT_GOODS_PRICE"].replace(0, np.nan)
A["ANNUITY_LENGTH"] = A["AMT_CREDIT"] / A["AMT_ANNUITY"].replace(0, np.nan)
A["INCOME_PER_PERSON"] = income / A["CNT_FAM_MEMBERS"].replace(0, np.nan)
A["EMPLOY_BIRTH_RATIO"] = A["DAYS_EMPLOYED"] / A["DAYS_BIRTH"].replace(0, np.nan)
A["EMPLOY_ANOMALY"] = (A["DAYS_EMPLOYED"] == 365243).astype("int8")
ext = A[["EXT_SOURCE_1", "EXT_SOURCE_2", "EXT_SOURCE_3"]]
A["EXT_MEAN"] = ext.mean(axis=1)
A["EXT_STD"] = ext.std(axis=1)
A["EXT_MIN"] = ext.min(axis=1)
A["EXT_MAX"] = ext.max(axis=1)
A["EXT_PROD"] = ext.prod(axis=1)
doc_cols = [c for c in A.columns if c.startswith("FLAG_DOCUMENT_")]
A["DOC_SUM"] = A[doc_cols].sum(axis=1)
req_cols = [c for c in A.columns if c.startswith("AMT_REQ_CREDIT_BUREAU")]
A["REQ_BUREAU_SUM"] = A[req_cols].sum(axis=1)

X = A.drop(columns=["TARGET"])
for agg_df in (bur_agg, prev_agg, pos_agg, cc_agg, inst_agg):
    X = X.merge(agg_df, left_on="SK_ID_CURR", right_index=True, how="left")
X = X.drop(columns=["SK_ID_CURR"])
X = X.replace([np.inf, -np.inf], np.nan).reset_index(drop=True)
y = app["TARGET"].to_numpy(dtype=np.int64)

num_cols = list(X.select_dtypes(include=[np.number]).columns)
cat_cols = [c for c in X.columns if c not in num_cols]
for c in cat_cols:
    X[c] = X[c].astype(str)



class TorchMLPClassifier(BaseEstimator, ClassifierMixin):
    """Deterministic PyTorch MLP with a sklearn-style predict_proba interface."""

    def __init__(
        self,
        hidden=(512, 256, 128),
        dropout=0.15,
        epochs=15,
        batch_size=512,
        lr=2e-3,
        weight_decay=1e-5,
        seed=42,
    ):
        self.hidden = hidden
        self.dropout = dropout
        self.epochs = epochs
        self.batch_size = batch_size
        self.lr = lr
        self.weight_decay = weight_decay
        self.seed = seed

    def fit(self, X, y):
        X = np.asarray(X, dtype=np.float32)
        y = np.asarray(y, dtype=np.float32)
        torch.manual_seed(self.seed)
        layers, prev = [], X.shape[1]
        for h in self.hidden:
            layers += [
                nn.Linear(prev, h),
                nn.BatchNorm1d(h),
                nn.ReLU(),
                nn.Dropout(self.dropout),
            ]
            prev = h
        layers.append(nn.Linear(prev, 1))
        self.model_ = nn.Sequential(*layers)
        n_pos = max(float((y == 1).sum()), 1.0)
        n_neg = float((y == 0).sum())
        pos_w = torch.tensor([np.sqrt(n_neg / n_pos)], dtype=torch.float32)
        crit = nn.BCEWithLogitsLoss(pos_weight=pos_w)
        opt = torch.optim.Adam(
            self.model_.parameters(), lr=self.lr, weight_decay=self.weight_decay
        )
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=self.epochs)
        Xt = torch.from_numpy(X)
        yt = torch.from_numpy(y)
        rng = np.random.RandomState(self.seed)
        n = Xt.shape[0]
        self.model_.train()
        for _ep in range(self.epochs):
            order = rng.permutation(n)
            for s in range(0, n, self.batch_size):
                b = order[s : s + self.batch_size]
                if b.shape[0] < 8:
                    continue
                opt.zero_grad()
                out = self.model_(Xt[b]).squeeze(-1)
                loss = crit(out, yt[b])
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.model_.parameters(), 5.0)
                opt.step()
            sched.step()
        return self

    def predict_proba(self, X):
        X = np.asarray(X, dtype=np.float32)
        self.model_.eval()
        out = []
        with torch.no_grad():
            for s in range(0, X.shape[0], 4096):
                logits = self.model_(torch.from_numpy(X[s : s + 4096])).squeeze(-1)
                out.append(torch.sigmoid(logits).numpy())
        p = np.concatenate(out)
        return np.column_stack([1.0 - p, p])


skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
oof = np.zeros(len(X), dtype=np.float64)
for fold, (tr, te) in enumerate(skf.split(X, y)):
    pre = ColumnTransformer(
        [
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
                num_cols,
            ),
            ("cat", OneHotEncoder(handle_unknown="ignore"), cat_cols),
        ]
    )
    Xtr = pre.fit_transform(X.iloc[tr])
    Xte = pre.transform(X.iloc[te])
    if sparse.issparse(Xtr):
        Xtr = Xtr.toarray()
    if sparse.issparse(Xte):
        Xte = Xte.toarray()
    clf = TorchMLPClassifier()
    clf.fit(Xtr, y[tr])
    p = clf.predict_proba(Xte)[:, 1]
    oof[te] = p
    print(
        f"fold {fold}: auc = {roc_auc_score(y[te], p):.6f} "
        f"(net input dim {Xtr.shape[1]})",
        flush=True,
    )

auc = roc_auc_score(y, oof)
print(f"Final Validation Score: {auc:.6f}")
