import os

# Force single-threaded execution (must be set before importing numpy/sklearn).
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"

import warnings

warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import accuracy_score
from sklearn.ensemble import (
    ExtraTreesClassifier,
    HistGradientBoostingClassifier,
    RandomForestClassifier,
)
from settings import sample_rows

RANDOM_STATE = 42

# =====================================================================
# 1) Load data (train only). Id is dropped and never used as a feature.
# =====================================================================
df = sample_rows(pd.read_csv("./input/train.csv"))
df = df.drop(columns=["Id"])

# Columns that are constant in the provided training data carry no signal.
CONSTANT_COLS = ["Soil_Type7", "Soil_Type15"]
df = df.drop(columns=[c for c in CONSTANT_COLS if c in df.columns])

# =====================================================================
# 2) Encode the target to contiguous integers 0..K-1 (K = 6 here).
# =====================================================================
le = LabelEncoder()
y = le.fit_transform(df["Cover_Type"].to_numpy())
n_classes = len(le.classes_)  # 6 for this data (values 1,2,3,4,6,7)

# =====================================================================
# 3) Feature engineering.
#    Every feature below is a function of a single row (sums, diffs,
#    products, guarded ratios, trig, logs of row values), so it can be
#    computed on the full data without any leakage. Nothing here is
#    fitted on the data.
# =====================================================================
elev = df["Elevation"].to_numpy(dtype=np.float64)
aspect = df["Aspect"].to_numpy(dtype=np.float64)
slope = df["Slope"].to_numpy(dtype=np.float64)
hh = df["Horizontal_Distance_To_Hydrology"].to_numpy(dtype=np.float64)
vh = df["Vertical_Distance_To_Hydrology"].to_numpy(dtype=np.float64)
hr = df["Horizontal_Distance_To_Roadways"].to_numpy(dtype=np.float64)
hf = df["Horizontal_Distance_To_Fire_Points"].to_numpy(dtype=np.float64)
hs9 = df["Hillshade_9am"].to_numpy(dtype=np.float64)
hsn = df["Hillshade_Noon"].to_numpy(dtype=np.float64)
hs3 = df["Hillshade_3pm"].to_numpy(dtype=np.float64)

fe = {}

# Step 1: hydrology geometry ------------------------------------------
fe["FE_hydro_euclid"] = np.sqrt(hh * hh + vh * vh)
fe["FE_hydro_diff"] = hh - vh
fe["FE_hydro_sum"] = hh + vh
fe["FE_elev_minus_vh"] = elev - vh
fe["FE_elev_minus_hh"] = elev - hh
fe["FE_vh_over_hh"] = vh / (1.0 + np.abs(hh))  # guarded division
fe["FE_log_hydro_euclid"] = np.log1p(np.maximum(fe["FE_hydro_euclid"], 0.0))

# Step 2: combinations of the three horizontal distances ---------------
fe["FE_dist_sum_all"] = hh + hr + hf
fe["FE_dist_mean_all"] = fe["FE_dist_sum_all"] / 3.0
fe["FE_road_plus_fire"] = hr + hf
fe["FE_road_minus_fire"] = hr - hf
fe["FE_hydro_plus_road"] = hh + hr
fe["FE_hydro_minus_road"] = hh - hr
fe["FE_hydro_plus_fire"] = hh + hf
fe["FE_hydro_minus_fire"] = hh - hf

# Step 3: hillshade family ---------------------------------------------
hs = np.stack([hs9, hsn, hs3], axis=1)
fe["FE_hillshade_mean"] = hs.mean(axis=1)
fe["FE_hillshade_sum"] = hs.sum(axis=1)
fe["FE_hillshade_range"] = hs3 - hs9
fe["FE_hillshade_9am_minus_noon"] = hs9 - hsn
fe["FE_hillshade_noon_minus_3pm"] = hsn - hs3
fe["FE_hillshade_std"] = hs.std(axis=1)
fe["FE_hillshade_min"] = hs.min(axis=1)
fe["FE_hillshade_max"] = hs.max(axis=1)

# Step 4: aspect trigonometry and slope interactions --------------------
aspect_rad = np.radians(aspect)
sin_a = np.sin(aspect_rad)
cos_a = np.cos(aspect_rad)
fe["FE_sin_aspect"] = sin_a
fe["FE_cos_aspect"] = cos_a
fe["FE_slope_x_sin_aspect"] = slope * sin_a
fe["FE_slope_x_cos_aspect"] = slope * cos_a
fe["FE_elev_x_slope"] = elev * slope
fe["FE_slope_x_hydro_euclid"] = slope * fe["FE_hydro_euclid"]

# Step 5: soil / wilderness aggregates (row-wise only) -------------------
soil_cols = [c for c in df.columns if c.startswith("Soil_Type")]
soil_cols = sorted(soil_cols, key=lambda c: int(c.split("Type")[1]))
soil_mat = df[soil_cols].to_numpy(dtype=np.float64)
soil_numbers = np.array([int(c.split("Type")[1]) for c in soil_cols], dtype=np.float64)
fe["FE_soil_sum"] = soil_mat.sum(axis=1)
fe["FE_soil_weighted_index"] = soil_mat @ soil_numbers
half = len(soil_cols) // 2
fe["FE_soil_low_half"] = soil_mat[:, :half].sum(axis=1)
fe["FE_soil_high_half"] = soil_mat[:, half:].sum(axis=1)
wa_cols = [c for c in df.columns if c.startswith("Wilderness_Area")]
for wa in wa_cols:
    fe["FE_" + wa + "_x_elev"] = df[wa].to_numpy(dtype=np.float64) * elev

# Step 6: guarded ratios --------------------------------------------------
fe["FE_elev_over_road"] = elev / (1.0 + np.abs(hr))
fe["FE_elev_over_fire"] = elev / (1.0 + np.abs(hf))
fe["FE_slope_over_elev"] = slope / (1.0 + np.abs(elev))
fe["FE_hydro_over_fire"] = hh / (1.0 + np.abs(hf))
fe["FE_fire_over_road"] = hf / (1.0 + np.abs(hr))
fe["FE_vh_over_slope"] = vh / (1.0 + np.abs(slope))

# Step 7: log / signed-log transforms --------------------------------------
fe["FE_log_elevation"] = np.log1p(np.maximum(elev, 0.0))
fe["FE_log_hhydro"] = np.log1p(np.maximum(hh, 0.0))
fe["FE_log_road"] = np.log1p(np.maximum(hr, 0.0))
fe["FE_log_fire"] = np.log1p(np.maximum(hf, 0.0))
fe["FE_signed_log_vh"] = np.sign(vh) * np.log1p(np.abs(vh))

# attach the engineered features to the dataframe
for name, values in fe.items():
    df[name] = values

feature_cols = [c for c in df.columns if c != "Cover_Type"]
X = df[feature_cols].to_numpy(dtype=np.float32)
# Final safety pass: no NaN or infinite values are allowed anywhere.
X = np.nan_to_num(X, copy=False, nan=0.0, posinf=0.0, neginf=0.0)


# =====================================================================
# 4) Fixed soft-voting ensemble: weights are fixed constants, never
#    tuned or fitted on any validation data.
#    IMPROVEMENT (single change): a sixth member is added to the
#    ensemble -- a fourth HistGradientBoostingClassifier configured
#    as a compact, regularized, medium-speed booster (45 fixed
#    iterations, learning rate 0.12, only 20 leaves,
#    min_samples_leaf 40, 64 histogram bins, no early stopping) with
#    the same fixed weight 4.0. ExtraTrees, RandomForest and the three
#    existing HistGradientBoosting members (25 iterations / lr 0.25 /
#    31 leaves, 50 iterations / lr 0.1 / 15 leaves and 40 iterations /
#    lr 0.12 / 63 leaves / min_samples_leaf 20) are kept exactly as
#    they were, and all weights stay fixed.
# =====================================================================
def build_members():
    return [
        (
            "extra_trees",
            4.0,
            ExtraTreesClassifier(
                n_estimators=50, max_depth=16, random_state=RANDOM_STATE, n_jobs=1
            ),
        ),
        (
            "random_forest",
            4.0,
            RandomForestClassifier(
                n_estimators=25, max_depth=14, random_state=RANDOM_STATE, n_jobs=1
            ),
        ),
        (
            "hist_gb",
            4.0,
            HistGradientBoostingClassifier(
                max_iter=25,
                learning_rate=0.25,
                max_leaf_nodes=31,
                max_bins=128,
                l2_regularization=1.0,
                early_stopping=False,
                random_state=RANDOM_STATE,
            ),
        ),
        (
            "hist_gb_long",
            4.0,
            HistGradientBoostingClassifier(
                max_iter=50,
                learning_rate=0.1,
                max_leaf_nodes=15,
                max_bins=64,
                l2_regularization=1.0,
                early_stopping=False,
                random_state=RANDOM_STATE,
            ),
        ),
        (
            "hist_gb_deep",
            4.0,
            HistGradientBoostingClassifier(
                max_iter=40,
                learning_rate=0.12,
                max_leaf_nodes=63,
                min_samples_leaf=20,
                max_bins=64,
                l2_regularization=1.0,
                early_stopping=False,
                random_state=RANDOM_STATE,
            ),
        ),
        (
            "hist_gb_compact",
            4.0,
            HistGradientBoostingClassifier(
                max_iter=45,
                learning_rate=0.12,
                max_leaf_nodes=20,
                min_samples_leaf=40,
                max_bins=64,
                l2_regularization=1.0,
                early_stopping=False,
                random_state=RANDOM_STATE,
            ),
        ),
    ]


# =====================================================================
# 5) Stratified 5-fold CV -> pooled out-of-fold accuracy.
# =====================================================================
skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
oof_proba = np.zeros((X.shape[0], n_classes), dtype=np.float64)

for tr_idx, va_idx in skf.split(X, y):
    X_tr, X_va = X[tr_idx], X[va_idx]
    y_tr = y[tr_idx]

    weighted = np.zeros((va_idx.shape[0], n_classes), dtype=np.float64)
    w_sum = 0.0
    for name, weight, model in build_members():
        model.fit(X_tr, y_tr)  # train on training fold only
        p = model.predict_proba(X_va)  # predict the held-out fold
        aligned = np.zeros((va_idx.shape[0], n_classes), dtype=np.float64)
        for j, cls in enumerate(model.classes_):
            aligned[:, int(cls)] = p[:, j]
        weighted += weight * aligned
        w_sum += weight

    oof_proba[va_idx] = weighted / w_sum

y_pred = oof_proba.argmax(axis=1)
accuracy = accuracy_score(y, y_pred)
print(f"Final Validation Score: {accuracy:.6f}")