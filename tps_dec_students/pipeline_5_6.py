import os

# ---------------------------------------------------------------------------
# Protocol: use a single thread / core for everything.
# ---------------------------------------------------------------------------
for _var in (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
):
    os.environ[_var] = "1"

import warnings

warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import lightgbm as lgb
from sklearn.feature_selection import SelectFromModel
from sklearn.metrics import accuracy_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder
from settings import sample_rows

RANDOM_STATE = 42
N_SPLITS = 5

# ---------------------------------------------------------------------------
# Protocol step 1: load the training data; Id is dropped and never used.
# ---------------------------------------------------------------------------
df = sample_rows(pd.read_csv("./input/train.csv"))
df = df.drop(columns=["Id"])

# ---------------------------------------------------------------------------
# Protocol step 2: encode target to contiguous integers, classes from encoder.
# ---------------------------------------------------------------------------
le = LabelEncoder()
y = le.fit_transform(df["Cover_Type"].to_numpy())
n_classes = len(le.classes_)  # -> 6 for this data (values 1, 2, 3, 4, 6, 7)
assert n_classes == len(np.unique(y))

X_raw = df.drop(columns=["Cover_Type"])
n_rows = X_raw.shape[0]
del df


# ---------------------------------------------------------------------------
# Feature engineering: 96 new columns computed purely row by row (single-row
# sums / differences / products / guarded ratios / trigonometry / logs), so
# nothing is fitted across rows and no information can leak across folds.
# ---------------------------------------------------------------------------
def build_features(frame):
    f = {}

    elev = frame["Elevation"].to_numpy(dtype=np.float64)
    aspect = frame["Aspect"].to_numpy(dtype=np.float64)
    slope = frame["Slope"].to_numpy(dtype=np.float64)
    dh = frame["Horizontal_Distance_To_Hydrology"].to_numpy(dtype=np.float64)
    dv = frame["Vertical_Distance_To_Hydrology"].to_numpy(dtype=np.float64)
    dr = frame["Horizontal_Distance_To_Roadways"].to_numpy(dtype=np.float64)
    dfi = frame["Horizontal_Distance_To_Fire_Points"].to_numpy(dtype=np.float64)
    h9 = frame["Hillshade_9am"].to_numpy(dtype=np.float64)
    hn = frame["Hillshade_Noon"].to_numpy(dtype=np.float64)
    h3 = frame["Hillshade_3pm"].to_numpy(dtype=np.float64)

    soil_names = ["Soil_Type%d" % i for i in range(1, 41)]
    wild_names = ["Wilderness_Area%d" % i for i in range(1, 5)]
    soil = frame[soil_names].to_numpy(dtype=np.float64)
    wild = frame[wild_names].to_numpy(dtype=np.float64)
    soil_count = soil.sum(axis=1)
    wild_count = wild.sum(axis=1)
    soil_weighted = soil.dot(np.arange(1.0, 41.0))
    wild_weighted = wild.dot(np.arange(1.0, 5.0))
    soil_first = soil[:, :20].sum(axis=1)
    soil_second = soil[:, 20:].sum(axis=1)

    # --- family 1: distance geometry ------------------------------------
    dist_hydro = np.sqrt(dh * dh + dv * dv)  # Euclidean distance to water
    f["dist_hydro_euclid"] = dist_hydro
    f["dist_hydro_manhattan"] = np.abs(dh) + np.abs(dv)
    f["hydro_fire_sum"] = dh + dfi
    f["hydro_fire_diff"] = dh - dfi
    f["hydro_fire_prod"] = dh * dfi
    f["hydro_over_fire"] = dh / (1.0 + np.abs(dfi))
    f["fire_over_hydro"] = dfi / (1.0 + np.abs(dh))
    f["hydro_road_sum"] = dh + dr
    f["hydro_road_diff"] = dh - dr
    f["hydro_road_prod"] = dh * dr
    f["hydro_over_road"] = dh / (1.0 + np.abs(dr))
    f["road_over_hydro"] = dr / (1.0 + np.abs(dh))
    f["road_fire_sum"] = dr + dfi
    f["road_fire_diff"] = dr - dfi
    f["road_fire_prod"] = dr * dfi
    f["road_over_fire"] = dr / (1.0 + np.abs(dfi))
    f["fire_over_road"] = dfi / (1.0 + np.abs(dr))
    f["dist_mean3"] = (dh + dr + dfi) / 3.0
    f["dist_sum3"] = dh + dr + dfi
    f["slope_to_water"] = dv / (1.0 + np.abs(dh))
    f["abs_vert_hydro"] = np.abs(dv)
    f["euclid_minus_road"] = dist_hydro - dr
    f["euclid_over_road"] = dist_hydro / (1.0 + np.abs(dr))

    # --- family 2: elevation interactions / elevation minus scaled dists -
    f["elev_minus_road"] = elev - dr
    f["elev_minus_hydro"] = elev - dh
    f["elev_minus_fire"] = elev - dfi
    f["elev_minus_vert"] = elev - dv
    f["elev_plus_vert"] = elev + dv
    f["elev_minus_quarter_road"] = elev - 0.25 * dr
    f["elev_minus_half_hydro"] = elev - 0.5 * dh
    f["elev_minus_tenth_fire"] = elev - 0.1 * dfi
    f["elev_minus_euclid"] = elev - dist_hydro
    f["elev_times_slope"] = elev * slope
    f["elev_over_meandist"] = elev / (1.0 + np.abs(f["dist_mean3"]))
    f["elev_minus_scaled_all"] = elev - 0.2 * (dh + dr + dfi)

    # --- family 3: hillshade statistics ----------------------------------
    hs = np.vstack([h9, hn, h3])
    hs_mean = hs.mean(axis=0)
    hs_std = hs.std(axis=0)
    hs_min = hs.min(axis=0)
    hs_max = hs.max(axis=0)
    f["hs_mean"] = hs_mean
    f["hs_std"] = hs_std
    f["hs_range"] = hs_max - hs_min
    f["hs_min"] = hs_min
    f["hs_max"] = hs_max
    f["hs_sum"] = h9 + hn + h3
    f["hs_diff_9am_noon"] = h9 - hn
    f["hs_diff_noon_3pm"] = hn - h3
    f["hs_diff_9am_3pm"] = h9 - h3
    f["hs_prod_9am_noon"] = h9 * hn
    f["hs_prod_noon_3pm"] = hn * h3
    f["hs_prod_9am_3pm"] = h9 * h3
    f["hs_range_over_slope"] = (hs_max - hs_min) / (1.0 + np.abs(slope))
    f["hs_mean_times_slope"] = hs_mean * slope

    # --- family 4: aspect / slope trigonometry and interactions ----------
    asp_rad = np.deg2rad(aspect)
    slo_rad = np.deg2rad(np.clip(slope, -89.0, 89.0))
    sin_asp = np.sin(asp_rad)
    cos_asp = np.cos(asp_rad)
    sin_slo = np.sin(slo_rad)
    cos_slo = np.cos(slo_rad)
    f["sin_aspect"] = sin_asp
    f["cos_aspect"] = cos_asp
    f["sin_slope"] = sin_slo
    f["cos_slope"] = cos_slo
    f["tan_slope"] = np.tan(slo_rad)
    f["northness"] = cos_asp * sin_slo
    f["eastness"] = sin_asp * sin_slo
    f["northness_x_slope"] = cos_asp * slope
    f["eastness_x_slope"] = sin_asp * slope
    f["aspect_times_slope"] = aspect * slope
    f["slope_over_aspect"] = slope / (1.0 + np.abs(aspect))
    f["aspect_over_slope"] = aspect / (1.0 + np.abs(slope))
    f["hs3pm_x_sin_aspect"] = h3 * sin_asp
    f["hs3pm_x_cos_aspect"] = h3 * cos_asp
    f["hs9am_x_cos_aspect"] = h9 * cos_asp
    f["hsnoon_x_sin_aspect"] = hn * sin_asp
    f["hsnoon_times_cos_slope"] = hn * cos_slo

    # --- family 5: soil / wilderness one-hot aggregates -------------------
    f["soil_count"] = soil_count
    f["wild_count"] = wild_count
    f["soil_weighted_index"] = soil_weighted
    f["wild_weighted_index"] = wild_weighted
    f["soil_first_half"] = soil_first
    f["soil_second_half"] = soil_second
    f["soil_half_diff"] = soil_first - soil_second
    f["elev_x_soil_count"] = elev * soil_count
    f["elev_x_wild_count"] = elev * wild_count
    f["wild_x_soil"] = wild_count * soil_count
    f["elev_minus_soil_weighted"] = elev - 10.0 * soil_weighted
    f["elev_x_wild_weighted"] = elev * wild_weighted
    f["hydro_x_soil_count"] = dh * soil_count
    f["road_x_wild_count"] = dr * wild_count
    f["slope_x_soil_count"] = slope * soil_count
    f["hs_mean_x_soil_count"] = hs_mean * soil_count

    # --- family 6: squares and (signed) logs of the distances -------------
    f["elev_sq"] = elev * elev
    f["slope_sq"] = slope * slope
    f["hydro_sq"] = dh * dh
    f["vert_hydro_sq"] = dv * dv
    f["road_sq"] = dr * dr
    f["fire_sq"] = dfi * dfi
    f["slog_hydro"] = np.sign(dh) * np.log1p(np.abs(dh))
    f["slog_vert_hydro"] = np.sign(dv) * np.log1p(np.abs(dv))
    f["slog_road"] = np.sign(dr) * np.log1p(np.abs(dr))
    f["slog_fire"] = np.sign(dfi) * np.log1p(np.abs(dfi))
    f["log_euclid_hydro"] = np.log1p(dist_hydro)
    f["log_road"] = np.log1p(np.abs(dr))
    f["log_fire"] = np.log1p(np.abs(dfi))
    f["slog_mean_dist"] = np.sign(f["dist_mean3"]) * np.log1p(np.abs(f["dist_mean3"]))

    return f


feat_dict = build_features(X_raw)
new_names = sorted(feat_dict.keys())
eng = np.empty((n_rows, len(new_names)), dtype=np.float32)
for j, name in enumerate(new_names):
    eng[:, j] = feat_dict[name]

orig = X_raw.to_numpy(dtype=np.float32)
del X_raw, feat_dict

X_all = np.concatenate([orig, eng], axis=1)
del orig, eng

# Protocol: no NaN / +/- inf anywhere in the feature matrix; replace by 0.
non_finite = ~np.isfinite(X_all)
if non_finite.any():
    X_all[non_finite] = 0.0
del non_finite

# ---------------------------------------------------------------------------
# Fixed model: one feature-selection step in front of one fixed classifier.
# IMPROVEMENT (only the selection step and its size changed): replace the
# univariate SelectKBest(f_classif, k=60) filter with a model-based
# SelectFromModel step that fits a fixed small LightGBM tree model (40
# boosting rounds, gain-based importances, single thread, fixed seed, no
# early stopping) on the training fold and keeps the features whose gain
# importance is at least the median importance, i.e. roughly the top half of
# the 150 columns. Gain-based selection is multivariate and aligned with the
# downstream boosted-tree classifier, so it keeps interaction and one-hot
# soil/wilderness features that a univariate F-test may rank too low, while
# still trimming redundant columns. The selector lives inside the Pipeline,
# so it is fitted on the training fold of each split only (no leakage).
# ---------------------------------------------------------------------------
selector = SelectFromModel(
    estimator=lgb.LGBMClassifier(
        n_estimators=40,  # fixed small number of boosting rounds
        learning_rate=0.15,
        num_leaves=31,
        max_depth=-1,
        min_child_samples=20,
        subsample=1.0,
        subsample_freq=0,
        colsample_bytree=1.0,
        reg_alpha=0.0,
        reg_lambda=0.0,
        random_state=RANDOM_STATE,
        n_jobs=1,
        verbose=-1,
        importance_type="gain",
    ),
    threshold="median",
)

clf = lgb.LGBMClassifier(
    n_estimators=50,  # fixed number of boosting rounds
    learning_rate=0.15,
    num_leaves=31,
    max_depth=-1,
    min_child_samples=20,
    subsample=1.0,
    subsample_freq=0,
    colsample_bytree=1.0,
    reg_alpha=0.0,
    reg_lambda=0.0,
    random_state=RANDOM_STATE,
    n_jobs=1,
    verbose=-1,
)

pipe = Pipeline(
    [
        ("select", selector),
        ("clf", clf),
    ]
)

# ---------------------------------------------------------------------------
# Protocol steps 3-5: stratified 5-fold CV, pooled out-of-fold accuracy.
# ---------------------------------------------------------------------------
skf = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=RANDOM_STATE)
oof = np.full(n_rows, -1, dtype=np.int64)

for train_idx, valid_idx in skf.split(X_all, y):
    pipe.fit(X_all[train_idx], y[train_idx])
    oof[valid_idx] = pipe.predict(X_all[valid_idx])

accuracy = accuracy_score(y, oof)
print("Final Validation Score: %.6f" % accuracy)
