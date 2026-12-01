import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score
from settings import sample_rows
from itertools import combinations
import warnings

warnings.filterwarnings("ignore")


# Feature engineering: create new features
def engineer_features(X):
    X_fe = X.copy()

    # 1. Euclidean distance to hydrology
    X_fe["Hydro_Euclidean"] = np.sqrt(
        X_fe["Horizontal_Distance_To_Hydrology"] ** 2
        + X_fe["Vertical_Distance_To_Hydrology"] ** 2
    )

    # 2. Sum of horizontal distances
    X_fe["Horizontal_Dist_Total"] = (
        X_fe["Horizontal_Distance_To_Hydrology"]
        + X_fe["Horizontal_Distance_To_Roadways"]
        + X_fe["Horizontal_Distance_To_Fire_Points"]
    )

    # 3. Difference between road and fire distances
    X_fe["Road_Fire_Diff"] = (
        X_fe["Horizontal_Distance_To_Roadways"]
        - X_fe["Horizontal_Distance_To_Fire_Points"]
    )

    # 4. Mean of hillshade values
    hillshade_cols = ["Hillshade_9am", "Hillshade_Noon", "Hillshade_3pm"]
    X_fe["Hillshade_Mean"] = X_fe[hillshade_cols].mean(axis=1)

    # 5. Range of hillshade values
    X_fe["Hillshade_Range"] = X_fe[hillshade_cols].max(axis=1) - X_fe[
        hillshade_cols
    ].min(axis=1)

    # 6. Sin and cos of Aspect (convert degrees to radians)
    X_fe["Aspect_Sin"] = np.sin(np.deg2rad(X_fe["Aspect"]))
    X_fe["Aspect_Cos"] = np.cos(np.deg2rad(X_fe["Aspect"]))

    # 7. Elevation minus vertical distance to hydrology
    X_fe["Elevation_Minus_Vert_Hydro"] = (
        X_fe["Elevation"] - X_fe["Vertical_Distance_To_Hydrology"]
    )

    # 8. Elevation * horizontal distance to hydrology
    X_fe["Elevation_Hydro_Interact"] = (
        X_fe["Elevation"] * X_fe["Horizontal_Distance_To_Hydrology"]
    )

    # 9. Elevation * horizontal distance to roadways
    X_fe["Elevation_Road_Interact"] = (
        X_fe["Elevation"] * X_fe["Horizontal_Distance_To_Roadways"]
    )

    # 10. Elevation * horizontal distance to fire points
    X_fe["Elevation_Fire_Interact"] = (
        X_fe["Elevation"] * X_fe["Horizontal_Distance_To_Fire_Points"]
    )

    # 11. Soil type aggregation: count number of soil types present
    soil_cols = [col for col in X_fe.columns if col.startswith("Soil_Type")]
    X_fe["Soil_Type_Count"] = X_fe[soil_cols].sum(axis=1)

    # 12. Wilderness area aggregation: count number of wilderness areas present
    wilderness_cols = [col for col in X_fe.columns if col.startswith("Wilderness_Area")]
    X_fe["Wilderness_Area_Count"] = X_fe[wilderness_cols].sum(axis=1)

    # 13. Absolute vertical distance to hydrology
    X_fe["Vert_Hydro_Abs"] = X_fe["Vertical_Distance_To_Hydrology"].abs()

    # 14. Ratio of horizontal to vertical distance to hydrology (avoid division by zero)
    X_fe["Horiz_Vert_Hydro_Ratio"] = np.where(
        X_fe["Vertical_Distance_To_Hydrology"] != 0,
        X_fe["Horizontal_Distance_To_Hydrology"]
        / X_fe["Vertical_Distance_To_Hydrology"],
        0,
    )

    # 15. Combined horizontal distance (add a small constant to avoid division by zero)
    X_fe["Composite_Distance"] = (
        X_fe["Horizontal_Distance_To_Hydrology"]
        + X_fe["Horizontal_Distance_To_Roadways"]
        + X_fe["Horizontal_Distance_To_Fire_Points"]
        + 1
    )
    
    # 16. Squared terms
    for col in [
        "Elevation",
        "Horizontal_Distance_To_Hydrology",
        "Horizontal_Distance_To_Roadways",
        "Horizontal_Distance_To_Fire_Points",
    ]:
        X_fe[col + "_Sq"] = X_fe[col] ** 2
        
        # 17. Products of the distance columns
    X_fe["Hydro_Road_Product"] = (
        X_fe["Horizontal_Distance_To_Hydrology"] * X_fe["Horizontal_Distance_To_Roadways"]
    )
    X_fe["Hydro_Fire_Product"] = (
        X_fe["Horizontal_Distance_To_Hydrology"] * X_fe["Horizontal_Distance_To_Fire_Points"]
    )
    X_fe["Road_Fire_Product"] = (
        X_fe["Horizontal_Distance_To_Roadways"] * X_fe["Horizontal_Distance_To_Fire_Points"]
    )

    # 18. Elevation combined with distances
    X_fe["Elev_Minus_Scaled_Hydro"] = (
        X_fe["Elevation"] - 0.2 * X_fe["Horizontal_Distance_To_Hydrology"]
    )
    X_fe["Elev_Plus_Vert_Hydro"] = (
        X_fe["Elevation"] + X_fe["Vertical_Distance_To_Hydrology"]
    )
    X_fe["Hydro_Plus_Fire"] = (
        X_fe["Horizontal_Distance_To_Hydrology"] + X_fe["Horizontal_Distance_To_Fire_Points"]
    )
    X_fe["Hydro_Minus_Fire"] = (
        X_fe["Horizontal_Distance_To_Hydrology"] - X_fe["Horizontal_Distance_To_Fire_Points"]
    )
    X_fe["Hydro_Plus_Road"] = (
        X_fe["Horizontal_Distance_To_Hydrology"] + X_fe["Horizontal_Distance_To_Roadways"]
    )
    X_fe["Hydro_Minus_Road"] = (
        X_fe["Horizontal_Distance_To_Hydrology"] - X_fe["Horizontal_Distance_To_Roadways"]
    )

    # 19. Slope interactions
    X_fe["Slope_Elevation"] = X_fe["Slope"] * X_fe["Elevation"]
    X_fe["Slope_Hydro_Dist"] = X_fe["Slope"] * X_fe["Horizontal_Distance_To_Hydrology"]
    X_fe["Slope_Aspect_Sin"] = X_fe["Slope"] * X_fe["Aspect_Sin"]
    X_fe["Slope_Aspect_Cos"] = X_fe["Slope"] * X_fe["Aspect_Cos"]

    # 20. Hillshade interactions
    X_fe["Hillshade_Sum"] = (
        X_fe["Hillshade_9am"] + X_fe["Hillshade_Noon"] + X_fe["Hillshade_3pm"]
    )
    X_fe["Hillshade_9am_3pm_Product"] = X_fe["Hillshade_9am"] * X_fe["Hillshade_3pm"]
    X_fe["Hillshade_Noon_Minus_3pm"] = X_fe["Hillshade_Noon"] - X_fe["Hillshade_3pm"]
    X_fe["Slope_Hillshade_Noon"] = X_fe["Slope"] * X_fe["Hillshade_Noon"]
    
        # 21. Signed log of the distance columns (4 features)
    for col in [
        "Horizontal_Distance_To_Hydrology",
        "Vertical_Distance_To_Hydrology",
        "Horizontal_Distance_To_Roadways",
        "Horizontal_Distance_To_Fire_Points",
    ]:
        X_fe[col + "_Log"] = np.sign(X_fe[col]) * np.log1p(np.abs(X_fe[col]))

    # 22. Ratios between distances (3 features)
    X_fe["Road_To_Hydro_Ratio"] = X_fe["Horizontal_Distance_To_Roadways"] / (
        1 + X_fe["Horizontal_Distance_To_Hydrology"].abs()
    )
    X_fe["Fire_To_Road_Ratio"] = X_fe["Horizontal_Distance_To_Fire_Points"] / (
        1 + X_fe["Horizontal_Distance_To_Roadways"].abs()
    )
    X_fe["Fire_To_Hydro_Ratio"] = X_fe["Horizontal_Distance_To_Fire_Points"] / (
        1 + X_fe["Horizontal_Distance_To_Hydrology"].abs()
    )

    # 23. Elevation relative to roads and aspect (3 features)
    X_fe["Elevation_Per_Road"] = X_fe["Elevation"] / (
        1 + X_fe["Horizontal_Distance_To_Roadways"].abs()
    )
    X_fe["Aspect_Sin_Elevation"] = X_fe["Aspect_Sin"] * X_fe["Elevation"]
    X_fe["Aspect_Cos_Elevation"] = X_fe["Aspect_Cos"] * X_fe["Elevation"]
    
    # 24. Pairwise products (interactions) of key columns
    interaction_cols = [
        "Elevation",
        "Slope",
        "Hydro_Euclidean",
        "Horizontal_Distance_To_Roadways",
        "Horizontal_Distance_To_Fire_Points",
        "Hillshade_Mean",
    ]
    for col_a, col_b in combinations(interaction_cols, 2):
        X_fe[col_a + "_x_" + col_b] = X_fe[col_a] * X_fe[col_b]
    
    # 25. Closest and farthest horizontal distance
    horizontal_distances = X_fe[
        [
            "Horizontal_Distance_To_Hydrology",
            "Horizontal_Distance_To_Roadways",
            "Horizontal_Distance_To_Fire_Points",
        ]
    ].abs()
    X_fe["Nearest_Horizontal_Distance"] = horizontal_distances.min(axis=1)
    X_fe["Farthest_Horizontal_Distance"] = horizontal_distances.max(axis=1)

    # 26. Elevation adjusted by each distance
    X_fe["Elev_Minus_Scaled_Road"] = (
        X_fe["Elevation"] - 0.05 * X_fe["Horizontal_Distance_To_Roadways"]
    )
    X_fe["Elev_Minus_Scaled_Fire"] = (
        X_fe["Elevation"] - 0.05 * X_fe["Horizontal_Distance_To_Fire_Points"]
    )

    # 27. Hillshade differences between times of day
    X_fe["Hillshade_9am_Minus_3pm"] = X_fe["Hillshade_9am"] - X_fe["Hillshade_3pm"]
    X_fe["Hillshade_9am_Minus_Noon"] = X_fe["Hillshade_9am"] - X_fe["Hillshade_Noon"]

    return X_fe

def main():
    # Load data
    df = sample_rows(pd.read_csv("./input/train.csv"))
    df = df.drop(columns=["Id"])

    # Separate features and target
    X = df.drop(columns=["Cover_Type"])
    y = df["Cover_Type"]

    # Encode target to 0..5
    le = LabelEncoder()
    y_encoded = le.fit_transform(y)
    n_classes = len(le.classes_)

    X_fe = engineer_features(X)

    # Setup StratifiedKFold
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    # Collect out-of-fold predictions
    oof_predictions = np.zeros((X_fe.shape[0], n_classes))
    accuracy_scores = []
    
    for fold, (train_idx, val_idx) in enumerate(skf.split(X_fe, y_encoded)):
        X_train, X_val = X_fe.iloc[train_idx], X_fe.iloc[val_idx]
        y_train, y_val = y_encoded[train_idx], y_encoded[val_idx]

        # Create pipeline with StandardScaler and LogisticRegression
        pipeline = Pipeline(
            [
                ("scaler", StandardScaler()),
                (
                    "clf",
                    LogisticRegression(
                        penalty="l2",
                        C=30.0,  # Increased regularization strength
                        solver="lbfgs",
                        max_iter=1000,
                        n_jobs=1,
                        random_state=42,
                    ),
                ),
            ]
        )

        # Fit the pipeline on training fold only
        pipeline.fit(X_train, y_train)

        # Predict on validation fold
        val_pred = pipeline.predict(X_val)

        # Calculate accuracy for this fold
        fold_accuracy = accuracy_score(y_val, val_pred)
        accuracy_scores.append(fold_accuracy)
        print(f"Fold {fold + 1} accuracy: {fold_accuracy:.6f}")

        # Store OOF predictions (not needed for accuracy, but could be used for ensembling)
        oof_predictions[val_idx] = pipeline.predict_proba(X_val)

    # Compute overall pooled out-of-fold accuracy
    final_accuracy = accuracy_score(y_encoded, np.argmax(oof_predictions, axis=1))
    print(f"Final Validation Score: {final_accuracy:.6f}")
    
if __name__ == "__main__":
    main()