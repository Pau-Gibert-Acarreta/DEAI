import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import StratifiedKFold
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import accuracy_score
from settings import sample_rows
import warnings

warnings.filterwarnings("ignore")

# Set random seed for reproducibility
def main():
    RANDOM_STATE = 42
    np.random.seed(RANDOM_STATE)

    # 1. Load data
    df = sample_rows(pd.read_csv("./input/train.csv"))
    df = df.drop(columns=["Id"])

    # 2. Extract target and encode
    target = df["Cover_Type"].copy()
    df = df.drop("Cover_Type", axis=1)

    le = LabelEncoder()
    target_encoded = le.fit_transform(target)
    n_classes = len(le.classes_)

    # 3. Feature Engineering - Create at least 30 new features
    X = df.copy()

    # Basic distance features
    X["Euclidean_Distance_To_Hydrology"] = np.sqrt(
        X["Horizontal_Distance_To_Hydrology"] ** 2
        + X["Vertical_Distance_To_Hydrology"] ** 2
    )

    # Sum and difference of distance columns
    X["Hydrology_Roadway_Diff"] = (
        X["Horizontal_Distance_To_Hydrology"] - X["Horizontal_Distance_To_Roadways"]
    )
    X["Hydrology_Fire_Diff"] = (
        X["Horizontal_Distance_To_Hydrology"] - X["Horizontal_Distance_To_Fire_Points"]
    )
    X["Roadway_Fire_Diff"] = (
        X["Horizontal_Distance_To_Roadways"] - X["Horizontal_Distance_To_Fire_Points"]
    )
    X["Hydrology_Roadway_Sum"] = (
        X["Horizontal_Distance_To_Hydrology"] + X["Horizontal_Distance_To_Roadways"]
    )
    X["Hydrology_Fire_Sum"] = (
        X["Horizontal_Distance_To_Hydrology"] + X["Horizontal_Distance_To_Fire_Points"]
    )
    X["Roadway_Fire_Sum"] = (
        X["Horizontal_Distance_To_Roadways"] + X["Horizontal_Distance_To_Fire_Points"]
    )

    # Vertical and horizontal relationships
    X["Slope_Hydrology"] = X["Vertical_Distance_To_Hydrology"] / (
        np.abs(X["Horizontal_Distance_To_Hydrology"]) + 1
    )
    X["Slope_Hydrology"] = np.where(
        X["Slope_Hydrology"].abs() > 10,
        10 * np.sign(X["Slope_Hydrology"]),
        X["Slope_Hydrology"],
    )

    # Hillshade statistics
    X["Hillshade_Mean"] = (
        X["Hillshade_9am"] + X["Hillshade_Noon"] + X["Hillshade_3pm"]
    ) / 3
    X["Hillshade_Range"] = X[["Hillshade_9am", "Hillshade_Noon", "Hillshade_3pm"]].max(
        axis=1
    ) - X[["Hillshade_9am", "Hillshade_Noon", "Hillshade_3pm"]].min(axis=1)
    X["Hillshade_Variance"] = X[["Hillshade_9am", "Hillshade_Noon", "Hillshade_3pm"]].var(
        axis=1
    )

    # Aspect transformations (sin and cos)
    X["Aspect_Sin"] = np.sin(np.deg2rad(X["Aspect"]))
    X["Aspect_Cos"] = np.cos(np.deg2rad(X["Aspect"]))
    X["Aspect_Sin2"] = np.sin(np.deg2rad(2 * X["Aspect"]))
    X["Aspect_Cos2"] = np.cos(np.deg2rad(2 * X["Aspect"]))

    # Elevation interactions
    X["Elevation_Slope"] = X["Elevation"] * X["Slope"]
    X["Elevation_Slope2"] = X["Elevation"] * X["Slope"] ** 2
    X["Elevation_Hydrology"] = X["Elevation"] / (
        np.abs(X["Horizontal_Distance_To_Hydrology"]) + 1
    )
    X["Elevation_Roadway"] = X["Elevation"] / (
        np.abs(X["Horizontal_Distance_To_Roadways"]) + 1
    )
    X["Elevation_Fire"] = X["Elevation"] / (
        np.abs(X["Horizontal_Distance_To_Fire_Points"]) + 1
    )

    # Distance ratios (with guards to avoid division by zero)
    X["Hydrology_Roadway_Ratio"] = X["Horizontal_Distance_To_Hydrology"] / (
        np.abs(X["Horizontal_Distance_To_Roadways"]) + 1
    )
    X["Fire_Roadway_Ratio"] = X["Horizontal_Distance_To_Fire_Points"] / (
        np.abs(X["Horizontal_Distance_To_Roadways"]) + 1
    )
    X["Hydrology_Fire_Ratio"] = X["Horizontal_Distance_To_Hydrology"] / (
        np.abs(X["Horizontal_Distance_To_Fire_Points"]) + 1
    )

    # Absolute values for distances
    X["Horizontal_Distance_To_Hydrology_Abs"] = np.abs(
        X["Horizontal_Distance_To_Hydrology"]
    )
    X["Vertical_Distance_To_Hydrology_Abs"] = np.abs(X["Vertical_Distance_To_Hydrology"])
    X["Horizontal_Distance_To_Roadways_Abs"] = np.abs(X["Horizontal_Distance_To_Roadways"])
    X["Horizontal_Distance_To_Fire_Points_Abs"] = np.abs(
        X["Horizontal_Distance_To_Fire_Points"]
    )

    # Square features
    X["Elevation_Sq"] = X["Elevation"] ** 2
    X["Horizontal_Distance_To_Hydrology_Sq"] = X["Horizontal_Distance_To_Hydrology"] ** 2
    X["Slope_Sq"] = X["Slope"] ** 2

    # Log features (with offset to avoid log(0) or log(negative))
    X["Elevation_Log"] = np.log(X["Elevation"] + 1)
    X["Horizontal_Distance_To_Hydrology_Log"] = np.log(
        X["Horizontal_Distance_To_Hydrology"]
        + 1
        + np.abs(X["Horizontal_Distance_To_Hydrology"])
    )
    X["Slope_Log"] = np.log(X["Slope"] + 1)

    # Soil type aggregations
    soil_types = [col for col in df.columns if "Soil_Type" in col]
    X["Soil_Type_Count"] = X[soil_types].sum(axis=1)
    X["Soil_Type_Entropy"] = X[soil_types].apply(
        lambda row: -np.sum(row * np.log(row + 1e-10)), axis=1
    )

    # Wilderness area aggregations
    wilderness_cols = [col for col in df.columns if "Wilderness" in col]
    X["Wilderness_Count"] = X[wilderness_cols].sum(axis=1)

    # Elevation-based features
    X["Elevation_Group"] = (X["Elevation"] // 100).astype(int)
    X["Distance_To_Water"] = (
        X["Horizontal_Distance_To_Hydrology"] + X["Vertical_Distance_To_Hydrology"]
    )
    X["Total_Distance_To_Amenities"] = (
        X["Horizontal_Distance_To_Hydrology"]
        + X["Horizontal_Distance_To_Roadways"]
        + X["Horizontal_Distance_To_Fire_Points"]
    )

    # Guard against infinite values
    X = X.replace([np.inf, -np.inf], 0)

    # Handle any remaining NaN values
    X = X.fillna(0)

    # 4. Stratified K-Fold Cross-Validation
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)

    oof_predictions = np.zeros((len(X), n_classes))
    oof_accuracy = []

    for fold, (train_idx, val_idx) in enumerate(skf.split(X, target_encoded)):
        X_train, X_val = X.iloc[train_idx], X.iloc[val_idx]
        y_train, y_val = target_encoded[train_idx], target_encoded[val_idx]

        # Create and train model with fixed hyperparameters
        model = HistGradientBoostingClassifier(
            max_iter=100, learning_rate=0.1, max_leaf_nodes=31, random_state=RANDOM_STATE
        )

        model.fit(X_train, y_train)

        # Predict
        val_pred = model.predict(X_val)
        oof_predictions[val_idx] = model.predict_proba(X_val)

        # Compute accuracy
        fold_accuracy = accuracy_score(y_val, val_pred)
        oof_accuracy.append(fold_accuracy)
        print(f"Fold {fold+1} Accuracy: {fold_accuracy:.6f}")

    # 5. Compute final validation score
    final_accuracy = accuracy_score(target_encoded, np.argmax(oof_predictions, axis=1))
    print(f"Final Validation Score: {final_accuracy:.6f}")
    
if __name__ == "__main__":
    main()