"""
train_model.py
--------------
Trains a Random Forest regression model to predict a student's
performance score (0-100) from study habits and past academic data.

Steps:
1. Load data/student_performance.csv
2. Encode the categorical column (extracurricular_activities: Yes/No -> 1/0)
3. Split into training (80%) and testing (20%) sets
4. Train a RandomForestRegressor
5. Evaluate on the test set: MAE, RMSE and R-squared
6. Save the trained model + metrics to model.pkl (used by app.py)
   and metrics to metrics.json

Run:  python train_model.py
"""

import json
import pickle

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split

DATA_PATH = "data/student_performance.csv"
MODEL_PATH = "model.pkl"

FEATURES = [
    "study_hours_per_day",
    "attendance_percent",
    "previous_marks",
    "sleep_hours",
    "screen_time_hours",
    "assignments_completed_percent",
    "extracurricular_activities",
]
TARGET = "performance_score"


def load_data(path=DATA_PATH):
    """Load the dataset and encode the Yes/No column as 1/0."""
    df = pd.read_csv(path)
    df["extracurricular_activities"] = (
        df["extracurricular_activities"].map({"Yes": 1, "No": 0}).astype(int)
    )
    return df


def main():
    df = load_data()
    X = df[FEATURES]
    y = df[TARGET]

    # 80% train, 20% test. random_state makes the split reproducible.
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )
    print(f"Training rows: {len(X_train)} | Testing rows: {len(X_test)}")

    # Random Forest: many decision trees voting together.
    # It handles non-linear relationships well and needs no feature scaling.
    model = RandomForestRegressor(n_estimators=300, random_state=42, n_jobs=-1)
    model.fit(X_train, y_train)

    # Evaluate on unseen test data
    predictions = model.predict(X_test)
    mae = mean_absolute_error(y_test, predictions)
    rmse = float(np.sqrt(mean_squared_error(y_test, predictions)))
    r2 = r2_score(y_test, predictions)

    print("\n--- Model Evaluation (test set) ---")
    print(f"MAE  (Mean Absolute Error) : {mae:.2f} marks")
    print(f"RMSE (Root Mean Squared Err): {rmse:.2f} marks")
    print(f"R-squared                   : {r2:.4f}")

    # Which features matter most?
    importance = pd.Series(model.feature_importances_, index=FEATURES).sort_values(
        ascending=False
    )
    print("\n--- Feature Importance ---")
    print(importance.round(4).to_string())

    metrics = {"mae": round(float(mae), 2), "rmse": round(rmse, 2), "r2": round(float(r2), 4)}

    # Save model + metadata for the Streamlit app
    with open(MODEL_PATH, "wb") as f:
        pickle.dump(
            {
                "model": model,
                "features": FEATURES,
                "metrics": metrics,
                "feature_importance": importance.to_dict(),
            },
            f,
        )
    with open("metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)

    print(f"\nModel saved to {MODEL_PATH}")
    print(f"Metrics saved to metrics.json: {metrics}")


if __name__ == "__main__":
    main()
