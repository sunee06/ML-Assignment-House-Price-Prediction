import os
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from utils.model_utils import FEATURE_COLUMNS, TARGET_COLUMN, load_dataset, save_model

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_PATH = os.path.join(BASE_DIR, "data", "house_prices.csv")
MODEL_PATH = os.path.join(BASE_DIR, "models", "house_price_model.joblib")
OUTPUT_DIR = os.path.join(BASE_DIR, "outputs")


def train_house_price_model():
    """Train and evaluate the house price prediction model."""
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    data = load_dataset(DATA_PATH)

    X = data[FEATURE_COLUMNS]
    y = data[TARGET_COLUMN]

    numeric_features = [
        "area_sqft",
        "bedrooms",
        "bathrooms",
        "house_age_years",
        "distance_to_city_km",
    ]
    categorical_features = ["location"]

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), numeric_features),
            ("cat", OneHotEncoder(handle_unknown="ignore"), categorical_features),
        ]
    )

    model = RandomForestRegressor(
        n_estimators=120,
        random_state=42,
        max_depth=8,
    )

    pipeline = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("model", model),
        ]
    )

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42
    )

    pipeline.fit(X_train, y_train)
    predictions = pipeline.predict(X_test)

    mae = mean_absolute_error(y_test, predictions)
    rmse = mean_squared_error(y_test, predictions) ** 0.5
    r2 = r2_score(y_test, predictions)

    save_model(pipeline, MODEL_PATH)

    # Visualization 1: actual vs predicted prices
    plt.figure(figsize=(7, 5))
    plt.scatter(y_test, predictions, alpha=0.75)
    plt.xlabel("Actual Price (PKR Lacs)")
    plt.ylabel("Predicted Price (PKR Lacs)")
    plt.title("Actual vs Predicted House Prices")
    min_val = min(y_test.min(), predictions.min())
    max_val = max(y_test.max(), predictions.max())
    plt.plot([min_val, max_val], [min_val, max_val], linestyle="--")
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "actual_vs_predicted.png"))
    plt.close()

    # Visualization 2: price by area
    plt.figure(figsize=(7, 5))
    plt.scatter(data["area_sqft"], data[TARGET_COLUMN], alpha=0.70)
    plt.xlabel("Area (Square Feet)")
    plt.ylabel("Price (PKR Lacs)")
    plt.title("House Area vs Price")
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "area_vs_price.png"))
    plt.close()

    results = {
        "mae": round(mae, 2),
        "rmse": round(rmse, 2),
        "r2_score": round(r2, 3),
        "training_records": len(X_train),
        "testing_records": len(X_test),
        "model_path": MODEL_PATH,
    }
    return results


if __name__ == "__main__":
    output = train_house_price_model()
    print("Model training completed successfully.")
    for key, value in output.items():
        print(f"{key}: {value}")
