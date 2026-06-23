import os
import joblib
import pandas as pd

FEATURE_COLUMNS = [
    "area_sqft",
    "bedrooms",
    "bathrooms",
    "house_age_years",
    "distance_to_city_km",
    "location",
]
TARGET_COLUMN = "price_lacs"


def load_dataset(csv_path: str) -> pd.DataFrame:
    """Load the house price CSV dataset."""
    if not os.path.exists(csv_path):
        raise FileNotFoundError(f"Dataset not found: {csv_path}")
    data = pd.read_csv(csv_path)
    required = FEATURE_COLUMNS + [TARGET_COLUMN]
    missing = [col for col in required if col not in data.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")
    return data


def save_model(model, model_path: str) -> None:
    os.makedirs(os.path.dirname(model_path), exist_ok=True)
    joblib.dump(model, model_path)


def load_model(model_path: str):
    if not os.path.exists(model_path):
        raise FileNotFoundError(
            "Trained model not found. Please click 'Train Model' first."
        )
    return joblib.load(model_path)


def validate_house_inputs(area, bedrooms, bathrooms, age, distance, location):
    """Validate GUI input values and return clean numeric values."""
    try:
        area = float(area)
        bedrooms = int(bedrooms)
        bathrooms = int(bathrooms)
        age = float(age)
        distance = float(distance)
    except ValueError:
        raise ValueError("Please enter valid numeric values in all fields.")

    if area <= 0:
        raise ValueError("Area must be greater than 0.")
    if bedrooms <= 0 or bathrooms <= 0:
        raise ValueError("Bedrooms and bathrooms must be greater than 0.")
    if age < 0 or distance < 0:
        raise ValueError("Age and distance cannot be negative.")
    if not location.strip():
        raise ValueError("Please select a location.")

    return area, bedrooms, bathrooms, age, distance, location
