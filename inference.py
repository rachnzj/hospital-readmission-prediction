import joblib
from pathlib import Path
from feature_engineering import engineer_features

# Model configuration
MODEL_PATH = Path(__file__).resolve().parent / "models" / "lr_final"
THRESHOLD = 0.10


def load_model():
    return joblib.load(MODEL_PATH)


def predict_readmission(model, patient):

    # Apply feature engineering
    patient = engineer_features(patient)

    # Select required model features
    patient = patient[model.feature_names_in_]

    # Generate readmission probability
    probability = model.predict_proba(patient)[0, 1]

    # Apply classification threshold
    prediction = int(probability >= THRESHOLD)

    return probability, prediction