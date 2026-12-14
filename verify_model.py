import joblib
from pathlib import Path
import pandas as pd

# Define model file path
model_path = Path(__file__).resolve().parent / "models" / "lr_final"

# Load saved model
model = joblib.load(model_path)

# Verify model loading
print("Model loaded successfully.")
print(type(model))

# Inspect pipeline components
print("\nPipeline components:")
print(model.named_steps)

# Inspect required input features
print("\nNumber of input features:")
print(model.n_features_in_)

print("\nRequired input features:")
print(model.feature_names_in_)

# Inspect fitted preprocessing components
preprocessor = model.steps[0][1]

print("\nPreprocessing transformations:")

for name, transformer, columns in preprocessor.transformers_:
    print(name)
    print(columns)
    print()

# Retrieve fitted categorical preprocessing pipeline
cat_pipeline = preprocessor.named_transformers_["cat"]

print("\nCategorical preprocessing pipeline:")
print(cat_pipeline)

# Retrieve fitted OneHotEncoder
encoder = cat_pipeline.named_steps["one_hot"]

# Retrieve categorical feature names
categorical_cols = preprocessor.transformers_[1][2]

# Display categories for each feature
print("\nCategorical feature values:")

for feature, categories in zip(categorical_cols, encoder.categories_):
    print(f"{feature}: {categories}")

# Create a fictional patient
patient = pd.DataFrame([{
    "race": "Caucasian",
    "age_clean": "60 and above",
    "pri_diag": "Diabetes",
    "change": "Ch",
    "discharge_clean": "Discharged to home",
    "admission_source_clean": "Emergency Room",
    "doutpatient": 0,
    "dinpatient": 0,
    "demergency": 0,
    "num_lab_procedures": 45,
    "num_procedures": 2,
    "number_diagnoses": 7,
    "num_medications": 15,
    "lgoutpatient": 0.0,
    "lginpatient": 0.0,
    "lgemergency": 0.0
}])

# Generate predicted probabilities
probabilities = model.predict_proba(patient)

print("\nClass labels:")
print(model.classes_)

print("\nPredicted probabilities:")
print(probabilities)

print("\nNumerical preprocessing pipeline:")
print(preprocessor.named_transformers_["num"])