import os
import pandas as pd
import numpy as np
import joblib

# Define absolute directories relative to this script's path
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODELS_DIR = os.path.join(BASE_DIR, "models")
MODEL_PATH = os.path.join(MODELS_DIR, "model.pkl")
ENCODERS_PATH = os.path.join(MODELS_DIR, "label_encoders.pkl")
FEATURES_PATH = os.path.join(MODELS_DIR, "feature_columns.pkl")

# Global variables to cache loaded objects (improves prediction performance)
_model = None
_label_encoders = None
_feature_columns = None

def load_assets():
    """
    Loads and caches the trained RandomForest model, label encoders, 
    and feature column names from the models folder.
    If assets do not exist, triggers automatic training.
    """
    global _model, _label_encoders, _feature_columns
    
    # Check if files exist. If not, trigger automatic training!
    if not (os.path.exists(MODEL_PATH) and os.path.exists(ENCODERS_PATH) and os.path.exists(FEATURES_PATH)):
        print("Model assets missing. Running training pipeline automatically...")
        try:
            import train
            train.main()
        except Exception as e:
            raise FileNotFoundError(
                f"Model assets missing and auto-training failed: {e}. "
                f"Please ensure train.py runs successfully."
            )
            
    # Load from disk only if not already loaded in memory
    if _model is None or _label_encoders is None or _feature_columns is None:
        _model = joblib.load(MODEL_PATH)
        _label_encoders = joblib.load(ENCODERS_PATH)
        _feature_columns = joblib.load(FEATURES_PATH)
        print("Model assets loaded successfully.")
        
    return _model, _label_encoders, _feature_columns

def predict_attrition(age, monthly_income, job_satisfaction, overtime, years_at_company):
    """
    Takes employee features as input, processes them, runs the model, 
    and returns whether the employee is likely to leave and the probability of leaving.
    """
    # 1. Load the model and preprocessing assets (auto-trained if missing)
    model, label_encoders, feature_columns = load_assets()

    # 2. Encode the OverTime input using the loaded label encoder
    overtime_cleaned = str(overtime).strip().capitalize()
    
    if overtime_cleaned not in label_encoders['OverTime'].classes_:
        print(f"Warning: Unexpected OverTime value '{overtime}'. Defaulting to 'No'.")
        overtime_cleaned = 'No'
        
    overtime_encoded = label_encoders['OverTime'].transform([overtime_cleaned])[0]

    # 3. Create a pandas DataFrame for the prediction input
    input_data = pd.DataFrame([{
        "Age": int(age),
        "MonthlyIncome": float(monthly_income),
        "JobSatisfaction": int(job_satisfaction),
        "OverTime": overtime_encoded,
        "YearsAtCompany": int(years_at_company)
    }])

    # 4. Ensure the columns are in the exact same order as training
    input_data = input_data[feature_columns]

    # 5. Make predictions
    prediction_encoded = model.predict(input_data)[0]
    probabilities = model.predict_proba(input_data)[0]

    # Find the index corresponding to 'Yes' (attrition) in the encoder
    attrition_classes = list(label_encoders['Attrition'].classes_)
    yes_index = attrition_classes.index('Yes')
    probability_leave = float(probabilities[yes_index])

    # Decode the predicted class back to 'Yes' or 'No'
    prediction_label = label_encoders['Attrition'].inverse_transform([prediction_encoded])[0]

    return prediction_label, probability_leave