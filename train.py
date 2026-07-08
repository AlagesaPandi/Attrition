import os
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestClassifier
import joblib
import urllib.request

# Define absolute directories relative to this script's path
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data")
MODELS_DIR = os.path.join(BASE_DIR, "models")

def download_data():
    """
    Downloads the dataset from a public source if it doesn't exist.
    """
    os.makedirs(DATA_DIR, exist_ok=True)
    data_path = os.path.join(DATA_DIR, "WA_Fn-UseC_-HR-Employee-Attrition.csv")
    if not os.path.exists(data_path):
        print(f"Dataset not found locally. Downloading to {data_path}...")
        url = "https://raw.githubusercontent.com/nelson-wu/employee-attrition-ml/master/WA_Fn-UseC_-HR-Employee-Attrition.csv"
        urllib.request.urlretrieve(url, data_path)
        print("Download completed successfully.")
    return data_path

def main():
    # 1. Automatically create the models folder if it does not exist
    os.makedirs(MODELS_DIR, exist_ok=True)
    print(f"Ensured that the 'models' directory exists at: {MODELS_DIR}")

    # 2. Load the dataset (download if missing)
    data_path = download_data()
    print(f"Loading dataset from: {data_path}")
    df = pd.read_csv(data_path)
    print(f"Dataset successfully loaded. Total rows: {df.shape[0]}, Total columns: {df.shape[1]}")

    # 3. Select only the five required features and the target column
    required_features = ["Age", "MonthlyIncome", "JobSatisfaction", "OverTime", "YearsAtCompany"]
    target_column = "Attrition"
    
    print(f"Selecting features: {required_features}")
    print(f"Target column: {target_column}")
    
    # Slice the dataframe to keep only what we need
    df_filtered = df[required_features + [target_column]].copy()

    # 4. Encode categorical values using LabelEncoder
    # We have two categorical features here:
    # - OverTime (Yes/No)
    # - Attrition (Yes/No)
    label_encoders = {}
    categorical_columns = ["OverTime", "Attrition"]

    for col in categorical_columns:
        print(f"Fitting LabelEncoder for column: '{col}'")
        le = LabelEncoder()
        df_filtered[col] = le.fit_transform(df_filtered[col])
        label_encoders[col] = le
        # Display the mapping to make it clear for beginners
        mapping = dict(zip(le.classes_, le.transform(le.classes_)))
        print(f"  Mapping for '{col}': {mapping}")

    # Separate input features (X) and target variable (y)
    X = df_filtered[required_features]
    y = df_filtered[target_column]

    # 5. Split data into 80% training and 20% testing
    # Using stratify=y to ensure the proportion of yes/no attrition is similar in both sets
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, 
        test_size=0.2, 
        random_state=42, 
        stratify=y
    )
    print(f"Data split completed: {X_train.shape[0]} training samples, {X_test.shape[0]} testing samples.")

    # 6. Train RandomForestClassifier
    print("Training RandomForestClassifier model...")
    model = RandomForestClassifier(
        n_estimators=100, 
        random_state=42, 
        max_depth=6,             # Limit depth to prevent overfitting, typical for smaller feature sets
        min_samples_split=5      # Keep it robust
    )
    model.fit(X_train, y_train)
    print("Model training completed successfully.")

    # 7. Evaluate and display model accuracy
    train_accuracy = model.score(X_train, y_train)
    test_accuracy = model.score(X_test, y_test)
    
    print("\n--- Model Evaluation Results ---")
    print(f"Training Accuracy : {train_accuracy * 100:.2f}%")
    print(f"Testing Accuracy  : {test_accuracy * 100:.2f}%")
    print("--------------------------------\n")

    # 8. Save the trained model, label encoders, and feature column names using Joblib
    model_path = os.path.join(MODELS_DIR, "model.pkl")
    encoders_path = os.path.join(MODELS_DIR, "label_encoders.pkl")
    features_path = os.path.join(MODELS_DIR, "feature_columns.pkl")

    print(f"Saving RandomForest model to {model_path}...")
    joblib.dump(model, model_path)

    print(f"Saving label encoders to {encoders_path}...")
    joblib.dump(label_encoders, encoders_path)

    print(f"Saving feature column names to {features_path}...")
    joblib.dump(required_features, features_path)

    print("All models and preprocessing components saved successfully!")

if __name__ == "__main__":
    main()
    