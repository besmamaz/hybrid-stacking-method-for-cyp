import joblib
import numpy as np
import pandas as pd

# Load encoders and scalers
label_encoders = {
    'State_Name': joblib.load("model/State_Name_label_encoder.pkl"),
    'Crop': joblib.load("model/Crop_label_encoder.pkl"),
    'Season': joblib.load("model/Season_label_encoder.pkl")
}

scaler_X = joblib.load("model/numerical_scaler.pkl")
scaler_y = joblib.load("model/target_scaler.pkl")  # Not used here, just loaded

numerical_cols = ['N', 'P', 'K', 'ph', 'rainfall', 'temperature', 'Area_in_hectares', 'Humidity_calculated']

def preprocess_input(data: dict) -> pd.DataFrame:
    df = pd.DataFrame([data])

    # Encode categorical features
    for col in label_encoders:
        df[col] = label_encoders[col].transform(df[col])

    # Scale numerical features
    df[numerical_cols] = scaler_X.transform(df[numerical_cols])

    return df
