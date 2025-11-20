# download_data.py
import pandas as pd
import requests

# Download diabetes dataset from Kaggle or use mock data
url = "https://huggingface.co/datasets/marianeft/diabetes_prediction_dataset/resolve/main/diabetes_prediction_dataset.csv"

# For testing, create sample data
data = {
    'gender': ['Male', 'Female', 'Male', 'Female', 'Male'] * 200,
    'age': [45, 62, 35, 28, 55] * 200,
    'hypertension': [0, 1, 0, 0, 1] * 200,
    'heart_disease': [0, 1, 0, 0, 0] * 200,
    'smoking_history': ['never', 'current', 'former', 'never', 'current'] * 200,
    'bmi': [28.5, 32.1, 24.3, 22.8, 35.6] * 200,
    'HbA1c_level': [5.7, 7.2, 5.1, 5.0, 8.1] * 200,
    'blood_glucose_level': [110, 180, 95, 88, 200] * 200,
    'diabetes': [0, 1, 0, 0, 1] * 200
}

df = pd.DataFrame(data)
df.to_csv('data/raw/diabetes.csv', index=False)
print("Dataset downloaded/created successfully!")