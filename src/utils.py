import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler, LabelEncoder

def load_dataset(path="data/Sleep_health_and_lifestyle_dataset.csv", synthetic=False, n_samples=500):
    if synthetic:
        np.random.seed(42)
        n = n_samples
        df = pd.DataFrame({
            "Age": np.random.randint(18, 70, n),
            "Physical Activity Level": np.random.choice(["Sedentary","Moderate","Heavy"], n),
            "Stress Level": np.random.randint(1, 11, n),
            "Daily Steps": np.random.randint(500, 20000, n),
            "Heart Rate": np.random.randint(45, 110, n),
            "Sleep Duration": np.random.uniform(3, 10, n),
            "BMI Category": np.random.choice(["Underweight","Normal","Overweight","Obese"], n),
            "Blood Pressure": np.random.choice(["Low","Normal","High"], n),
            "Gender": np.random.choice(["Male","Female"], n),
            "Sleep Disorder": np.random.choice(["None","Insomnia","Sleep Apnea","Other"], n)
        })
        return df
    else:
        df = pd.read_csv(path)
        required_cols = [
            'Age', 'Physical Activity Level', 'Stress Level',
            'Daily Steps', 'Heart Rate', 'Sleep Duration',
            'BMI Category', 'Blood Pressure', 'Gender', 'Sleep Disorder'
        ]
        missing = [c for c in required_cols if c not in df.columns]
        if missing:
            raise ValueError(f"Dataset must contain: {missing}")
        df = df[required_cols].dropna().copy()
        return df

def preprocess(df, target='Sleep Duration', scaler=None):
    df = df.copy()
    y = df[target].values
    
    X = df.drop(columns=[target])
    
    # Encode categorical columns
    cat_cols = X.select_dtypes(include=['object']).columns.tolist()
    for col in cat_cols:
        le = LabelEncoder()
        X[col] = le.fit_transform(X[col])
    
    # Scale numeric features
    num_cols = X.select_dtypes(include=[np.number]).columns.tolist()
    if scaler is None:
        scaler = StandardScaler()
        X[num_cols] = scaler.fit_transform(X[num_cols])
    else:
        X[num_cols] = scaler.transform(X[num_cols])
    
    return X.values, y, scaler
