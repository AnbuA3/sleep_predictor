import pandas as pd
import numpy as np
from pathlib import Path
import joblib
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from xgboost import XGBRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# ------------------------------
# Dataset Loader & Preprocessing
# ------------------------------
def load_dataset(path="data/Sleep_health_and_lifestyle_dataset.csv", synthetic=False, n_samples=500):
    if synthetic:
        np.random.seed(42)
        n = n_samples
        df = pd.DataFrame({
            "Age": np.random.randint(18, 70, n),
            "Physical Activity Level": np.random.choice(["Sedentary","Moderate","Heavy"], n),
            "Stress Level": np.random.randint(1, 11, n),
            "Daily Steps": np.random.randint(500, 20000, n),
            "Heart Rate": np.random.randint(45, 130, n),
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
            'Age', 'Physical Activity Level', 'Stress Level', 'Daily Steps', 
            'Heart Rate', 'Sleep Duration', 'BMI Category', 'Blood Pressure', 
            'Gender', 'Sleep Disorder'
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
    encoders = {}
    for col in cat_cols:
        le = LabelEncoder()
        X[col] = le.fit_transform(X[col])
        encoders[col] = le  # save encoder for later use

    # Scale numeric features
    num_cols = X.select_dtypes(include=[np.number]).columns.tolist()
    if scaler is None:
        scaler = StandardScaler()
        X[num_cols] = scaler.fit_transform(X[num_cols])
    else:
        X[num_cols] = scaler.transform(X[num_cols])

    return X.values, y, scaler, encoders

# ------------------------------
# Model Training & Evaluation
# ------------------------------
def evaluate_model(model, X_train, y_train, X_test, y_test):
    model.fit(X_train, y_train)
    preds = model.predict(X_test)
    mae = mean_absolute_error(y_test, preds)
    mse = mean_squared_error(y_test, preds)
    r2 = r2_score(y_test, preds)
    return {"model": model, "MAE": mae, "MSE": mse, "R2": r2, "preds": preds}

def main(use_synthetic=False):
    print("Loading dataset...")
    df = load_dataset(synthetic=use_synthetic)
    print(f"Dataset shape: {df.shape}")

    X, y, scaler, encoders = preprocess(df)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    models = {
        "RandomForest": RandomForestRegressor(n_estimators=200, random_state=42),
        "XGBoost": XGBRegressor(n_estimators=200, random_state=42, verbosity=0)
    }

    results = {}
    for name, model in models.items():
        print(f"\nTraining {name}...")
        res = evaluate_model(model, X_train, y_train, X_test, y_test)
        results[name] = res
        print(f"{name} -> R2: {res['R2']:.3f}, MAE: {res['MAE']:.3f}, MSE: {res['MSE']:.3f}")

    # Select best model based on R2
    best_name = max(results.keys(), key=lambda k: results[k]['R2'])
    best_model = results[best_name]['model']
    print(f"\nBest model: {best_name}")

    # Save model, scaler, and encoders
    Path("models").mkdir(exist_ok=True)
    joblib.dump(best_model, "models/sleep_predictor_model.pkl")
    joblib.dump(scaler, "models/scaler.pkl")
    joblib.dump(encoders, "models/encoders.pkl")
    print("Saved best model, scaler, and encoders in models/")

if __name__ == "__main__":
    main(use_synthetic=False)
