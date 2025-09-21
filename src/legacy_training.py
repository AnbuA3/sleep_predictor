from pathlib import Path
import joblib
import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from xgboost import XGBRegressor
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from .utils import load_dataset, preprocess

def evaluate_model(name, model, X_train, y_train, X_test, y_test):
    model.fit(X_train, y_train)
    preds = model.predict(X_test)
    mae = mean_absolute_error(y_test, preds)
    mse = mean_squared_error(y_test, preds)
    r2 = r2_score(y_test, preds)
    cv = cross_val_score(model, X_train, y_train, cv=5, scoring='r2').mean()
    return dict(model=model, MAE=mae, MSE=mse, R2=r2, CV_R2=cv, preds=preds)

def main(use_synthetic=False):
    print("Loading dataset...")
    df = load_dataset(synthetic=use_synthetic)
    print("Dataset shape:", df.shape)
    
    X, y, scaler = preprocess(df)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    models = {
        "LinearRegression": LinearRegression(),
        "RandomForest": RandomForestRegressor(n_estimators=200, random_state=42),
        "XGBoost": XGBRegressor(n_estimators=200, random_state=42, verbosity=0)
    }

    results = {}
    for name, model in models.items():
        print(f"Training {name} ...")
        res = evaluate_model(name, model, X_train, y_train, X_test, y_test)
        results[name] = res
        print(f"{name} -> R2: {res['R2']:.3f}, MAE: {res['MAE']:.3f}, CV_R2: {res['CV_R2']:.3f}")

    best_name = max(results.keys(), key=lambda k: results[k]['R2'])
    best_model = results[best_name]['model']
    print(f"Best model: {best_name}")

    Path("models").mkdir(exist_ok=True)
    joblib.dump(best_model, "models/sleep_predictor_model.pkl")
    joblib.dump(scaler, "models/scaler.pkl")
    print("Saved best model and scaler to models/")
