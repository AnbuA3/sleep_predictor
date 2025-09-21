import streamlit as st
import numpy as np
import joblib
from pathlib import Path

st.set_page_config(page_title="Sleep Duration Predictor", layout="centered")
st.title("Sleep Duration Predictor")
st.markdown("Provide your details on the sidebar and click Predict. This is for demo purposes only.")

model_path = Path("models/sleep_predictor_model.pkl")
scaler_path = Path("models/scaler.pkl")

if model_path.exists() and scaler_path.exists():
    model = joblib.load(model_path)
    scaler = joblib.load(scaler_path)
    model_ready = True
else:
    st.warning("Model or scaler not found. Run `train_model.py` first.")
    model_ready = False

with st.sidebar:
    st.header("User Inputs")
    age = st.slider("Age", 18, 80, 25)
    steps = st.slider("Daily Steps", 0, 20000, 6000, step=500)
    hrv = st.slider("Heart Rate", 40, 130, 70)
    stress = st.slider("Stress Level", 1, 10, 5)
    physical = st.selectbox("Physical Activity Level", ["Sedentary","Moderate","Heavy"])
    bmi = st.selectbox("BMI Category", ["Underweight","Normal","Overweight","Obese"])
    bp = st.selectbox("Blood Pressure", ["Low","Normal","High"])
    gender = st.selectbox("Gender", ["Male","Female"])
    sleep_disorder = st.selectbox("Sleep Disorder", ["None","Insomnia","Sleep Apnea","Other"])

# Map categorical to numbers
from sklearn.preprocessing import LabelEncoder
def encode_val(val):
    le = LabelEncoder()
    le.fit([val])
    return le.transform([val])[0]

input_dict = {
    "Age": age,
    "Daily Steps": steps,
    "Heart Rate": hrv,
    "Stress Level": stress,
    "Physical Activity Level": physical,
    "BMI Category": bmi,
    "Blood Pressure": bp,
    "Gender": gender,
    "Sleep Disorder": sleep_disorder
}

# Simple encoding using LabelEncoder
for key, val in input_dict.items():
    if isinstance(val, str):
        le = LabelEncoder()
        # Fit with all possible options
        if key=="Physical Activity Level":
            le.fit(["Sedentary","Moderate","Heavy"])
        elif key=="BMI Category":
            le.fit(["Underweight","Normal","Overweight","Obese"])
        elif key=="Blood Pressure":
            le.fit(["Low","Normal","High"])
        elif key=="Gender":
            le.fit(["Male","Female"])
        elif key=="Sleep Disorder":
            le.fit(["None","Insomnia","Sleep Apnea","Other"])
        input_dict[key] = le.transform([val])[0]

input_array = np.array([list(input_dict.values())])

if st.button("Predict"):
    if not model_ready:
        st.error("Model not available. Train the model first: python train_model.py")
    else:
        X_scaled = scaler.transform(input_array)
        pred = model.predict(X_scaled)[0]
        st.success(f"Predicted Sleep Duration: {pred:.2f} hours")
