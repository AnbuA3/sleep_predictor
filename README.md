
Sleep Predictor - Mini Project

This repository contains a Sleep Duration prediction mini project:
- Trains machine learning models to predict sleep duration from lifestyle and biometric features.
- Includes a Streamlit app for interactive user input and prediction.
- Ready to upload to GitHub.

Project structure:

sleep-predictor/
- data/
  - Sleep_health_and_lifestyle_dataset.csv
- models/
  - sleep_predictor_model.pkl
  - scaler.pkl
- src/
  - train_model.py
  - app.py
  - utils.py
- requirements.txt
- README.md

How to use:

1. Install requirements:
pip install -r requirements.txt

2. Train the model (if models/ not present or you want to retrain):
python src/train_model.py
# If you don't have the original dataset, edit train_model.py to call main(use_synthetic=True)

3. Run the Streamlit app:
streamlit run src/app.py

Notes:
- If you have Sleep_health_and_lifestyle_dataset.csv, place it in the data/ folder. The training script will use it and augment it with reasonable synthetic features.
- If not, set use_synthetic=True in src/train_model.py to train using generated synthetic data.
- This project is for educational/demo purposes only.
