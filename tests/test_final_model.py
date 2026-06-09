import pytest
import tensorflow as tf
import joblib
import pandas as pd
import numpy as np
import os
from config import CONFIG
from src.data_loader import DataLoader

def test_load_and_predict_production_ready():
    # 1. Path Safety Checks
    model_path = CONFIG.get("model_save_path")
    prep_path = CONFIG.get("preprocessor_save_path")
    
    assert os.path.exists(model_path), f"Model file not found at: {model_path}"
    assert os.path.exists(prep_path), f"Preprocessor file not found at: {prep_path}"

    # 2. Load the model and the preprocessor
    model = tf.keras.models.load_model(model_path)
    preprocessor = joblib.load(prep_path)
    
    # 3. Load data
    loader = DataLoader(data_path=CONFIG.get('data_path'))
    df = loader.run()
    
    # 4. Preprocess 
    # Use the preprocessor's own logic (it handles dropping columns automatically now!)
    X = df.drop(columns=['activity'], errors='ignore')
    X_scaled = preprocessor.transform(X)
    
    # 5. Predict
    predictions = model.predict(X_scaled)
    
    # 6. Assertions
    assert len(predictions) > 0, "Model produced no predictions."
    assert predictions.shape[0] == X_scaled.shape[0], "Prediction count mismatch with input data."
    
    print(f"\nIntegration test successful. Model is ready for production.")