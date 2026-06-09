"""
Real-Time Human Activity Recognition using Wearable Sensor Data
Main entry point for the application
"""
# main.py
import os
import joblib
from sklearn.model_selection import train_test_split
from config import CONFIG

# Import your decoupled modular single-responsibility scripts
from src.data_loader import DataLoader
from src.preprocessor import SensorPreprocessor
from src.model import build_ann_architecture
from src.trainer import Trainer
from src.evaluator import Evaluator

def main():
    print("🎬 Initializing Modular Walk/Run Deep Learning Pipeline...")

    # ── Step 1: Extract and Load ──
    # Pass url, download_dir, AND data_path to make the loader adaptive
    loader = DataLoader(
        url=CONFIG.get('url'), 
        download_dir=CONFIG.get('download_dir', 'data'),
        data_path=CONFIG.get('data_path')
    )
    df = loader.run()

    # ── Step 2: Clear Class Labels & Train/Test Isolation Split ──
    # We map target strings to numbers immediately to partition data smoothly
    X = df.drop(columns=['activity'], errors='ignore')
    y = df['activity'].astype(int)

    # Production Guardrail: Ensure both classes are present before training
    unique_classes = y.unique()
    if len(unique_classes) < 2:
        raise ValueError(
            f"CRITICAL STOP: Target vector 'y' only contains one class: {unique_classes}. "
            f"Please check if the column name matches 'activity'."
        )

    # Split data to isolate the test set completely before any preprocessing math
    X_train_raw, X_test_raw, y_train, y_test = train_test_split(
        X, y, 
        test_size=CONFIG['test_size'], 
        stratify=y, 
        random_state=CONFIG['random_state']
    )

    # ── Step 3: Feature Engineering & Processing Transformations ──
    # The Preprocessor class handles vector calculations and scaling operations
    prep = SensorPreprocessor(cols_to_drop=CONFIG['cols_to_drop'])
    
    # Process the training matrix and learn scaling parameters (.fit_transform)
    X_train_engineered = prep.fit_transform(X_train_raw)
    
    # Process the testing matrix using frozen training metadata statistics (.transform)
    X_test_engineered = prep.transform(X_test_raw)

    # ── Step 4: Extract Explicit Validation Boundaries to Prevent Leakage ──
    # We extract our validation slice strictly from the preprocessed training set
    X_train_final, X_val, y_train_final, y_val = train_test_split(
        X_train_engineered, y_train,
        test_size=CONFIG['validation_size'],
        stratify=y_train,
        random_state=CONFIG['random_state']
    )

    # ── Step 5: Construct Neural Network Architecture Layers ──
    # Pass the column shape count inside the expected 'meta' dictionary structure
    mock_meta = {"n_features_in_": X_train_final.shape[1]}
    model = build_ann_architecture(meta=mock_meta, learning_rate=CONFIG['learning_rate'])

    # ── Step 6: Train and Optimize via Optimization Callbacks ──
    # Standalone Trainer manages epochs, sets batches, and captures runtime histories
    trainer = Trainer(epochs=CONFIG['epochs'], batch_size=CONFIG['batch_size'])
    model, history = trainer.run(
        model=model, 
        X_train=X_train_final, 
        y_train=y_train_final, 
        validation_data=(X_val, y_val)
    )

    # ── Step 7: Comprehensive Model Performance Valuation ──
    # The Evaluator class handles matrix scoring, plots history curves, and builds confusion maps
    evaluator = Evaluator()
    results = evaluator.run(model, X_test_engineered, y_test, history, output_dir=CONFIG.get('reports_dir', 'reports'))

    # ── Step 8: Serialize and Save Assets cleanly ──
    # Safely unpack your paths directly from your central configuration dict
    model_path = CONFIG.get('model_save_path', 'models/best_model.keras')
    preprocessor_path = CONFIG.get('preprocessor_save_path', 'models/preprocessor.pkl')
    reports_dir = CONFIG.get('reports_dir', 'reports')

    # Dynamically extract parent directory names and create them on disk safely
    os.makedirs(os.path.dirname(model_path), exist_ok=True)
    os.makedirs(os.path.dirname(preprocessor_path), exist_ok=True)
    os.makedirs(reports_dir, exist_ok=True)
    
    # Save the deep neural network native structure and weights
    model.save(model_path)
    
    # Save the ENTIRE object pipeline class instance to maintain metadata parameters
    joblib.dump(prep, preprocessor_path)
    
    print(f"\n💾 Pipeline completed successfully!")
    print(f"└── Core production weights preserved at: '{model_path}'")
    print(f"└── Complete Preprocessing transformer saved to: '{preprocessor_path}'")
    print(f"└── Visual analysis reports written to:  '{reports_dir}/'")
    
if __name__ == "__main__":
    main()