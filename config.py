# config.py
CONFIG = {
    # If using a local file, put the path here. If using a URL, set this to None.
    'data_path': 'data/historical_sensor_data.csv', 
    
    # If downloading from a web link, put the URL here. If using a local file, set this to None.
    'url': "https://example.com/historical_sensor_data.csv",

    # Execution directory structure paths
    'download_dir': "data",
    'model_save_path': "models/best_model.keras",
    'preprocessor_save_path': "models/preprocessor.pkl",
    'reports_dir': "reports",  # The unified home for plots and metrics
    
    # Splitting parameters
    'test_size': 0.2,            # 20% reserved for absolute final evaluation
    'validation_size': 0.15,     # 15% sliced from training for optimization callback tracking
    'random_state': 42,          # Sets fixed seed for reproducibility across all runs
    
    # Target columns to drop during initial preprocessing phase
    'cols_to_drop': ['date', 'time', 'username'],
    
    # Deep learning hyperparameters
    'epochs': 50,
    'batch_size': 256,
    'learning_rate': 0.001,

}