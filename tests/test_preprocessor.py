import pytest
import pandas as pd
import numpy as np
from config import CONFIG
from src.preprocessor import SensorPreprocessor

def test_drop_columns_behavior():
    """Ensure structural metadata columns are dropped completely based on CONFIG."""
    mock_data = pd.DataFrame({
        'date': ['2026-06-01'], 'time': ['12:00:00'], 'username': ['test_user'],
        'acceleration_x': [1.0], 'acceleration_y': [1.0], 'acceleration_z': [1.0],
        'gyro_x': [1.0], 'gyro_y': [1.0], 'gyro_z': [1.0]
    })
    
    prep = SensorPreprocessor(cols_to_drop=CONFIG.get('cols_to_drop'))
    processed_df = prep._clean_and_engineer(mock_data)
    
    for col in CONFIG.get('cols_to_drop', []):
        assert col not in processed_df.columns
        
    assert 'acceleration_x' in processed_df.columns

def test_imputation_logic():
    """Verify that NaNs are replaced by the mean during fit/transform."""
    # Create a scenario where the mean of acceleration_x is exactly 2.0
    mock_data = pd.DataFrame({
        'acceleration_x': [1.0, 3.0, np.nan], # (1+3)/2 = 2.0
        'acceleration_y': [1.0, 1.0, 1.0],
        'acceleration_z': [1.0, 1.0, 1.0],
        'gyro_x': [0.1, 0.1, 0.1], 
        'gyro_y': [0.1, 0.1, 0.1], 
        'gyro_z': [0.1, 0.1, 0.1]
    })
    
    prep = SensorPreprocessor(cols_to_drop=[])
    prep.fit(mock_data)
    
    # Verify the imputer learned the mean of 2.0
    assert prep.imputer.statistics_[0] == 2.0
    
    # Verify transform removes all NaNs
    transformed = prep.transform(mock_data)
    assert not np.isnan(transformed).any()

def test_pipeline_integration():
    """Verify that fit and transform lifecycle runs cleanly using the CONFIG variable."""
    mock_data = pd.DataFrame({
        'date': ['2026-06-01', '2026-06-01', '2026-06-01'], 
        'time': ['12:00:00', '12:01:00', '12:02:00'], 
        'username': ['user1', 'user1', 'user1'],
        'acceleration_x': [1.0, 2.0, 1.5], 
        'acceleration_y': [2.0, 3.0, 2.5], 
        'acceleration_z': [3.0, 4.0, 3.5],
        'gyro_x': [0.1, 0.2, 0.15], 
        'gyro_y': [0.2, 0.3, 0.25], 
        'gyro_z': [0.3, 0.4, 0.35]
    })
    
    prep = SensorPreprocessor(cols_to_drop=CONFIG.get('cols_to_drop'))
    
    # 1. Fit Phase
    prep.fit(mock_data)
    assert prep.feature_names is not None
    
    # Ensure none of the config-specified columns leaked into feature names tracking
    for col in CONFIG.get('cols_to_drop', []):
        assert col not in prep.feature_names
    
    # 2. Transform Phase
    scaled_output = prep.transform(mock_data)
    assert isinstance(scaled_output, np.ndarray)
    assert scaled_output.shape[1] == len(prep.feature_names)