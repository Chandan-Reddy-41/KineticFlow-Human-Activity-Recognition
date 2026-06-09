# tests/test_model.py
import pytest
import numpy as np
import tensorflow as tf
from config import CONFIG  # Keep single source of truth connected
from src.model import build_ann_architecture

def _get_dynamic_feature_count():
    """
    Helper function to calculate the exact feature space size.
    6 Base Sensors (accel_x/y/z, gyro_x/y/z) - Dropped Metadata + Engineered features.
    """
    base_sensor_columns = 6
    dropped_cols_count = len(CONFIG.get('cols_to_drop', []))
    engineered_features_count = 4  # accel_magnitude, gyro_magnitude, accel_jerk, gyro_jerk
    
    total_expected_features = base_sensor_columns - dropped_cols_count + engineered_features_count
    return total_expected_features

def test_model_layer_dimensions():
    """Ensure the input layer shapes match the specified n_features_in_ metadata dynamically."""
    # Calculate the feature size automatically using your CONFIG state
    dynamic_features = _get_dynamic_feature_count()
    
    mock_meta = {"n_features_in_": dynamic_features}
    model = build_ann_architecture(meta=mock_meta, learning_rate=CONFIG.get('learning_rate', 0.001))
    
    # Compute output shape by passing a dummy matrix to initialize the network graph
    dummy_input = np.zeros((1, dynamic_features))
    model(dummy_input)  
    
    # Extract the true input tensor dimensions from the constructed graph model layout
    input_shape = model.inputs[0].shape
    
    # Assert it correctly mapped your dynamic configuration requirements
    assert input_shape == (None, dynamic_features)

def test_model_output_activation():
    """Ensure the final classification output layer uses a single neuron Sigmoid setup."""
    dynamic_features = _get_dynamic_feature_count()
    mock_meta = {"n_features_in_": dynamic_features}
    
    model = build_ann_architecture(meta=mock_meta)
    
    # Extract the terminal output layer (-1 index position)
    output_layer = model.layers[-1]
    
    # Confirm structural binary expectations (1 output classification probability node)
    assert output_layer.units == 1
    assert output_layer.activation.__name__ == 'sigmoid'