import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.preprocessing import StandardScaler
from config import CONFIG

class SensorPreprocessor(BaseEstimator, TransformerMixin):
    """
    Production-grade feature engineering and scaling transformer.
    Inherits from Scikit-Learn mixins to guarantee pipeline integration
    and prevent data leakage between data partitions.
    """
    def __init__(self, cols_to_drop=None):
        self.cols_to_drop = cols_to_drop or CONFIG.get('cols_to_drop')
        if self.cols_to_drop is None:
            raise ValueError("Configuration Error: 'cols_to_drop' must be provided via argument or CONFIG.")
        self.imputer = SimpleImputer(strategy='mean') # Handles NaNs
        self.scaler = StandardScaler()
        self.feature_names = None

    def fit(self, X: pd.DataFrame, y=None):
        X_engineered = self._clean_and_engineer(X)
        self.feature_names = X_engineered.columns.tolist()
        
        # 1. Fit the imputer on the engineered features to learn how to handle missing values
        self.imputer.fit(X_engineered)
        
        # 2. Impute the data to get a complete dataset for scaling
        X_imputed = self.imputer.transform(X_engineered)
        
        # 3. Fit the scaler on the imputed data
        self.scaler.fit(X_imputed)
        return self

    def transform(self, X: pd.DataFrame) -> np.ndarray:
        X_engineered = self._clean_and_engineer(X)
        X_imputed = self.imputer.transform(X_engineered)
        return self.scaler.transform(X_imputed)

    def _clean_and_engineer(self, df: pd.DataFrame) -> pd.DataFrame:
        df_copy = df.copy()
        
        # 1. Structural Guardrail: Drop metadata safely if they exist in the stream
        df_copy = df_copy.drop(columns=self.cols_to_drop, errors='ignore')
        
        # 2. Vector Magnitude Calculations (Total Movement Intensity)
        if 'acceleration_x' in df_copy.columns:
            df_copy['accel_magnitude'] = np.sqrt(
                df_copy['acceleration_x']**2 +
                df_copy['acceleration_y']**2 +
                df_copy['acceleration_z']**2
            )
            # 3. Production Safe Jerk Metric Calculation
            df_copy['accel_jerk'] = df_copy['accel_magnitude'].diff().fillna(0)

        if 'gyro_x' in df_copy.columns:
            df_copy['gyro_magnitude'] = np.sqrt(
                df_copy['gyro_x']**2 +
                df_copy['gyro_y']**2 +
                df_copy['gyro_z']**2
            )
        
        return df_copy