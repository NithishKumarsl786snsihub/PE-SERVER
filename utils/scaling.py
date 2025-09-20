"""
Enhanced scaling utilities for data preprocessing

This module provides standardized scaling functionality for numeric features
with better error handling and feature tracking.
"""

from sklearn.preprocessing import StandardScaler
import pandas as pd
import numpy as np
from typing import List, Dict, Optional


class Standardizer(StandardScaler):
    """Enhanced standardizer with better error handling and feature tracking"""
    
    def __init__(self):
        super().__init__()
        self.numeric_cols_order: List[str] = []
        self.scaler_mean_: Dict[str, float] = {}
        self.scaler_scale_: Dict[str, float] = {}
        self.fitted = False

    def fit_transform_numeric(self, df: pd.DataFrame, exclude: str = "quantity") -> pd.DataFrame:
        """
        Fit and transform numeric columns
        
        Args:
            df: DataFrame to transform
            exclude: Column name to exclude from scaling
            
        Returns:
            DataFrame with scaled numeric columns
        """
        numeric_cols = df.select_dtypes(include=["number"]).columns.tolist()
        if exclude in numeric_cols:
            numeric_cols.remove(exclude)
        
        if not numeric_cols:
            return df
        
        # Fit and transform
        df[numeric_cols] = super().fit_transform(df[numeric_cols])
        
        # Store feature information
        self.numeric_cols_order = list(numeric_cols)
        self.fitted = True
        
        try:
            self.scaler_mean_ = {c: float(m) for c, m in zip(self.numeric_cols_order, self.mean_)}
            self.scaler_scale_ = {c: float(s) for c, s in zip(self.numeric_cols_order, self.scale_)}
        except Exception as e:
            print(f"Warning: Could not store scaling parameters: {e}")
            self.scaler_mean_, self.scaler_scale_ = {}, {}
        
        return df
    
    def transform_numeric(self, df: pd.DataFrame, exclude: str = "quantity") -> pd.DataFrame:
        """
        Transform numeric columns using fitted scaler
        
        Args:
            df: DataFrame to transform
            exclude: Column name to exclude from scaling
            
        Returns:
            DataFrame with scaled numeric columns
        """
        if not self.fitted:
            raise ValueError("Must fit before transform. Call fit_transform_numeric first.")
        
        numeric_cols = df.select_dtypes(include=["number"]).columns.tolist()
        if exclude in numeric_cols:
            numeric_cols.remove(exclude)
        
        if not numeric_cols:
            return df
        
        # Transform
        df[numeric_cols] = super().transform(df[numeric_cols])
        return df
    
    def inverse_transform_numeric(self, df: pd.DataFrame, exclude: str = "quantity") -> pd.DataFrame:
        """
        Inverse transform scaled numeric columns back to original scale
        
        Args:
            df: DataFrame with scaled values
            exclude: Column name to exclude from inverse transform
            
        Returns:
            DataFrame with original scale values
        """
        if not self.fitted:
            raise ValueError("Must fit before inverse transform")
        
        numeric_cols = df.select_dtypes(include=["number"]).columns.tolist()
        if exclude in numeric_cols:
            numeric_cols.remove(exclude)
        
        if not numeric_cols:
            return df
        
        # Inverse transform
        df[numeric_cols] = super().inverse_transform(df[numeric_cols])
        return df
    
    def get_scaling_params(self) -> Dict[str, any]:
        """Get scaling parameters for external use"""
        if not self.fitted:
            return {}
        
        return {
            'mean': self.scaler_mean_,
            'scale': self.scaler_scale_,
            'feature_names': self.numeric_cols_order
        }



