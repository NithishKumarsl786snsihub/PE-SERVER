"""
Enhanced Data Processing Service

This module handles data cleaning, preprocessing, and feature engineering
for the price elasticity analysis.
"""

import numpy as np
import pandas as pd
from typing import Dict, Any, Tuple, List
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score
import xgboost as xgb
import warnings
import math
warnings.filterwarnings('ignore')


class DataProcessor:
    """Enhanced data processor with proper separation of concerns"""
    
    def __init__(self):
        self.scaler = StandardScaler()
        self.label_encoders: Dict[str, LabelEncoder] = {}
        self.feature_columns: List[str] = []
        self.numeric_columns: List[str] = []
    
    def _clean_inf_nan_values(self, df: pd.DataFrame) -> pd.DataFrame:
        """Clean infinite and NaN values from DataFrame"""
        df_clean = df.copy()
        
        # Replace infinite values with NaN first
        df_clean = df_clean.replace([np.inf, -np.inf], np.nan)
        
        # For numeric columns, replace NaN with median
        for col in df_clean.select_dtypes(include=[np.number]).columns:
            if df_clean[col].isna().any():
                median_val = df_clean[col].median()
                if pd.isna(median_val):
                    # If median is also NaN, use 0
                    median_val = 0
                df_clean[col].fillna(median_val, inplace=True)
        
        # For categorical columns, replace NaN with 'Unknown'
        for col in df_clean.select_dtypes(include=['object']).columns:
            df_clean[col].fillna('Unknown', inplace=True)
        
        return df_clean
    
    def _safe_float(self, value: Any) -> float:
        """Convert value to safe float, handling inf and NaN"""
        if pd.isna(value) or np.isinf(value) or math.isnan(value) if hasattr(value, '__float__') else False:
            return 0.0
        try:
            result = float(value)
            if math.isinf(result) or math.isnan(result):
                return 0.0
            return result
        except (ValueError, TypeError):
            return 0.0
    
    def clean_data(self, df: pd.DataFrame) -> Tuple[pd.DataFrame, int]:
        """
        Clean and preprocess the dataset
        
        Returns:
            Tuple of (cleaned_dataframe, number_of_duplicates_removed)
        """
        if df is None or df.empty:
            raise ValueError("DataFrame is empty or None")
        
        # Create a copy to avoid modifying original
        cleaned_df = df.copy()
        
        # Store original length
        initial_rows = len(cleaned_df)
        
        # Clean infinite and NaN values first
        cleaned_df = self._clean_inf_nan_values(cleaned_df)
        
        # Handle missing values
        self._handle_missing_values(cleaned_df)
        
        # Remove duplicates
        cleaned_df = cleaned_df.drop_duplicates()
        removed_duplicates = initial_rows - len(cleaned_df)
        
        # Handle date columns
        self._process_date_columns(cleaned_df)
        
        # Validate required columns
        self._validate_required_columns(cleaned_df)
        
        return cleaned_df, removed_duplicates
    
    def _handle_missing_values(self, df: pd.DataFrame) -> None:
        """Handle missing values in the dataset"""
        # Numeric columns - fill with median
        numeric_cols = df.select_dtypes(include=[np.number]).columns
        for col in numeric_cols:
            if df[col].isna().any():
                median_val = df[col].median()
                df[col].fillna(median_val, inplace=True)
        
        # Categorical columns - fill with mode
        categorical_cols = df.select_dtypes(exclude=[np.number]).columns
        for col in categorical_cols:
            if df[col].isna().any():
                mode_val = df[col].mode()
                if not mode_val.empty:
                    df[col].fillna(mode_val[0], inplace=True)
                else:
                    df[col].fillna('Unknown', inplace=True)
    
    def _process_date_columns(self, df: pd.DataFrame) -> None:
        """Process date columns and extract features"""
        if 'date' in df.columns:
            df['date'] = pd.to_datetime(df['date'], errors='coerce')
            # Remove rows with invalid dates
            df.dropna(subset=['date'], inplace=True)
    
    def _validate_required_columns(self, df: pd.DataFrame) -> None:
        """Validate that required columns exist"""
        required_cols = ['price', 'quantity']
        missing_cols = [col for col in required_cols if col not in df.columns]
        if missing_cols:
            raise ValueError(f"Missing required columns: {missing_cols}")
    
    def prepare_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Prepare features for machine learning models
        
        Returns:
            DataFrame with processed features
        """
        feature_df = df.copy()
        
        # Clean infinite and NaN values first
        feature_df = self._clean_inf_nan_values(feature_df)
        
        # Extract date features
        if 'date' in feature_df.columns:
            feature_df = self._extract_date_features(feature_df)
        
        # Encode categorical variables
        feature_df = self._encode_categorical_variables(feature_df)
        
        # Scale numeric features
        feature_df = self._scale_numeric_features(feature_df)
        
        return feature_df
    
    def _extract_date_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Extract date-based features"""
        if 'date' not in df.columns:
            return df
        
        # Ensure date column is properly converted to datetime
        if not pd.api.types.is_datetime64_any_dtype(df['date']):
            df['date'] = pd.to_datetime(df['date'], errors='coerce')
        
        # Check if we have valid datetime data
        if df['date'].isna().all():
            # If no valid dates, create dummy date features
            df['year'] = 2023
            df['month'] = 6
            df['day'] = 15
            df['day_of_week'] = 3
            df['is_weekend'] = 0
            df['quarter'] = 2
        else:
            # Extract date features
            df['year'] = df['date'].dt.year
            df['month'] = df['date'].dt.month
            df['day'] = df['date'].dt.day
            df['day_of_week'] = df['date'].dt.dayofweek
            df['is_weekend'] = (df['day_of_week'] >= 5).astype(int)
            df['quarter'] = df['date'].dt.quarter
        
        # Drop original date column
        df = df.drop('date', axis=1)
        
        return df
    
    def _encode_categorical_variables(self, df: pd.DataFrame) -> pd.DataFrame:
        """Encode categorical variables using label encoding"""
        for col in df.columns:
            if col == 'quantity':  # Skip target variable
                continue
            
            if df[col].dtype == 'object' or df[col].dtype.name == 'category':
                if col not in self.label_encoders:
                    self.label_encoders[col] = LabelEncoder()
                    df[col] = self.label_encoders[col].fit_transform(df[col].astype(str).fillna(''))
                else:
                    # Handle new categories
                    le = self.label_encoders[col]
                    values = df[col].astype(str).fillna('')
                    known_classes = set(le.classes_)
                    new_classes = set(values.unique()) - known_classes
                    
                    if new_classes:
                        # Extend classes
                        le.classes_ = np.concatenate([le.classes_, np.array(list(new_classes), dtype=le.classes_.dtype)])
                    
                    df[col] = le.transform(values)
            
            elif df[col].dtype == bool:
                df[col] = df[col].astype(int)
        
        return df
    
    def _scale_numeric_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Scale numeric features (excluding target variable)"""
        # Identify numeric columns (excluding target)
        numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
        if 'quantity' in numeric_cols:
            numeric_cols.remove('quantity')
        
        if not numeric_cols:
            return df
        
        # Store column order for later use
        self.numeric_columns = numeric_cols
        
        # Scale features
        df[numeric_cols] = self.scaler.fit_transform(df[numeric_cols])
        
        return df
    
    def train_demand_model(self, df: pd.DataFrame, elasticity_insights: Dict[str, Any] = None) -> Dict[str, Any]:
        """
        Train enhanced XGBoost model for demand prediction using Double ML insights
        
        Args:
            df: Input DataFrame
            elasticity_insights: Elasticity analysis results for feature engineering
            
        Returns:
            Dictionary containing model results and metrics
        """
        if 'quantity' not in df.columns:
            raise ValueError("Dataset must contain 'quantity' column for demand prediction")
        
        # Prepare features
        feature_df = self.prepare_features(df)
        
        # Enhanced feature engineering based on elasticity insights
        if elasticity_insights:
            feature_df = self._enhance_features_with_elasticity(feature_df, elasticity_insights)
        
        # Define features and target
        target = 'quantity'
        features = [col for col in feature_df.columns if col != target]
        self.feature_columns = features
        
        X = feature_df[features]
        y = feature_df[target]
        
        # Enhanced data splitting with stratification if possible
        if 'region' in df.columns and len(df['region'].unique()) > 1:
            # Stratified split by region for better validation
            X_train, X_test, y_train, y_test = train_test_split(
                X, y, test_size=0.2, random_state=42, shuffle=True,
                stratify=df['region'] if len(df['region'].unique()) <= 10 else None
            )
        else:
            X_train, X_test, y_train, y_test = train_test_split(
                X, y, test_size=0.2, random_state=42, shuffle=True
            )
        
        # Try XGBoost first, fallback to Linear Regression if it fails
        try:
            # Basic XGBoost configuration to avoid early stopping issues
            xgb_model = xgb.XGBRegressor(
                n_estimators=100,
                learning_rate=0.1,
                max_depth=4,
                random_state=42,
                n_jobs=1  # Use single thread to avoid conflicts
            )
            
            # Simple training without any advanced features
            xgb_model.fit(X_train, y_train)
            use_xgboost = True
            
        except Exception as e:
            print(f"XGBoost training failed: {e}. Using Linear Regression fallback.")
            # Fallback to Linear Regression
            xgb_model = LinearRegression()
            xgb_model.fit(X_train, y_train)
            use_xgboost = False
        
        # Make predictions
        train_pred = xgb_model.predict(X_train)
        test_pred = xgb_model.predict(X_test)
        
        # Calculate comprehensive metrics
        train_rmse = np.sqrt(mean_squared_error(y_train, train_pred))
        test_rmse = np.sqrt(mean_squared_error(y_test, test_pred))
        train_r2 = r2_score(y_train, train_pred)
        test_r2 = r2_score(y_test, test_pred)
        
        # Calculate MAPE (Mean Absolute Percentage Error)
        train_mape = np.mean(np.abs((y_train - train_pred) / y_train)) * 100
        test_mape = np.mean(np.abs((y_test - test_pred) / y_test)) * 100
        
        # Baseline Linear Regression
        baseline_model = LinearRegression()
        baseline_model.fit(X_train, y_train)
        baseline_train_pred = baseline_model.predict(X_train)
        baseline_test_pred = baseline_model.predict(X_test)
        baseline_train_rmse = np.sqrt(mean_squared_error(y_train, baseline_train_pred))
        baseline_test_rmse = np.sqrt(mean_squared_error(y_test, baseline_test_pred))
        
        # Feature importance with multiple methods
        if use_xgboost and hasattr(xgb_model, 'feature_importances_'):
            feature_importance = {feature: self._safe_float(importance) for feature, importance in zip(features, xgb_model.feature_importances_)}
        else:
            # For Linear Regression, use coefficient magnitudes as importance
            if hasattr(xgb_model, 'coef_'):
                feature_importance = {feature: self._safe_float(importance) for feature, importance in zip(features, np.abs(xgb_model.coef_))}
            else:
                feature_importance = {feature: 0.0 for feature in features}
        
        # Cross-validation with basic XGBoost configuration
        xgb_cv_model = xgb.XGBRegressor(
            n_estimators=100,
            learning_rate=0.1,
            max_depth=4,
            random_state=42,
            n_jobs=1
        )
        
        try:
            cv_scores_rmse = cross_val_score(xgb_cv_model, X, y, cv=5, scoring='neg_mean_squared_error', error_score='raise')
            cv_scores_r2 = cross_val_score(xgb_cv_model, X, y, cv=5, scoring='r2', error_score='raise')
            cv_rmse = np.sqrt(-cv_scores_rmse.mean())
            cv_r2 = cv_scores_r2.mean()
        except Exception as e:
            # Fallback to Linear Regression if XGBoost fails
            print(f"XGBoost cross-validation failed: {e}. Using Linear Regression fallback.")
            lr_cv_model = LinearRegression()
            cv_scores_rmse = cross_val_score(lr_cv_model, X, y, cv=5, scoring='neg_mean_squared_error')
            cv_scores_r2 = cross_val_score(lr_cv_model, X, y, cv=5, scoring='r2')
            cv_rmse = np.sqrt(-cv_scores_rmse.mean())
            cv_r2 = cv_scores_r2.mean()
        
        # Calculate prediction confidence based on model stability
        prediction_confidence = self._calculate_prediction_confidence(
            cv_scores_rmse, test_r2, len(df)
        )
        
        return {
            "model": xgb_model,
            "features": features,
            "train_rmse": self._safe_float(train_rmse),
            "test_rmse": self._safe_float(test_rmse),
            "train_r2": self._safe_float(train_r2),
            "test_r2": self._safe_float(test_r2),
            "train_mape": self._safe_float(train_mape),
            "test_mape": self._safe_float(test_mape),
            "cv_rmse": self._safe_float(cv_rmse),
            "cv_r2": self._safe_float(cv_r2),
            "feature_importance": feature_importance,
            "prediction_confidence": self._safe_float(prediction_confidence),
            "baseline_linear": {
                "train_rmse": self._safe_float(baseline_train_rmse),
                "test_rmse": self._safe_float(baseline_test_rmse)
            }
        }
    
    def predict_demand(self, model_results: Dict[str, Any], prediction_dates: List[pd.Timestamp], 
                      base_features: Dict[str, Any] = None) -> List[Dict[str, Any]]:
        """
        Generate demand predictions for given dates
        
        Args:
            model_results: Results from train_demand_model
            prediction_dates: List of dates to predict for
            base_features: Base feature values for prediction
        
        Returns:
            List of prediction dictionaries
        """
        model = model_results["model"]
        features = model_results["features"]
        
        predictions = []
        
        for pred_date in prediction_dates:
            # Create feature vector
            feature_vector = self._create_prediction_features(pred_date, features, base_features)
            
            # Make prediction
            predicted_quantity = self._safe_float(model.predict([feature_vector])[0])
            
            # Calculate enhanced confidence using Double ML insights
            base_confidence = self._safe_float(model_results.get('prediction_confidence', 0.5))
            test_rmse = self._safe_float(model_results.get('test_rmse', 0.0))
            
            # Adjust confidence based on prediction magnitude and model performance
            if abs(predicted_quantity) > 0:
                rmse_ratio = test_rmse / abs(predicted_quantity)
                confidence = base_confidence * (1 - min(0.5, rmse_ratio))
            else:
                confidence = base_confidence * 0.5
            
            # Ensure confidence is within reasonable bounds
            confidence = self._safe_float(max(0.3, min(0.95, confidence)))
            
            predictions.append({
                "date": pred_date.strftime("%Y-%m-%d"),
                "predicted_quantity": predicted_quantity,
                "confidence": confidence
            })
        
        return predictions
    
    def _create_prediction_features(self, pred_date: pd.Timestamp, features: List[str], 
                                  base_features: Dict[str, Any] = None) -> List[float]:
        """Create feature vector for prediction"""
        feature_vector = []
        
        for feature in features:
            if feature == 'year':
                feature_vector.append(pred_date.year)
            elif feature == 'month':
                feature_vector.append(pred_date.month)
            elif feature == 'day':
                feature_vector.append(pred_date.day)
            elif feature == 'day_of_week':
                feature_vector.append(pred_date.weekday())
            elif feature == 'is_weekend':
                feature_vector.append(1 if pred_date.weekday() >= 5 else 0)
            elif feature == 'quarter':
                feature_vector.append(pred_date.quarter)
            elif base_features and feature in base_features:
                feature_vector.append(base_features[feature])
            else:
                # Default value for unknown features
                feature_vector.append(0.0)
        
        return feature_vector
    
    def _enhance_features_with_elasticity(self, df: pd.DataFrame, elasticity_insights: Dict[str, Any]) -> pd.DataFrame:
        """Enhance features using Double ML elasticity insights"""
        enhanced_df = df.copy()
        
        # Add price-elasticity interaction features
        if 'price' in enhanced_df.columns:
            # Price squared (for non-linear price effects)
            enhanced_df['price_squared'] = enhanced_df['price'] ** 2
            
            # Price elasticity interaction (if we have regional elasticity)
            if 'region' in enhanced_df.columns and 'elasticity_by_region' in elasticity_insights:
                region_elasticity = elasticity_insights['elasticity_by_region']
                enhanced_df['price_elasticity_interaction'] = enhanced_df['price'] * enhanced_df['region'].map(
                    lambda x: region_elasticity.get(x, 0) if x in region_elasticity else 0
                )
        
        # Add confidence-weighted features based on Double ML confidence
        if 'confidence_score' in elasticity_insights:
            confidence = elasticity_insights['confidence_score']
            if confidence > 0.7:  # High confidence - add more complex features
                if 'price' in enhanced_df.columns and 'quantity' in enhanced_df.columns:
                    # Price-quantity ratio
                    enhanced_df['price_quantity_ratio'] = enhanced_df['price'] / (enhanced_df['quantity'] + 1e-6)
                    
                    # Moving average features (if we have enough data)
                    if len(enhanced_df) > 10:
                        enhanced_df['price_ma_3'] = enhanced_df['price'].rolling(window=3, min_periods=1).mean()
                        enhanced_df['quantity_ma_3'] = enhanced_df['quantity'].rolling(window=3, min_periods=1).mean()
        
        # Add seasonal features if date information is available
        if 'month' in enhanced_df.columns:
            # Seasonal price effects
            enhanced_df['seasonal_price'] = enhanced_df['price'] * np.sin(2 * np.pi * enhanced_df['month'] / 12)
            enhanced_df['seasonal_quantity'] = enhanced_df['quantity'] * np.cos(2 * np.pi * enhanced_df['month'] / 12)
        
        return enhanced_df
    
    def _calculate_prediction_confidence(self, cv_scores: np.ndarray, test_r2: float, n_obs: int) -> float:
        """Calculate prediction confidence based on model stability and performance"""
        # Model stability (lower variance in CV scores = higher confidence)
        cv_std = self._safe_float(np.std(cv_scores))
        cv_mean = self._safe_float(np.mean(cv_scores))
        stability_score = max(0, 1 - (cv_std / (abs(cv_mean) + 1e-6)))
        
        # Model performance (higher R² = higher confidence)
        performance_score = max(0, self._safe_float(test_r2))
        
        # Sample size (more data = higher confidence)
        sample_size_score = min(1.0, self._safe_float(n_obs) / 200)  # Normalize to 200+ observations
        
        # Combine scores with weights
        confidence = (
            stability_score * 0.4 + 
            performance_score * 0.4 + 
            sample_size_score * 0.2
        )
        
        return self._safe_float(max(0.0, min(1.0, confidence)))
