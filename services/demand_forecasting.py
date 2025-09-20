"""
Advanced Demand Forecasting Service

This module provides comprehensive demand forecasting using:
- XGBoost for feature-based predictions
- Prophet for time series forecasting
- Ensemble methods for improved accuracy
- External data integration (weather, calendar, competitor data)
"""

import numpy as np
import pandas as pd
from typing import Dict, Any, List, Tuple, Optional
from datetime import datetime, timedelta
import warnings
warnings.filterwarnings('ignore')

# XGBoost and Prophet imports
import xgboost as xgb
from prophet import Prophet
from prophet.plot import plot_plotly, plot_components_plotly
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from sklearn.ensemble import RandomForestRegressor

# External data service
from .external_data_service import ExternalDataService


class DemandForecastingService:
    """Advanced demand forecasting with ensemble methods and external data integration"""
    
    def __init__(self):
        self.external_service = ExternalDataService()
        self.scaler = StandardScaler()
        self.label_encoders = {}
        self.models = {}
        self.feature_importance = {}
        
    def forecast_demand(self, df: pd.DataFrame, product_filter: Optional[Dict[str, Any]] = None, 
                       forecast_days: int = 30, include_external_data: bool = True) -> Dict[str, Any]:
        """
        Generate comprehensive demand forecast for specific products
        
        Args:
            df: Input DataFrame with historical data
            product_filter: Dictionary to filter products (e.g., {'SKU': 'SKU_001', 'Category': 'Saree'})
            forecast_days: Number of days to forecast
            include_external_data: Whether to include external data (weather, competitor, etc.)
            
        Returns:
            Dictionary containing forecast results, confidence intervals, and insights
        """
        try:
            # Filter data by product if specified
            if product_filter:
                filtered_df = self._filter_by_product(df, product_filter)
            else:
                filtered_df = df.copy()
            
            if filtered_df.empty:
                return self._create_empty_forecast(forecast_days)
            
            # Prepare data for forecasting
            prepared_data = self._prepare_forecasting_data(filtered_df, include_external_data)
            
            # Generate forecasts using ensemble methods
            xgb_forecast = self._xgboost_forecast(prepared_data, forecast_days)
            prophet_forecast = self._prophet_forecast(prepared_data, forecast_days)
            
            # Create ensemble forecast
            ensemble_forecast = self._create_ensemble_forecast(
                xgb_forecast, prophet_forecast, prepared_data
            )
            
            # Calculate confidence intervals
            confidence_intervals = self._calculate_confidence_intervals(
                ensemble_forecast, prepared_data
            )
            
            # Generate insights and recommendations
            insights = self._generate_forecast_insights(
                ensemble_forecast, prepared_data, product_filter
            )
            
            return {
                "forecast": ensemble_forecast,
                "confidence_intervals": confidence_intervals,
                "insights": insights,
                "model_performance": self._evaluate_models(prepared_data),
                "external_factors": self._get_external_factors(include_external_data),
                "product_info": self._get_product_info(filtered_df, product_filter)
            }
            
        except Exception as e:
            print(f"Error in demand forecasting: {e}")
            return self._create_error_forecast(str(e), forecast_days)
    
    def _filter_by_product(self, df: pd.DataFrame, product_filter: Dict[str, Any]) -> pd.DataFrame:
        """Filter DataFrame by product criteria"""
        filtered_df = df.copy()
        
        for key, value in product_filter.items():
            if key in filtered_df.columns:
                if isinstance(value, list):
                    filtered_df = filtered_df[filtered_df[key].isin(value)]
                else:
                    filtered_df = filtered_df[filtered_df[key] == value]
        
        return filtered_df
    
    def _prepare_forecasting_data(self, df: pd.DataFrame, include_external_data: bool) -> pd.DataFrame:
        """Prepare data for forecasting with feature engineering"""
        prepared_df = df.copy()
        
        # Ensure date column is datetime
        if 'date' in prepared_df.columns:
            prepared_df['date'] = pd.to_datetime(prepared_df['date'])
        elif 'Date' in prepared_df.columns:
            prepared_df['date'] = pd.to_datetime(prepared_df['Date'])
            prepared_df = prepared_df.rename(columns={'Date': 'date'})
        else:
            # If no date column, create one
            prepared_df['date'] = pd.date_range('2024-01-01', periods=len(prepared_df), freq='D')
        
        # Ensure quantity column exists
        if 'quantity' not in prepared_df.columns and 'QuantitySold' in prepared_df.columns:
            prepared_df['quantity'] = prepared_df['QuantitySold']
        elif 'quantity' not in prepared_df.columns:
            # If no quantity column, create one with zeros
            prepared_df['quantity'] = 0
        
        # Ensure price column exists
        if 'price' not in prepared_df.columns and 'Price' in prepared_df.columns:
            prepared_df['price'] = prepared_df['Price']
        elif 'price' not in prepared_df.columns:
            # If no price column, create one with random values
            prepared_df['price'] = np.random.uniform(100, 1000, len(prepared_df))
        
        # Remove zero quantity rows for better elasticity calculation
        prepared_df = prepared_df[prepared_df['quantity'] > 0]
        
        if prepared_df.empty:
            return prepared_df
        
        # Ensure unique column names to avoid duplicate keys
        cols = prepared_df.columns.tolist()
        unique_cols = []
        for i, col in enumerate(cols):
            if cols.count(col) > 1:
                unique_cols.append(f"{col}_{i}")
            else:
                unique_cols.append(col)
        prepared_df.columns = unique_cols
        
        # Feature engineering
        prepared_df = self._engineer_features(prepared_df)
        
        # Add external data if requested
        if include_external_data:
            prepared_df = self._add_external_data(prepared_df)
        
        # Sort by date
        prepared_df = prepared_df.sort_values('date').reset_index(drop=True)
        
        return prepared_df
    
    def _engineer_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Engineer features for better forecasting"""
        feature_df = df.copy()
        
        # Time-based features
        if 'date' in feature_df.columns:
            # Ensure date column is datetime
            if not pd.api.types.is_datetime64_any_dtype(feature_df['date']):
                feature_df['date'] = pd.to_datetime(feature_df['date'])
            
            feature_df['year'] = feature_df['date'].dt.year
            feature_df['month'] = feature_df['date'].dt.month
            feature_df['day'] = feature_df['date'].dt.day
            feature_df['day_of_week'] = feature_df['date'].dt.dayofweek
            feature_df['is_weekend'] = (feature_df['day_of_week'] >= 5).astype(int)
            feature_df['quarter'] = feature_df['date'].dt.quarter
            feature_df['is_month_start'] = feature_df['date'].dt.is_month_start.astype(int)
            feature_df['is_month_end'] = feature_df['date'].dt.is_month_end.astype(int)
        
        # Price features
        if 'price' in feature_df.columns:
            feature_df['price_log'] = np.log1p(feature_df['price'])
            feature_df['price_squared'] = feature_df['price'] ** 2
            feature_df['price_ma_7'] = feature_df['price'].rolling(window=7, min_periods=1).mean()
            feature_df['price_ma_30'] = feature_df['price'].rolling(window=30, min_periods=1).mean()
        
        # Quantity features
        if 'quantity' in feature_df.columns:
            feature_df['quantity_log'] = np.log1p(feature_df['quantity'])
            feature_df['quantity_ma_7'] = feature_df['quantity'].rolling(window=7, min_periods=1).mean()
            feature_df['quantity_ma_30'] = feature_df['quantity'].rolling(window=30, min_periods=1).mean()
            feature_df['quantity_std_7'] = feature_df['quantity'].rolling(window=7, min_periods=1).std()
        
        # Price-Quantity relationship
        if 'price' in feature_df.columns and 'quantity' in feature_df.columns:
            feature_df['price_quantity_ratio'] = feature_df['price'] / (feature_df['quantity'] + 1e-6)
            feature_df['price_elasticity_7'] = self._calculate_rolling_elasticity(
                feature_df, 'price', 'quantity', window=7
            )
        
        # Lag features
        for lag in [1, 7, 14, 30]:
            if 'quantity' in feature_df.columns:
                feature_df[f'quantity_lag_{lag}'] = feature_df['quantity'].shift(lag)
            if 'price' in feature_df.columns:
                feature_df[f'price_lag_{lag}'] = feature_df['price'].shift(lag)
        
        # Categorical encoding
        categorical_cols = ['Category', 'Brand', 'Region', 'Season', 'PromoType']
        for col in categorical_cols:
            if col in feature_df.columns:
                if col not in self.label_encoders:
                    self.label_encoders[col] = LabelEncoder()
                    feature_df[f'{col}_encoded'] = self.label_encoders[col].fit_transform(
                        feature_df[col].astype(str).fillna('Unknown')
                    )
                else:
                    feature_df[f'{col}_encoded'] = self.label_encoders[col].transform(
                        feature_df[col].astype(str).fillna('Unknown')
                    )
        
        return feature_df
    
    def _calculate_rolling_elasticity(self, df: pd.DataFrame, price_col: str, 
                                    quantity_col: str, window: int = 7) -> pd.Series:
        """Calculate rolling price elasticity"""
        elasticity = []
        
        for i in range(len(df)):
            start_idx = max(0, i - window + 1)
            window_data = df.iloc[start_idx:i+1]
            
            if len(window_data) < 2:
                elasticity.append(0)
                continue
            
            # Calculate percentage changes
            price_changes = window_data[price_col].pct_change().dropna()
            quantity_changes = window_data[quantity_col].pct_change().dropna()
            
            if len(price_changes) == 0 or len(quantity_changes) == 0:
                elasticity.append(0)
                continue
            
            # Calculate elasticity
            if price_changes.std() > 1e-6:
                corr = price_changes.corr(quantity_changes)
                price_std = price_changes.std()
                quantity_std = quantity_changes.std()
                elasticity_val = corr * (quantity_std / price_std) if price_std > 0 else 0
                elasticity.append(elasticity_val)
            else:
                elasticity.append(0)
        
        return pd.Series(elasticity, index=df.index)
    
    def _add_external_data(self, df: pd.DataFrame) -> pd.DataFrame:
        """Add external data (weather, competitor, etc.)"""
        external_df = df.copy()
        
        try:
            # Get weather data
            weather_data = self.external_service.get_weather_data(days=len(df))
            if weather_data and 'daily' in weather_data:
                weather_df = pd.DataFrame(weather_data['daily'])
                if not weather_df.empty and 'date' in weather_df.columns:
                    # Ensure date column is datetime
                    weather_df['date'] = pd.to_datetime(weather_df['date'])
                    external_df = external_df.merge(
                        weather_df[['date', 'temperature', 'precipitation', 'humidity']], 
                        on='date', how='left'
                    )
            
            # Get competitor data
            competitor_data = self.external_service.get_competitor_data("general")
            if competitor_data:
                for key, value in competitor_data.items():
                    if isinstance(value, (int, float)):
                        external_df[f'competitor_{key}'] = value
            
            # Add calendar features
            if 'date' in external_df.columns:
                external_df['is_holiday'] = external_df['date'].dt.month.isin([12, 1, 2, 7, 8]).astype(int)
                external_df['is_peak_season'] = external_df['date'].dt.month.isin([11, 12, 1, 2]).astype(int)
            
        except Exception as e:
            print(f"Warning: Could not add external data: {e}")
        
        return external_df
    
    def _xgboost_forecast(self, df: pd.DataFrame, forecast_days: int) -> Dict[str, Any]:
        """Generate forecast using XGBoost"""
        try:
            if df.empty or 'quantity' not in df.columns:
                return self._create_empty_forecast_data(forecast_days)
            
            # Ensure date column exists
            if 'date' not in df.columns:
                df['date'] = pd.date_range('2024-01-01', periods=len(df), freq='D')
            
            # Prepare features
            feature_cols = [col for col in df.columns if col not in ['quantity', 'date', 'ds', 'y']]
            X = df[feature_cols].fillna(0)
            y = df['quantity']
            
            # Remove infinite values
            X = X.replace([np.inf, -np.inf], 0)
            
            # Train XGBoost model
            xgb_model = xgb.XGBRegressor(
                n_estimators=200,
                learning_rate=0.1,
                max_depth=6,
                random_state=42,
                n_jobs=1
            )
            
            xgb_model.fit(X, y)
            
            # Generate future features
            future_dates = pd.date_range(start=df['date'].max() + timedelta(days=1), periods=forecast_days)
            future_df = self._create_future_features(df, future_dates, feature_cols)
            
            # Make predictions
            future_X = future_df[feature_cols].fillna(0)
            future_X = future_X.replace([np.inf, -np.inf], 0)
            
            predictions = xgb_model.predict(future_X)
            
            # Store model and feature importance
            self.models['xgboost'] = xgb_model
            self.feature_importance['xgboost'] = dict(zip(feature_cols, xgb_model.feature_importances_))
            
            return {
                'dates': future_dates,
                'predictions': predictions.tolist(),
                'model': 'XGBoost'
            }
            
        except Exception as e:
            print(f"XGBoost forecast error: {e}")
            return self._create_empty_forecast_data(forecast_days)
    
    def _prophet_forecast(self, df: pd.DataFrame, forecast_days: int) -> Dict[str, Any]:
        """Generate forecast using Prophet"""
        try:
            if df.empty or 'quantity' not in df.columns:
                return self._create_empty_forecast_data(forecast_days)
            
            # Prepare data for Prophet
            if 'date' not in df.columns:
                # If no date column, create one
                df['date'] = pd.date_range('2024-01-01', periods=len(df), freq='D')
            
            prophet_df = df[['date', 'quantity']].copy()
            prophet_df.columns = ['ds', 'y']
            prophet_df = prophet_df.dropna()
            
            if prophet_df.empty:
                return self._create_empty_forecast_data(forecast_days)
            
            # Initialize and fit Prophet model
            model = Prophet(
                yearly_seasonality=True,
                weekly_seasonality=True,
                daily_seasonality=False,
                seasonality_mode='multiplicative',
                changepoint_prior_scale=0.05,
                seasonality_prior_scale=10.0
            )
            
            # Add additional regressors if available
            if 'price' in df.columns:
                model.add_regressor('price')
                prophet_df['price'] = df['price'].values[:len(prophet_df)]
            
            if 'is_holiday' in df.columns:
                model.add_regressor('is_holiday')
                prophet_df['is_holiday'] = df['is_holiday'].values[:len(prophet_df)]
            
            model.fit(prophet_df)
            
            # Create future dataframe
            future = model.make_future_dataframe(periods=forecast_days)
            
            # Add regressors to future dataframe
            if 'price' in df.columns:
                last_price = df['price'].iloc[-1]
                future['price'] = [last_price] * len(future)
            
            if 'is_holiday' in df.columns:
                future['is_holiday'] = 0  # Assume no holidays in future
            
            # Make forecast
            forecast = model.predict(future)
            
            # Extract future predictions
            future_forecast = forecast.tail(forecast_days)
            
            # Store model
            self.models['prophet'] = model
            
            return {
                'dates': future_forecast['ds'],
                'predictions': future_forecast['yhat'].tolist(),
                'lower_bound': future_forecast['yhat_lower'].tolist(),
                'upper_bound': future_forecast['yhat_upper'].tolist(),
                'model': 'Prophet'
            }
            
        except Exception as e:
            print(f"Prophet forecast error: {e}")
            return self._create_empty_forecast_data(forecast_days)
    
    def _create_future_features(self, df: pd.DataFrame, future_dates: pd.DatetimeIndex, 
                               feature_cols: List[str]) -> pd.DataFrame:
        """Create feature matrix for future dates"""
        future_df = pd.DataFrame({'date': future_dates})
        
        # Ensure date column is datetime
        if not pd.api.types.is_datetime64_any_dtype(future_df['date']):
            future_df['date'] = pd.to_datetime(future_df['date'])
        
        # Add time-based features
        future_df['year'] = future_df['date'].dt.year
        future_df['month'] = future_df['date'].dt.month
        future_df['day'] = future_df['date'].dt.day
        future_df['day_of_week'] = future_df['date'].dt.dayofweek
        future_df['is_weekend'] = (future_df['day_of_week'] >= 5).astype(int)
        future_df['quarter'] = future_df['date'].dt.quarter
        future_df['is_month_start'] = future_df['date'].dt.is_month_start.astype(int)
        future_df['is_month_end'] = future_df['date'].dt.is_month_end.astype(int)
        
        # Use last known values for other features
        for col in feature_cols:
            if col not in future_df.columns:
                if col in df.columns:
                    last_value = df[col].iloc[-1] if not df[col].isna().all() else 0
                    future_df[col] = last_value
                else:
                    future_df[col] = 0
        
        # Ensure all feature columns exist
        for col in feature_cols:
            if col not in future_df.columns:
                future_df[col] = 0
        
        # Remove date column from feature columns if it exists
        if 'date' in feature_cols:
            feature_cols = [col for col in feature_cols if col != 'date']
        
        # Ensure future_df has all required feature columns
        for col in feature_cols:
            if col not in future_df.columns:
                future_df[col] = 0
        
        # Remove any remaining date columns from feature_cols
        feature_cols = [col for col in feature_cols if col != 'date']
        
        return future_df
    
    def _create_ensemble_forecast(self, xgb_forecast: Dict[str, Any], 
                                 prophet_forecast: Dict[str, Any], 
                                 df: pd.DataFrame) -> List[Dict[str, Any]]:
        """Create ensemble forecast combining XGBoost and Prophet"""
        ensemble_forecast = []
        
        # Get the number of forecast days
        forecast_days = len(xgb_forecast.get('predictions', []))
        
        for i in range(forecast_days):
            xgb_pred = xgb_forecast.get('predictions', [0] * forecast_days)[i]
            prophet_pred = prophet_forecast.get('predictions', [0] * forecast_days)[i]
            
            # Weighted ensemble (60% Prophet, 40% XGBoost for time series)
            ensemble_pred = 0.6 * prophet_pred + 0.4 * xgb_pred
            
            # Calculate confidence based on model agreement
            agreement = 1 - abs(xgb_pred - prophet_pred) / (max(abs(xgb_pred), abs(prophet_pred)) + 1e-6)
            confidence = min(0.95, max(0.3, agreement))
            
            ensemble_forecast.append({
                'date': xgb_forecast.get('dates', [])[i].strftime('%Y-%m-%d') if i < len(xgb_forecast.get('dates', [])) else '',
                'predicted_quantity': round(ensemble_pred, 2),
                'confidence': round(confidence, 3),
                'xgb_prediction': round(xgb_pred, 2),
                'prophet_prediction': round(prophet_pred, 2)
            })
        
        return ensemble_forecast
    
    def _calculate_confidence_intervals(self, forecast: List[Dict[str, Any]], 
                                      df: pd.DataFrame) -> Dict[str, Any]:
        """Calculate confidence intervals for the forecast"""
        if not forecast:
            return {'lower_bound': [], 'upper_bound': []}
        
        # Calculate historical volatility
        if 'quantity' in df.columns and not df.empty:
            historical_std = df['quantity'].std()
            historical_mean = df['quantity'].mean()
        else:
            historical_std = 1.0
            historical_mean = 0.0
        
        # Calculate confidence intervals
        lower_bound = []
        upper_bound = []
        
        for pred in forecast:
            predicted_qty = pred['predicted_quantity']
            confidence = pred['confidence']
            
            # Adjust confidence interval based on historical volatility and model confidence
            margin = historical_std * (1 - confidence) * 0.5
            
            lower = max(0, predicted_qty - margin)
            upper = predicted_qty + margin
            
            lower_bound.append(round(lower, 2))
            upper_bound.append(round(upper, 2))
        
        return {
            'lower_bound': lower_bound,
            'upper_bound': upper_bound
        }
    
    def _generate_forecast_insights(self, forecast: List[Dict[str, Any]], 
                                   df: pd.DataFrame, product_filter: Optional[Dict[str, Any]]) -> Dict[str, Any]:
        """Generate insights and recommendations from the forecast"""
        if not forecast:
            return {'insights': [], 'recommendations': []}
        
        # Calculate forecast statistics
        predictions = [p['predicted_quantity'] for p in forecast]
        avg_prediction = np.mean(predictions)
        trend = np.polyfit(range(len(predictions)), predictions, 1)[0]
        
        # Generate insights
        insights = []
        
        if trend > 0:
            insights.append(f"Demand is trending upward with an average increase of {trend:.2f} units per day")
        elif trend < 0:
            insights.append(f"Demand is trending downward with an average decrease of {abs(trend):.2f} units per day")
        else:
            insights.append("Demand is relatively stable with no significant trend")
        
        # Calculate average confidence
        avg_confidence = np.mean([p['confidence'] for p in forecast])
        insights.append(f"Average prediction confidence: {avg_confidence:.1%}")
        
        # Generate recommendations
        recommendations = []
        
        if avg_confidence < 0.6:
            recommendations.append("Consider collecting more historical data to improve forecast accuracy")
        
        if trend > 0:
            recommendations.append("Prepare for increased demand - consider inventory planning")
        elif trend < 0:
            recommendations.append("Monitor demand closely - consider promotional strategies")
        
        if avg_prediction > df['quantity'].mean() if 'quantity' in df.columns and not df.empty else 0:
            recommendations.append("Forecasted demand is above historical average - plan accordingly")
        
        return {
            'insights': insights,
            'recommendations': recommendations,
            'forecast_summary': {
                'average_demand': round(avg_prediction, 2),
                'trend': round(trend, 2),
                'confidence': round(avg_confidence, 3)
            }
        }
    
    def _evaluate_models(self, df: pd.DataFrame) -> Dict[str, Any]:
        """Evaluate model performance"""
        if df.empty or 'quantity' not in df.columns:
            return {'xgboost': {}, 'prophet': {}}
        
        # Simple evaluation using last 20% of data
        split_idx = int(len(df) * 0.8)
        train_df = df.iloc[:split_idx]
        test_df = df.iloc[split_idx:]
        
        if len(test_df) < 2:
            return {'xgboost': {}, 'prophet': {}}
        
        evaluation = {}
        
        # XGBoost evaluation
        if 'xgboost' in self.models:
            try:
                feature_cols = [col for col in df.columns if col not in ['quantity', 'date', 'ds', 'y']]
                X_test = test_df[feature_cols].fillna(0).replace([np.inf, -np.inf], 0)
                y_test = test_df['quantity']
                
                xgb_pred = self.models['xgboost'].predict(X_test)
                xgb_rmse = np.sqrt(mean_squared_error(y_test, xgb_pred))
                xgb_mae = mean_absolute_error(y_test, xgb_pred)
                xgb_r2 = r2_score(y_test, xgb_pred)
                
                evaluation['xgboost'] = {
                    'rmse': round(xgb_rmse, 2),
                    'mae': round(xgb_mae, 2),
                    'r2': round(xgb_r2, 3)
                }
            except Exception as e:
                evaluation['xgboost'] = {'error': str(e)}
        
        return evaluation
    
    def _get_external_factors(self, include_external_data: bool) -> Dict[str, Any]:
        """Get information about external factors affecting demand"""
        if not include_external_data:
            return {'weather': 'Not included', 'competitor': 'Not included'}
        
        try:
            weather_data = self.external_service.get_weather_data(days=7)
            competitor_data = self.external_service.get_competitor_data()
            
            return {
                'weather': 'Included' if weather_data else 'Not available',
                'competitor': 'Included' if competitor_data else 'Not available',
                'last_updated': datetime.now().strftime('%Y-%m-%d %H:%M:%S')
            }
        except Exception as e:
            return {'weather': 'Error', 'competitor': 'Error', 'error': str(e)}
    
    def _get_product_info(self, df: pd.DataFrame, product_filter: Optional[Dict[str, Any]]) -> Dict[str, Any]:
        """Get information about the product being forecasted"""
        if df.empty:
            return {}
        
        info = {
            'total_records': len(df),
            'date_range': {
                'start': df['date'].min().strftime('%Y-%m-%d') if 'date' in df.columns else 'Unknown',
                'end': df['date'].max().strftime('%Y-%m-%d') if 'date' in df.columns else 'Unknown'
            }
        }
        
        if product_filter:
            info['filter_criteria'] = product_filter
        
        # Add product details if available
        if 'SKU' in df.columns:
            info['sku'] = df['SKU'].iloc[0]
        if 'Category' in df.columns:
            info['category'] = df['Category'].iloc[0]
        if 'Brand' in df.columns:
            info['brand'] = df['Brand'].iloc[0]
        
        return info
    
    def _create_empty_forecast(self, forecast_days: int) -> Dict[str, Any]:
        """Create empty forecast when no data is available"""
        return {
            "forecast": [],
            "confidence_intervals": {'lower_bound': [], 'upper_bound': []},
            "insights": {"insights": ["No data available for forecasting"], "recommendations": []},
            "model_performance": {},
            "external_factors": {},
            "product_info": {}
        }
    
    def _create_empty_forecast_data(self, forecast_days: int) -> Dict[str, Any]:
        """Create empty forecast data"""
        return {
            'dates': [],
            'predictions': [0] * forecast_days,
            'model': 'Empty'
        }
    
    def _create_error_forecast(self, error_message: str, forecast_days: int) -> Dict[str, Any]:
        """Create error forecast"""
        return {
            "forecast": [],
            "confidence_intervals": {'lower_bound': [], 'upper_bound': []},
            "insights": {"insights": [f"Forecast error: {error_message}"], "recommendations": []},
            "model_performance": {},
            "external_factors": {},
            "product_info": {},
            "error": error_message
        }
