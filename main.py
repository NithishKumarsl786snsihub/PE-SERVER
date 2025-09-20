"""
Price Elasticity Analysis API

This FastAPI application provides endpoints for:
- CSV file upload and validation
- Data cleaning and preprocessing
- Price elasticity calculation using multiple methods
- Demand prediction using machine learning
- External data integration (weather, competitors, AI insights)
- Advanced demand forecasting with ensemble models
"""

from fastapi import FastAPI, UploadFile, File, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, Response
import io
import pandas as pd
import numpy as np
import os
import uuid
from datetime import datetime, timedelta
from typing import Dict, Any, Optional, List

# Import our services
from services.elasticity_models import ElasticityCalculator
from services.data_processor import DataProcessor
from services.external_data_service import ExternalDataService
from services.demand_forecasting import DemandForecastingService
from utils.data_utils import infer_and_standardize_columns, quantity_weighted_median_price
from config.settings import Settings

# Initialize FastAPI app
app = FastAPI(
    title="Price Elasticity Analysis API",
    version="2.0.0",
    description="Advanced price elasticity analysis with ensemble forecasting"
)

# CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Storage directories for uploaded and processed files
UPLOAD_DIR = "datasets/uploaded_datasets"
PROCESSED_DIR = "datasets/processed_datasets"
os.makedirs(UPLOAD_DIR, exist_ok=True)
os.makedirs(PROCESSED_DIR, exist_ok=True)

# In-memory storage for processed data (in production, use a database)
data_store: Dict[str, Any] = {}

# Initialize services
elasticity_calculator = ElasticityCalculator()
data_processor = DataProcessor()
external_service = ExternalDataService()
demand_forecasting_service = DemandForecastingService()


def _get_env_provenance() -> Dict[str, Dict[str, str]]:
    """Return provenance for external signals based on env keys presence.
    - provenance: live or synthetic
    - originality: from API provider or generated
    - usage: how used in the app
    """
    settings = Settings()
    provenance: Dict[str, Dict[str, str]] = {}

    # Weather
    provenance["weather"] = {
        "provenance": "live" if (settings.WEATHER_API_KEY or "") else "synthetic",
        "originality": "WeatherAPI forecast" if (settings.WEATHER_API_KEY or "") else "Mock weather generator",
        "usage": "Used in advanced forecasting and AI report context"
    }
    # Competitors / web research
    provenance["competitors"] = {
        "provenance": "live" if (settings.WEB_RESEARCH_AGENT_API_KEY or "") else "synthetic",
        "originality": "Tavily-compatible web research" if (settings.WEB_RESEARCH_AGENT_API_KEY or "") else "Structured mock competitor summary",
        "usage": "Context for pricing and risk insights"
    }
    # Calendar
    has_cal = bool(os.getenv("GOOGLE_CALENDAR_API_KEY", ""))
    provenance["calendar"] = {
        "provenance": "live" if has_cal else "synthetic",
        "originality": "Google Public Holidays" if has_cal else "Heuristic holiday placeholders",
        "usage": "Seasonality signals for forecast and planning"
    }
    # AI report
    has_gemini = bool((Settings().GOOGLE_API_KEY or Settings().GEMINI_API_KEY or os.getenv("GEMINI_KEY", "")))
    provenance["ai_report"] = {
        "provenance": "live" if has_gemini else "synthetic",
        "originality": "Gemini-generated" if has_gemini else "Fallback templated narrative",
        "usage": "Executive summary and recommendations"
    }
    # Internal artifacts
    provenance["elasticity"] = {
        "provenance": "computed",
        "originality": "Derived from uploaded dataset",
        "usage": "Interpret demand sensitivity and pricing recommendations"
    }
    provenance["optimal_prices"] = {
        "provenance": "computed",
        "originality": "Calculated using elasticity and cost data",
        "usage": "Price optimization recommendations for maximum profit"
    }
    provenance["predictions"] = {
        "provenance": "computed",
        "originality": "Trained model on dataset",
        "usage": "Next 30 days demand planning"
    }
    provenance["forecast"] = {
        "provenance": "computed",
        "originality": "Ensemble forecasting with optional external signals",
        "usage": "Scenario planning and SKU focus"
    }
    provenance["dataset"] = {
        "provenance": "uploaded",
        "originality": "Provided by user",
        "usage": "Source for all computations"
    }
    provenance["cleaned_dataset"] = {
        "provenance": "processed",
        "originality": "Deduplicated and standardized",
        "usage": "Training and elasticity calculations"
    }
    return provenance


def _elasticity_to_dataframe(elasticity: Dict[str, Any]) -> pd.DataFrame:
    """Flatten elasticity dict into tabular form for CSV export."""
    if not elasticity:
        return pd.DataFrame()
    rows: list[dict] = []
    overall = {
        "scope": "overall",
        "key": "all",
        "elasticity": elasticity.get("overall_elasticity")
    }
    rows.append(overall)
    for scope_key, scope in [("elasticity_by_region", "region"), ("elasticity_by_product", "product")]:
        mapping = elasticity.get(scope_key) or {}
        try:
            for k, v in mapping.items():
                rows.append({"scope": scope, "key": k, "elasticity": v})
        except Exception:
            pass
    return pd.DataFrame(rows)


@app.get("/")
async def root():
    """Health check endpoint"""
    return {
        "message": "Price Elasticity Analysis API is running",
        "version": "2.0.0",
        "status": "healthy"
    }


@app.post("/upload")
async def upload_dataset(file: UploadFile = File(...)):
    """Upload and standardize CSV dataset"""
    if not file.filename.endswith('.csv'):
        raise HTTPException(status_code=400, detail="Only CSV files are allowed")
    
    try:
        # Read CSV content
        content = await file.read()
        
        # Save original file
        dataset_id = str(uuid.uuid4())
        filename = f"{dataset_id}_{file.filename}"
        file_path = os.path.join(UPLOAD_DIR, filename)
        
        with open(file_path, "wb") as f:
            f.write(content)
        
        # Read and standardize the dataset
        df = _read_csv_robust(file_path)
        std_df = infer_and_standardize_columns(df)
        
        # Store dataset info
        data_store[dataset_id] = {
            "file_path": file_path,
            "shape": std_df.shape,
            "columns": list(std_df.columns),
            "upload_time": datetime.now().isoformat()
        }
        
        # Save standardized version to processed_datasets folder
        filename = os.path.basename(file_path)
        std_filename = filename.replace('.csv', '_standardized.csv')
        std_path = os.path.join(PROCESSED_DIR, std_filename)
        std_df.to_csv(std_path, index=False)
        data_store[dataset_id]["standardized_file_path"] = std_path

        return JSONResponse({
            "dataset_id": dataset_id,
            "filename": file.filename,
            "shape": std_df.shape,
            "columns": list(std_df.columns),
            "message": "Dataset uploaded and standardized successfully"
        })
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error processing file: {str(e)}")


@app.post("/clean/{dataset_id}")
async def clean_dataset(dataset_id: str):
    """Clean and preprocess the dataset"""
    if dataset_id not in data_store:
        raise HTTPException(status_code=404, detail="Dataset not found")
    
    try:
        # Read the standardized dataset
        df = pd.read_csv(data_store[dataset_id]["standardized_file_path"])
        
        # Clean the data
        cleaned_df, duplicates_removed = data_processor.clean_data(df)
        
        # Save cleaned dataset to processed_datasets folder
        filename = os.path.basename(data_store[dataset_id]["file_path"])
        cleaned_filename = filename.replace('.csv', '_cleaned.csv')
        cleaned_file_path = os.path.join(PROCESSED_DIR, cleaned_filename)
        cleaned_df.to_csv(cleaned_file_path, index=False)
        
        # Update data store
        data_store[dataset_id]["cleaned_file_path"] = cleaned_file_path
        data_store[dataset_id]["cleaned_shape"] = cleaned_df.shape
        data_store[dataset_id]["duplicates_removed"] = duplicates_removed
        
        return JSONResponse({
            "dataset_id": dataset_id,
            "original_shape": df.shape,
            "cleaned_shape": cleaned_df.shape,
            "duplicates_removed": int(duplicates_removed),
            "message": "Dataset cleaned successfully"
        })
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error cleaning dataset: {str(e)}")


@app.post("/elasticity/{dataset_id}")
async def calculate_elasticity(
    dataset_id: str, 
    method: str = Query("double-ml", description="Elasticity calculation method: arc, log-log, double-ml")
):
    """Calculate price elasticity of demand using specified method"""
    if dataset_id not in data_store:
        raise HTTPException(status_code=404, detail="Dataset not found")
    
    if method not in ["arc", "log-log", "double-ml"]:
        raise HTTPException(status_code=400, detail="Invalid method. Use: arc, log-log, double-ml")
    
    try:
        # Read cleaned dataset if available, otherwise original
        file_path = data_store[dataset_id].get("cleaned_file_path", data_store[dataset_id]["file_path"])
        df = pd.read_csv(file_path)
        df = infer_and_standardize_columns(df)
        
        # Calculate elasticity based on method
        if method == "arc":
            elasticity_results = elasticity_calculator.calculate_arc_elasticity(df)
        elif method == "log-log":
            elasticity_results = elasticity_calculator.calculate_log_log_elasticity(df)
        elif method == "double-ml":
            elasticity_results = elasticity_calculator.calculate_double_ml_elasticity(df)

        # Smart fallback: if elasticity is zero/invalid, try alternative methods
        try:
            val = float(elasticity_results.get("overall_elasticity", 0.0))
        except Exception:
            val = 0.0
        if not np.isfinite(val) or abs(val) < 1e-6:
            # Prefer log-log as robust fallback, then arc
            try:
                alt_log = elasticity_calculator.calculate_log_log_elasticity(df)
                alt_val = float(alt_log.get("overall_elasticity", 0.0))
                if np.isfinite(alt_val) and abs(alt_val) > 1e-6:
                    elasticity_results = alt_log
            except Exception:
                pass
            try:
                # If still near zero, try arc as last resort
                cur_val = float(elasticity_results.get("overall_elasticity", 0.0)) if "overall_elasticity" in elasticity_results else 0.0
                if not np.isfinite(cur_val) or abs(cur_val) < 1e-6:
                    alt_arc = elasticity_calculator.calculate_arc_elasticity(df)
                    alt_val2 = float(alt_arc.get("overall_elasticity", 0.0))
                    if np.isfinite(alt_val2) and abs(alt_val2) > 1e-6:
                        elasticity_results = alt_arc
            except Exception:
                pass
        
        # Get interpretation
        interpretation = elasticity_calculator.get_elasticity_interpretation(
            elasticity_results["overall_elasticity"]
        )
        
        # Calculate optimal prices for products if we have product-level elasticity
        optimal_prices = {}
        if elasticity_results.get("elasticity_by_product"):
            try:
                # Get unit cost from environment or estimate
                unit_cost = None
                try:
                    unit_cost = float(Settings().UNIT_COST or 0)
                    if unit_cost <= 0:
                        unit_cost = None
                except:
                    unit_cost = None
                
                optimal_prices = elasticity_calculator.calculate_product_optimal_prices(
                    df=df,
                    elasticity_by_product=elasticity_results["elasticity_by_product"],
                    unit_cost=unit_cost
                )
            except Exception as e:
                # If optimal price calculation fails, continue without it
                pass
        
        # Store results
        data_store[dataset_id]["elasticity"] = elasticity_results
        data_store[dataset_id]["elasticity_method"] = method
        data_store[dataset_id]["optimal_prices"] = optimal_prices
        
        return JSONResponse({
            "dataset_id": dataset_id,
            "method": method,
            "elasticity": elasticity_results,
            "interpretation": interpretation,
            "optimal_prices": optimal_prices
        })
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error calculating elasticity: {str(e)}")


@app.post("/predict/{dataset_id}")
async def predict_demand(dataset_id: str, start_date: str | None = None, days: int = 30, month: int | None = None):
    """Predict demand using machine learning models"""
    if dataset_id not in data_store:
        raise HTTPException(status_code=404, detail="Dataset not found")
    
    try:
        # Read cleaned dataset if available, otherwise original
        file_path = data_store[dataset_id].get("cleaned_file_path", data_store[dataset_id]["file_path"])
        df = pd.read_csv(file_path)
        df = infer_and_standardize_columns(df)
        
        # Train the demand model
        model_results = data_processor.train_demand_model(df)
        
        # Generate prediction dates
        prediction_dates = _generate_prediction_dates(df, start_date, days, month)
        
        # Make predictions
        predictions = data_processor.predict_demand(model_results, prediction_dates)
        
        # Store results
        data_store[dataset_id]["model_metrics"] = {
            "train_rmse": model_results["train_rmse"],
            "test_rmse": model_results["test_rmse"],
            "train_r2": model_results["train_r2"],
            "test_r2": model_results["test_r2"],
            "train_mape": model_results["train_mape"],
            "test_mape": model_results["test_mape"],
            "cv_rmse": model_results["cv_rmse"],
            "cv_r2": model_results["cv_r2"],
            "prediction_confidence": model_results["prediction_confidence"],
            "feature_importance": model_results["feature_importance"]
        }
        
        # Get AI insights
        elasticity_value = data_store[dataset_id].get("elasticity", {}).get("overall_elasticity", 0)
        ai_insights = external_service.get_market_insights("general", elasticity_value)

        # Persist predictions so /results returns them to the UI
        data_store[dataset_id]["predictions"] = predictions

        # Compute and persist baseline price and unit cost for client scenarios
        try:
            base_df_path = data_store[dataset_id].get("cleaned_file_path") or data_store[dataset_id].get("standardized_file_path") or data_store[dataset_id].get("file_path")
            if base_df_path and os.path.exists(base_df_path):
                base_df = pd.read_csv(base_df_path)
                base_df = infer_and_standardize_columns(base_df)
                base_price = quantity_weighted_median_price(base_df, window_days=60)
                if np.isfinite(base_price) and base_price > 0:
                    data_store[dataset_id]["base_price"] = float(base_price)
        except Exception:
            pass

        try:
            unit_cost_env = float(Settings().UNIT_COST or 0)
            if unit_cost_env and unit_cost_env >= 0:
                data_store[dataset_id]["unit_cost"] = float(unit_cost_env)
        except Exception:
            pass

        return JSONResponse({
            "dataset_id": dataset_id,
            "predictions": predictions,
            "model_metrics": data_store[dataset_id]["model_metrics"],
            "external_factors": ai_insights
        })
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error predicting demand: {str(e)}")


@app.get("/results/{dataset_id}")
async def get_results(dataset_id: str):
    """Get all results for a dataset"""
    if dataset_id not in data_store:
        raise HTTPException(status_code=404, detail="Dataset not found")
    
    return JSONResponse(data_store[dataset_id])


@app.post("/report/{dataset_id}")
async def generate_ai_report(dataset_id: str):
    """Generate comprehensive AI analysis report"""
    if dataset_id not in data_store:
        raise HTTPException(status_code=404, detail="Dataset not found")

    try:
        # Read base artifacts
        elasticity = data_store[dataset_id].get("elasticity", {})
        predictions = data_store[dataset_id].get("predictions", [])[:30]
        model_metrics = data_store[dataset_id].get("model_metrics", {})

        # Fetch external signals fresh for accuracy
        ext_weather = external_service.get_weather_data(days=30)
        ext_competitors = external_service.get_competitor_data("general")
        ext_calendar = external_service.get_calendar_events(days=60)
        external = {
            "weather": ext_weather,
            "competitors": ext_competitors,
            "calendar": ext_calendar
        }

        # Compute aggregates from predictions
        total_30d_demand = float(sum((p.get("predicted_quantity", 0) or 0) for p in predictions)) if predictions else 0.0
        avg_confidence = float(sum((p.get("confidence", 0) or 0) for p in predictions) / len(predictions)) if predictions else 0.0

        # Identify top elastic regions/products from elasticity
        top_regions = []
        try:
            reg = elasticity.get("elasticity_by_region", {}) or {}
            top_regions = sorted(((k, abs(float(v))) for k, v in reg.items()), key=lambda x: x[1], reverse=True)[:5]
        except Exception:
            top_regions = []
        top_products = []
        try:
            prod = elasticity.get("elasticity_by_product", {}) or {}
            top_products = sorted(((k, abs(float(v))) for k, v in prod.items()), key=lambda x: x[1], reverse=True)[:10]
        except Exception:
            top_products = []

        # Build summary handed to the LLM (or fallback)
        summary = {
            "elasticity": elasticity,
            "predictions": predictions,
            "model_metrics": model_metrics,
            "external": external,
            "aggregates": {
                "total_30d_demand": total_30d_demand,
                "avg_confidence": avg_confidence,
                "top_regions_by_elasticity": top_regions,
                "top_products_by_elasticity": top_products
            }
        }
        
        # Generate enhanced AI report with professional business insights
        report = external_service.generate_ai_report(dataset_id, summary)

        return JSONResponse({
            "dataset_id": dataset_id,
            "report": report
        })
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error generating report: {str(e)}")


@app.post("/forecast/{dataset_id}")
async def advanced_demand_forecast(
    dataset_id: str,
    product_filter: Optional[Dict[str, Any]] = None,
    forecast_days: int = Query(30, ge=1, le=90, description="Number of days to forecast"),
    include_external_data: bool = Query(True, description="Include external data (weather, competitor)")
):
    """
    Advanced demand forecasting with product filtering and ensemble models
    
    Args:
        dataset_id: ID of the processed dataset
        product_filter: Dictionary to filter products (e.g., {"SKU": "SKU_001", "Category": "Saree"})
        forecast_days: Number of days to forecast (1-90)
        include_external_data: Whether to include external data
    
    Returns:
        Comprehensive forecast with confidence intervals and insights
    """
    if dataset_id not in data_store:
        raise HTTPException(status_code=404, detail="Dataset not found")
    
    try:
        # Read the processed dataset
        file_path = data_store[dataset_id].get("cleaned_file_path", data_store[dataset_id]["file_path"])
        df = pd.read_csv(file_path)
        df = infer_and_standardize_columns(df)
        
        # Generate forecast using the advanced service
        forecast_results = demand_forecasting_service.forecast_demand(
            df=df,
            product_filter=product_filter,
            forecast_days=forecast_days,
            include_external_data=include_external_data
        )
        
        # Store forecast results
        data_store[dataset_id]["forecast"] = forecast_results
        
        return JSONResponse({
            "dataset_id": dataset_id,
            "product_filter": product_filter,
            "forecast_days": forecast_days,
            "results": forecast_results
        })
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error generating demand forecast: {str(e)}")


@app.get("/products/{dataset_id}")
async def get_available_products(dataset_id: str):
    """
    Get available products for filtering in demand forecasting
    
    Returns:
        List of available products with their details
    """
    if dataset_id not in data_store:
        raise HTTPException(status_code=404, detail="Dataset not found")
    
    try:
        # Read the processed dataset
        file_path = data_store[dataset_id].get("cleaned_file_path", data_store[dataset_id]["file_path"])
        df = pd.read_csv(file_path)
        df = infer_and_standardize_columns(df)
        
        # Extract unique products
        products = []
        
        if 'SKU' in df.columns:
            for sku in df['SKU'].unique():
                sku_data = df[df['SKU'] == sku].iloc[0]
                product_info = {
                    'SKU': sku,
                    'Category': sku_data.get('Category', 'Unknown'),
                    'Brand': sku_data.get('Brand', 'Unknown'),
                    'Region': sku_data.get('Region', 'Unknown'),
                    'avg_price': float(df[df['SKU'] == sku]['price'].mean()),
                    'total_quantity': int(df[df['SKU'] == sku]['quantity'].sum()),
                    'records_count': len(df[df['SKU'] == sku])
                }
                products.append(product_info)
        
        # Sort by total quantity (most popular first)
        products.sort(key=lambda x: x['total_quantity'], reverse=True)
        
        return JSONResponse({
            "dataset_id": dataset_id,
            "total_products": len(products),
            "products": products[:100]  # Limit to top 100 products
        })
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error getting products: {str(e)}")


@app.post("/future-elasticity/{dataset_id}")
async def calculate_future_elasticity(
    dataset_id: str,
    forecast_days: int = Query(30, ge=7, le=365, description="Number of days to forecast elasticity")
):
    """
    Calculate future elasticity predictions using time series analysis
    
    Returns:
        Future elasticity predictions for all products
    """
    if dataset_id not in data_store:
        raise HTTPException(status_code=404, detail="Dataset not found")
    
    try:
        # Read the processed dataset
        file_path = data_store[dataset_id].get("cleaned_file_path", data_store[dataset_id]["file_path"])
        df = pd.read_csv(file_path)
        df = infer_and_standardize_columns(df)
        
        # Get current elasticity data
        elasticity_data = data_store[dataset_id].get("elasticity", {})
        elasticity_by_product = elasticity_data.get("elasticity_by_product", {})
        
        if not elasticity_by_product:
            raise HTTPException(status_code=400, detail="No product elasticity data available. Please run elasticity calculation first.")
        
        # Calculate future elasticity predictions
        future_elasticity = elasticity_calculator.predict_future_elasticity(
            df=df,
            elasticity_by_product=elasticity_by_product,
            forecast_days=forecast_days
        )
        
        # Store results
        data_store[dataset_id]["future_elasticity"] = future_elasticity
        
        return JSONResponse({
            "dataset_id": dataset_id,
            "forecast_days": forecast_days,
            "future_elasticity": future_elasticity,
            "method": "time_series_trend_analysis"
        })
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error calculating future elasticity: {str(e)}")


@app.get("/product-analysis/{dataset_id}/{product_id}")
async def get_product_analysis(dataset_id: str, product_id: str):
    """
    Get detailed analysis for a specific product including optimal pricing
    
    Returns:
        Detailed product analysis with optimal pricing recommendations
    """
    if dataset_id not in data_store:
        raise HTTPException(status_code=404, detail="Dataset not found")
    
    try:
        # Read the processed dataset
        file_path = data_store[dataset_id].get("cleaned_file_path", data_store[dataset_id]["file_path"])
        df = pd.read_csv(file_path)
        df = infer_and_standardize_columns(df)
        
        # Filter data for the specific product
        product_df = df[df['SKU'] == product_id]
        if len(product_df) == 0:
            raise HTTPException(status_code=404, detail="Product not found")
        
        # Calculate product metrics
        current_price = float(product_df['price'].mean())
        current_quantity = float(product_df['quantity'].mean())
        total_quantity = int(product_df['quantity'].sum())
        price_std = float(product_df['price'].std())
        quantity_std = float(product_df['quantity'].std())
        
        # Get elasticity for this product
        elasticity_data = data_store[dataset_id].get("elasticity", {})
        product_elasticity = elasticity_data.get("elasticity_by_product", {}).get(product_id, 0)
        
        # Get optimal pricing if available
        optimal_prices = data_store[dataset_id].get("optimal_prices", {})
        optimal_data = optimal_prices.get(product_id, {})
        
        # Calculate unit cost (estimate if not provided)
        unit_cost = None
        try:
            unit_cost = float(Settings().UNIT_COST or 0)
            if unit_cost <= 0:
                unit_cost = current_price * 0.6  # Estimate 60% of price as cost
        except:
            unit_cost = current_price * 0.6
        
        # Calculate profit metrics - use current_quantity for consistency
        current_profit_per_unit = current_price - unit_cost
        current_total_profit = current_profit_per_unit * current_quantity
        current_revenue = current_price * current_quantity
        
        # Comprehensive Elasticity Table for Profit Optimization
        elasticity_table = []
        
        # Validate inputs to prevent division by zero
        if current_price <= 0 or current_quantity <= 0 or unit_cost < 0:
            raise ValueError("Invalid input values: current_price, current_quantity must be > 0, unit_cost must be >= 0")
        
        # Generate a comprehensive range of prices (similar to the image)
        # Start from a high price and go down to find the optimal point
        max_price = max(current_price * 2.5, unit_cost * 2.0)  # Ensure max_price > unit_cost
        min_price = max(unit_cost * 1.1, current_price * 0.5)  # Don't go below 10% above cost or 50% of current
        
        # Ensure we have a valid price range
        if max_price <= min_price:
            max_price = min_price + 100  # Add some range
        
        price_step = (max_price - min_price) / 20  # 20 price points
        
        for i in range(21):
            test_price = max_price - (i * price_step)
            test_price = round(max(test_price, unit_cost * 1.01), 2)  # Ensure price > unit_cost
            
            # Calculate quantity based on elasticity
            if abs(product_elasticity) > 0.001 and current_price > 0:
                price_change_pct = (test_price - current_price) / current_price
                quantity_change_pct = product_elasticity * price_change_pct
                test_quantity = current_quantity * (1 + quantity_change_pct)
                test_quantity = max(0.1, test_quantity)  # Ensure positive quantity
            else:
                test_quantity = current_quantity
            
            # Calculate metrics
            total_revenue = test_price * test_quantity
            total_profit = (test_price - unit_cost) * test_quantity
            profit_margin = (test_price - unit_cost) / test_price * 100 if test_price > 0 else 0
            
            # Calculate marginal revenue (change in revenue per unit quantity change)
            marginal_revenue = 0
            if i > 0 and len(elasticity_table) > 0:
                prev_revenue = elasticity_table[-1]['total_revenue']
                prev_quantity = elasticity_table[-1]['quantity']
                quantity_diff = test_quantity - prev_quantity
                if abs(quantity_diff) > 0.001:
                    marginal_revenue = (total_revenue - prev_revenue) / quantity_diff
            
            # Calculate elasticity at this point
            point_elasticity = product_elasticity
            if i > 0 and len(elasticity_table) > 0:
                prev_price = elasticity_table[-1]['price']
                prev_quantity = elasticity_table[-1]['quantity']
                price_diff = test_price - prev_price
                quantity_diff = test_quantity - prev_quantity
                
                if abs(price_diff) > 0.001 and abs(prev_price) > 0.001:
                    price_change = price_diff / prev_price
                    quantity_change = quantity_diff / prev_quantity if prev_quantity > 0.001 else 0
                    if abs(price_change) > 0.001:
                        point_elasticity = quantity_change / price_change
            
            elasticity_table.append({
                "price": test_price,
                "quantity": round(test_quantity, 1),
                "total_revenue": round(total_revenue, 2),
                "total_profit": round(total_profit, 2),
                "marginal_revenue": round(marginal_revenue, 2),
                "elasticity": round(point_elasticity, 3),
                "profit_margin": round(profit_margin, 1),
                "is_optimal": False  # Will be set later
            })
        
        # Find the optimal price (maximum profit)
        max_profit = max(entry['total_profit'] for entry in elasticity_table)
        optimal_entry = next(entry for entry in elasticity_table if entry['total_profit'] == max_profit)
        optimal_entry['is_optimal'] = True
        
        # Create price scenarios from the elasticity table (top 10 by profit)
        price_scenarios = []
        sorted_table = sorted(elasticity_table, key=lambda x: x['total_profit'], reverse=True)
        
        for i, entry in enumerate(sorted_table[:10]):
            # Safe division for price change percentage
            if current_price > 0.001:
                price_change_pct = (entry['price'] - current_price) / current_price * 100
            else:
                price_change_pct = 0
            
            # Safe division for profit change percentage
            if current_total_profit > 0.001:
                profit_change_pct = (entry['total_profit'] - current_total_profit) / current_total_profit * 100
            elif current_total_profit < 0 and entry['total_profit'] > 0:
                profit_change_pct = 100.0  # 100% improvement from negative to positive
            else:
                profit_change_pct = 0
            
            price_scenarios.append({
                "price_change_pct": round(price_change_pct, 1),
                "new_price": entry['price'],
                "expected_quantity": entry['quantity'],
                "expected_revenue": entry['total_revenue'],
                "expected_profit": entry['total_profit'],
                "profit_change_pct": round(profit_change_pct, 2),
                "marginal_revenue": entry['marginal_revenue'],
                "elasticity": entry['elasticity'],
                "profit_margin": entry['profit_margin'],
                "is_optimal": entry['is_optimal'],
                "recommendation": "🏆 OPTIMAL" if entry['is_optimal'] else
                                "✅ RECOMMENDED" if profit_change_pct > 5 else 
                                "⚠️ CONSIDER" if profit_change_pct > 0 else 
                                "❌ AVOID" if profit_change_pct < -10 else "🤔 MARGINAL"
            })
        
        # Product summary
        product_summary = {
            "product_id": product_id,
            "category": product_df.iloc[0].get('Category', 'Unknown'),
            "region": product_df.iloc[0].get('Region', 'Unknown'),
            "current_price": current_price,
            "current_quantity": current_quantity,
            "total_quantity": total_quantity,
            "price_std": price_std,
            "quantity_std": quantity_std,
            "elasticity": product_elasticity,
            "unit_cost": unit_cost,
            "current_profit_per_unit": current_profit_per_unit,
            "current_total_profit": current_total_profit,
            "current_revenue": current_revenue,
            "records_count": len(product_df)
        }
        
        return JSONResponse({
            "dataset_id": dataset_id,
            "product_summary": product_summary,
            "optimal_pricing": optimal_data,
            "price_scenarios": price_scenarios,
            "elasticity_table": elasticity_table,
            "elasticity_interpretation": elasticity_calculator.get_elasticity_interpretation(product_elasticity)
        })
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error analyzing product: {str(e)}")


def _read_csv_robust(file_path: str) -> pd.DataFrame:
    """Robust CSV reading with multiple fallback strategies"""
    try:
        # Try dialect sniffing first
        return pd.read_csv(file_path, engine='python', sep=None)
    except Exception:
        try:
            # Try with error handling
            return pd.read_csv(file_path, engine='python', on_bad_lines='skip', sep=None)
        except Exception:
            try:
                # Try with different encoding
                return pd.read_csv(file_path, encoding='latin1', engine='python', on_bad_lines='skip', sep=None)
            except Exception:
                # Final fallback
                return pd.read_csv(file_path, encoding='utf-8', engine='python', on_bad_lines='skip')


def _prepare_preview_data(df: pd.DataFrame) -> pd.DataFrame:
    """Prepare data for preview display"""
    # Convert datetime columns to strings
    dt_cols = df.select_dtypes(include=["datetime64[ns]", "datetimetz"]).columns
    for col in dt_cols:
        df[col] = df[col].dt.strftime("%Y-%m-%d")
    
    return df


def _generate_prediction_dates(df: pd.DataFrame, start_date: Optional[str], 
                              days: int, month: Optional[int]) -> List[pd.Timestamp]:
    """Generate prediction dates based on parameters"""
    days = max(1, min(30, days))
    
    # Determine start date
    start = None
    
    if month is not None:
        try:
            month = int(month)
            if 1 <= month <= 12:
                today = datetime.now()
                start = datetime(today.year, month, 1)
        except Exception:
            pass
    
    if start is None and start_date:
        try:
            start = datetime.fromisoformat(start_date)
        except Exception:
            pass
    
    if start is None:
        if 'date' in df.columns and pd.to_datetime(df['date'], errors='coerce').notna().any():
            last_date = pd.to_datetime(df['date'], errors='coerce').max()
            start = (last_date + timedelta(days=1)) if pd.notna(last_date) else datetime.now()
        else:
            start = datetime.now()
    
    return [pd.Timestamp(start + timedelta(days=i)) for i in range(days)]


@app.get("/summary/{dataset_id}")
async def get_detailed_summary(dataset_id: str):
    """Return a detailed, per-tab summary with provenance for each artifact."""
    if dataset_id not in data_store:
        raise HTTPException(status_code=404, detail="Dataset not found")

    entry = data_store[dataset_id]
    provenance = _get_env_provenance()

    # Core shapes and columns
    dataset_summary = {
        "file_path": entry.get("file_path"),
        "shape": entry.get("shape"),
        "columns": entry.get("columns"),
        "upload_time": entry.get("upload_time"),
        "provenance": provenance["dataset"],
    }
    cleaned_summary = None
    if entry.get("cleaned_file_path"):
        cleaned_summary = {
            "file_path": entry.get("cleaned_file_path"),
            "cleaned_shape": entry.get("cleaned_shape"),
            "duplicates_removed": entry.get("duplicates_removed", 0),
            "provenance": provenance["cleaned_dataset"],
        }

    elasticity = entry.get("elasticity", {})
    optimal_prices = entry.get("optimal_prices", {})
    elasticity_summary = {
        "method": entry.get("elasticity_method"),
        "overall": elasticity.get("overall_elasticity"),
        "by_region_count": len((elasticity.get("elasticity_by_region") or {})),
        "by_product_count": len((elasticity.get("elasticity_by_product") or {})),
        "optimal_prices_count": len(optimal_prices),
        "provenance": provenance["elasticity"],
    }
    optimal_prices_summary = {
        "count": len(optimal_prices),
        "provenance": provenance["optimal_prices"],
    }

    predictions = entry.get("predictions", [])
    model_metrics = entry.get("model_metrics", {})
    predictions_summary = {
        "count": len(predictions),
        "avg_confidence": float(sum((p.get("confidence", 0) or 0) for p in predictions) / len(predictions)) if predictions else 0.0,
        "date_min": (predictions[0].get("date") if predictions else None),
        "date_max": (predictions[-1].get("date") if predictions else None),
        "provenance": provenance["predictions"],
    }
    metrics_summary = {
        **model_metrics,
    }

    # External signals (always possible via live or synthetic)
    ext_weather = external_service.get_weather_data(days=30)
    ext_comp = external_service.get_competitor_data("general")
    ext_cal = external_service.get_calendar_events(days=60)

    external_summary = {
        "weather": {"count": len(ext_weather.get("forecast", [])), "provenance": provenance["weather"], "sample": (ext_weather.get("forecast", [])[:3])},
        "competitors": {"provider": ext_comp.get("provider", "mock"), "sources_count": len(ext_comp.get("sources", [])), "provenance": provenance["competitors"]},
        "calendar": {"events_count": len(ext_cal.get("events", [])), "provenance": provenance["calendar"], "sample": (ext_cal.get("events", [])[:3])},
    }

    # Forecast (advanced)
    forecast = entry.get("forecast")
    if isinstance(forecast, dict):
        forecast_summary = {"keys": list(forecast.keys())[:10], "provenance": provenance["forecast"]}
    else:
        forecast_summary = None

    return JSONResponse({
        "dataset_id": dataset_id,
        "tabs": {
            "dataset": dataset_summary,
            "cleaning": cleaned_summary,
            "elasticity": elasticity_summary,
            "optimal_prices": optimal_prices_summary,
            "predictions": predictions_summary,
            "metrics": metrics_summary,
            "external": external_summary,
            "forecast": forecast_summary,
        },
        "provenance": provenance,
    })


@app.get("/export_csv/{dataset_id}")
async def export_tab_csv(dataset_id: str, tab: str = Query(..., description="Tab to export: dataset|cleaned|elasticity|optimal_prices|predictions|metrics|external_weather|external_competitors|external_calendar|forecast|products")):
    """Export the requested tab as CSV."""
    if dataset_id not in data_store:
        raise HTTPException(status_code=404, detail="Dataset not found")

    entry = data_store[dataset_id]

    df_out: pd.DataFrame | None = None

    if tab == "dataset":
        fp = entry.get("standardized_file_path") or entry.get("file_path")
        if not fp or not os.path.exists(fp):
            raise HTTPException(status_code=404, detail="Dataset file not available")
        df_out = pd.read_csv(fp)

    elif tab == "cleaned":
        fp = entry.get("cleaned_file_path")
        if not fp or not os.path.exists(fp):
            raise HTTPException(status_code=404, detail="Cleaned dataset not available")
        df_out = pd.read_csv(fp)

    elif tab == "elasticity":
        df_out = _elasticity_to_dataframe(entry.get("elasticity", {}))

    elif tab == "optimal_prices":
        optimal_prices = entry.get("optimal_prices", {})
        if optimal_prices:
            rows = []
            for product_id, data in optimal_prices.items():
                row = {"product_id": product_id}
                row.update(data)
                rows.append(row)
            df_out = pd.DataFrame(rows)
        else:
            df_out = pd.DataFrame()

    elif tab == "predictions":
        preds = entry.get("predictions", [])
        df_out = pd.DataFrame(preds)

    elif tab == "metrics":
        metrics = entry.get("model_metrics", {})
        df_out = pd.DataFrame([metrics]) if metrics else pd.DataFrame()

    elif tab == "external_weather":
        w = external_service.get_weather_data(days=30)
        df_out = pd.DataFrame(w.get("forecast", []))

    elif tab == "external_competitors":
        c = external_service.get_competitor_data("general")
        rows = []
        for s in c.get("sources", []) or []:
            rows.append({"title": s.get("title"), "url": s.get("url"), "score": s.get("score")})
        if not rows and c:
            rows.append({"summary": c.get("summary", ""), "provider": c.get("provider", "mock")})
        df_out = pd.DataFrame(rows)

    elif tab == "external_calendar":
        cal = external_service.get_calendar_events(days=60)
        df_out = pd.DataFrame(cal.get("events", []))

    elif tab == "forecast":
        forecast = entry.get("forecast")
        if isinstance(forecast, list):
            df_out = pd.DataFrame(forecast)
        elif isinstance(forecast, dict):
            # Flatten dict to rows of key/value
            rows = []
            for k, v in forecast.items():
                rows.append({"key": k, "value": v})
            df_out = pd.DataFrame(rows)
        else:
            df_out = pd.DataFrame()

    elif tab == "products":
        # Recreate the logic from /products to build a table
        fp = entry.get("cleaned_file_path") or entry.get("file_path")
        if not fp or not os.path.exists(fp):
            raise HTTPException(status_code=404, detail="Dataset file not available")
        df = pd.read_csv(fp)
        df = infer_and_standardize_columns(df)
        products = []
        if 'SKU' in df.columns:
            for sku in df['SKU'].dropna().unique():
                sku_df = df[df['SKU'] == sku]
                if sku_df.empty:
                    continue
                one = sku_df.iloc[0]
                products.append({
                    'SKU': sku,
                    'Category': one.get('Category', 'Unknown'),
                    'Brand': one.get('Brand', 'Unknown'),
                    'Region': one.get('Region', 'Unknown'),
                    'avg_price': float(sku_df['price'].mean()) if 'price' in sku_df.columns else None,
                    'total_quantity': int(sku_df['quantity'].sum()) if 'quantity' in sku_df.columns else None,
                    'records_count': len(sku_df),
                })
        df_out = pd.DataFrame(products)

    else:
        raise HTTPException(status_code=400, detail="Unsupported tab value")

    df_out = df_out if df_out is not None else pd.DataFrame()
    # CSV response
    buf = io.StringIO()
    df_out.to_csv(buf, index=False)
    csv_bytes = buf.getvalue().encode('utf-8')
    filename = f"{dataset_id}_{tab}.csv"
    return Response(content=csv_bytes, media_type="text/csv", headers={
        "Content-Disposition": f"attachment; filename=\"{filename}\""
    })

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
