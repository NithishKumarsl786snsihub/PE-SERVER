from fastapi import APIRouter, HTTPException, UploadFile, File, Query
from fastapi.responses import JSONResponse
from datetime import datetime, timedelta
import os
import pandas as pd
import numpy as np
from ..services import ExternalDataService, DataProcessor, ElasticityCalculator
from ..utils import infer_and_standardize_columns

router = APIRouter()

UPLOAD_DIR = "uploaded_datasets"
os.makedirs(UPLOAD_DIR, exist_ok=True)

data_store = {}
external_service = ExternalDataService()
data_processor = DataProcessor()
elasticity_calculator = ElasticityCalculator()

@router.get("/")
async def root():
    return {"message": "Price Elasticity API is running"}

@router.post("/upload")
async def upload_dataset(file: UploadFile = File(...)):
    if not file.filename.lower().endswith('.csv'):
        raise HTTPException(status_code=400, detail="Only CSV files are allowed")
    dataset_id = os.urandom(8).hex()
    file_path = os.path.join(UPLOAD_DIR, f"{dataset_id}_{file.filename}")
    content = await file.read()
    with open(file_path, "wb") as f:
        f.write(content)
    try:
        try:
            df = pd.read_csv(file_path, engine='python', sep=None)
        except Exception:
            try:
                df = pd.read_csv(file_path, engine='python', on_bad_lines='skip', sep=None)
            except Exception:
                df = pd.read_csv(file_path, encoding='latin1', engine='python', on_bad_lines='skip', sep=None)
        std_df = infer_and_standardize_columns(df)
        required_cols = ['price', 'quantity']
        missing = [c for c in required_cols if c not in std_df.columns]
        if missing:
            raise HTTPException(status_code=400, detail=f"Missing required columns: {missing}. Detected headers: {list(df.columns)}.")
        data_store[dataset_id] = {"filename": file.filename, "file_path": file_path, "shape": std_df.shape, "columns": list(std_df.columns), "upload_time": datetime.now().isoformat()}
        std_path = file_path.replace('.csv', '_standardized.csv')
        try:
            std_df.to_csv(std_path, index=False)
            data_store[dataset_id]["standardized_file_path"] = std_path
        except Exception:
            pass
        return JSONResponse({"dataset_id": dataset_id, "filename": file.filename, "shape": std_df.shape, "columns": list(std_df.columns), "message": "Dataset uploaded successfully"})
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Error reading CSV: {str(e)}")

@router.post("/clean/{dataset_id}")
async def clean_dataset(dataset_id: str):
    if dataset_id not in data_store:
        raise HTTPException(status_code=404, detail="Dataset not found")
    try:
        file_path = data_store[dataset_id].get("standardized_file_path", data_store[dataset_id]["file_path"])
        df = pd.read_csv(file_path)
        df = infer_and_standardize_columns(df)
        processor = DataProcessor()
        cleaned_df, removed = processor.clean_data(df)
        cleaned_file_path = file_path.replace('.csv', '_cleaned.csv')
        cleaned_df.to_csv(cleaned_file_path, index=False)
        data_store[dataset_id]["cleaned_file_path"] = cleaned_file_path
        data_store[dataset_id]["cleaned_shape"] = cleaned_df.shape
        data_store[dataset_id]["removed_duplicates"] = removed
        preview_df = cleaned_df.head(10).copy()
        try:
            dt_cols = preview_df.select_dtypes(include=["datetime64[ns]", "datetimetz"]).columns
        except Exception:
            dt_cols = []
        for c in dt_cols:
            preview_df[c] = preview_df[c].dt.strftime("%Y-%m-%d")
        data_store[dataset_id]["preview"] = preview_df.to_dict('records')
        return JSONResponse({"dataset_id": dataset_id, "original_shape": df.shape, "cleaned_shape": cleaned_df.shape, "removed_duplicates": removed, "preview": data_store[dataset_id]["preview"], "message": "Dataset cleaned successfully"})
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error cleaning dataset: {str(e)}")

@router.post("/elasticity/{dataset_id}")
async def calculate_elasticity(
    dataset_id: str, 
    method: str = Query("arc", description="Elasticity calculation method: arc, log-log, double-ml")
):
    """Calculate price elasticity using specified method"""
    if dataset_id not in data_store:
        raise HTTPException(status_code=404, detail="Dataset not found")
    
    if method not in ["arc", "log-log", "double-ml"]:
        raise HTTPException(status_code=400, detail="Invalid method. Use: arc, log-log, double-ml")
    
    try:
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
        
        # Get interpretation
        interpretation = elasticity_calculator.get_elasticity_interpretation(
            elasticity_results["overall_elasticity"]
        )
        
        data_store[dataset_id]["elasticity"] = elasticity_results
        data_store[dataset_id]["elasticity_method"] = method
        
        return JSONResponse({
            "dataset_id": dataset_id,
            "method": method,
            "elasticity": elasticity_results,
            "interpretation": interpretation
        })
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error calculating elasticity: {str(e)}")

@router.post("/predict/{dataset_id}")
async def predict_demand(dataset_id: str, start_date: str | None = None, days: int = 30, month: int | None = None):
    if dataset_id not in data_store:
        raise HTTPException(status_code=404, detail="Dataset not found")
    try:
        file_path = data_store[dataset_id].get("cleaned_file_path", data_store[dataset_id]["file_path"])
        df = pd.read_csv(file_path)
        df = infer_and_standardize_columns(df)
        if 'date' in df.columns:
            df['date'] = pd.to_datetime(df['date'], errors='coerce')
        processor = DataProcessor()
        model_results = processor.train_demand_model(df)
        prepared_df = processor.prepare_features(df)
        feature_names = model_results["features"]
        base_vector = prepared_df[feature_names].mean(numeric_only=True).to_dict()
        days = max(1, min(30, int(days or 30)))
        start = None
        if month is not None:
            try:
                month = int(month)
                if 1 <= month <= 12:
                    today = datetime.now(); start = datetime(today.year, month, 1)
            except Exception:
                start = None
        if start is None and start_date:
            try:
                start = datetime.fromisoformat(start_date)
            except Exception:
                start = None
        if start is None:
            if 'date' in df.columns and pd.to_datetime(df['date'], errors='coerce').notna().any():
                last_date = pd.to_datetime(df['date'], errors='coerce').max(); start = (last_date + timedelta(days=1)) if pd.notna(last_date) else datetime.now()
            else:
                start = datetime.now()
        prediction_dates = [start + timedelta(days=i) for i in range(days)]

        predictions = []
        historical_mean = prepared_df[feature_names].mean(numeric_only=True)
        # Baseline quantity from historical data if available
        baseline_qty = None
        try:
            if 'quantity' in df.columns and pd.to_numeric(df['quantity'], errors='coerce').notna().any():
                baseline_qty = float(pd.to_numeric(df['quantity'], errors='coerce').tail(30).mean())
        except Exception:
            baseline_qty = None
        if not baseline_qty or not np.isfinite(baseline_qty):
            baseline_qty = 1.0
        for pred_date in prediction_dates:
            row = historical_mean.copy()
            if 'year' in feature_names: row['year'] = pred_date.year
            if 'month' in feature_names: row['month'] = pred_date.month
            if 'day' in feature_names: row['day'] = pred_date.day
            if 'day_of_week' in feature_names: row['day_of_week'] = pred_date.weekday()
            feature_array = np.array([[row.get(col, 0) for col in feature_names]])
            try:
                predicted_quantity = float(model_results["model"].predict(feature_array)[0])
            except Exception:
                predicted_quantity = baseline_qty
            # Sanitize prediction
            if not np.isfinite(predicted_quantity):
                predicted_quantity = baseline_qty
            if predicted_quantity < 0:
                predicted_quantity = 0.0
            test_rmse = float(model_results.get('test_rmse', 0.0))
            # Confidence derived from RMSE vs prediction magnitude
            denom = abs(predicted_quantity) + test_rmse + 1e-6
            conf = max(0.3, min(0.95, 1.0 - (test_rmse / denom)))
            # Simple interval using RMSE (fallback to 10% band if RMSE is 0/non-finite)
            band = test_rmse if np.isfinite(test_rmse) and test_rmse > 0 else max(0.1 * predicted_quantity, 1.0)
            lower = max(0.0, predicted_quantity - band)
            upper = predicted_quantity + band
            predictions.append({
                "date": pred_date.strftime("%Y-%m-%d"),
                "predicted_quantity": predicted_quantity,
                "confidence": float(conf),
                "lower_bound": float(lower),
                "upper_bound": float(upper)
            })

        # If predictions list somehow empty, create a naive forecast
        if not predictions:
            for i, pred_date in enumerate(prediction_dates):
                qty = float(baseline_qty)
                band = max(0.1 * qty, 1.0)
                predictions.append({
                    "date": pred_date.strftime("%Y-%m-%d"),
                    "predicted_quantity": qty,
                    "confidence": 0.6,
                    "lower_bound": max(0.0, qty - band),
                    "upper_bound": qty + band
                })

        data_store[dataset_id]["predictions"] = predictions
        data_store[dataset_id]["model_metrics"] = {"train_rmse": model_results["train_rmse"], "test_rmse": model_results["test_rmse"], "feature_importance": model_results["feature_importance"]}
        return JSONResponse({
            "dataset_id": dataset_id,
            "predictions": [
                {
                    "date": p["date"],
                    "predicted_quantity": float(p["predicted_quantity"]),
                    "confidence": float(p["confidence"]),
                    "lower_bound": float(p.get("lower_bound", max(0.0, p["predicted_quantity"] * 0.9))),
                    "upper_bound": float(p.get("upper_bound", p["predicted_quantity"] * 1.1))
                }
                for p in predictions
            ],
            "model_metrics": data_store[dataset_id]["model_metrics"]
        })
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error predicting demand: {str(e)}")

@router.get("/results/{dataset_id}")
async def get_results(dataset_id: str):
    if dataset_id not in data_store:
        raise HTTPException(status_code=404, detail="Dataset not found")
    return JSONResponse(data_store[dataset_id])



